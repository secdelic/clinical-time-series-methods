"""Optional, input-only publication graphics. No fitting, resampling or data discovery."""
from contextlib import contextmanager
from functools import wraps
from math import isfinite
from numbers import Real
from pathlib import Path
from textwrap import fill

import numpy as np
try:
    import matplotlib as mpl
except ModuleNotFoundError as exc:
    if exc.name != "matplotlib":
        raise
    raise ImportError("Install clinical-dynamic-risk[plotting] for graphics") from exc
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK, TEAL, ORANGE, BLUE, GRAY = "#182E40", "#007D72", "#BD5318", "#1765A0", "#657685"
GRID = "#D9E2E7"
COLORS = (TEAL, BLUE, ORANGE, GRAY, INK)


@contextmanager
def style():
    """Temporarily use the common print palette, typography and font embedding."""
    with mpl.rc_context({
        "font.family":"DejaVu Sans", "font.size":9, "text.color":INK,
        "figure.facecolor":"white", "axes.facecolor":"white", "savefig.facecolor":"white",
        "axes.labelcolor":INK, "axes.titlecolor":INK, "axes.titleweight":"bold",
        "axes.titlesize":11, "axes.titlepad":11, "axes.labelpad":6,
        "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":GRAY,
        "axes.linewidth":.7, "axes.axisbelow":True, "xtick.color":INK, "ytick.color":INK,
        "xtick.labelsize":8, "ytick.labelsize":8, "legend.fontsize":8,
        "legend.frameon":False, "legend.handlelength":1.6,
        "grid.color":GRID, "grid.linewidth":.65, "pdf.fonttype":42,
        "pdf.use14corefonts":False, "svg.fonttype":"none", "svg.hashsalt":"clinical-graphics",
        "savefig.bbox":None, "text.usetex":False, "text.parse_math":False,
    }):
        yield


def export(figure, path, *, dpi=320):
    """Export one file at the physical figure size without changing the caller's figure."""
    path = Path(path)
    fmt = path.suffix.lower().lstrip(".")
    if fmt not in {"svg","pdf","png","tiff","tif"} or type(dpi) is not int or dpi < 1:
        raise ValueError("use SVG, PDF, PNG or TIFF and a positive integer dpi")
    options = {"pil_kwargs":{"compression":"tiff_lzw"}} if fmt in {"tiff","tif"} else {}
    with style():
        figure.savefig(path, format=fmt, dpi=dpi, **options)
    return path


def _num(v, *, fraction=False):
    if isinstance(v,bool) or not isinstance(v,Real) or not isfinite(v) or (fraction and not 0<=v<=1):
        raise ValueError("expected a finite value in the metric domain")
    return float(v)


def _keys(rows, key, order):
    vals = list(dict.fromkeys(r[key] for r in rows))
    out = list(order) if order is not None else vals
    if len(set(out)) != len(out) or not set(vals)<=set(out) or None in out:
        raise ValueError("invalid order or missing category")
    return out


def _index(rows, *keys):
    result = {tuple(r[k] for k in keys):r for r in rows}
    if len(result)!=len(rows):
        raise ValueError("duplicate cell")
    return result


def _blank(ax, message="No observations"):
    ax.set_axis_off()
    ax.text(.5,.5,message,transform=ax.transAxes,ha="center",va="center",color=GRAY)


def _chart(func):
    @wraps(func)
    def draw(rows, *, ax=None, size=(6.6,3.6), columns=None, labels=None, order=None,
             source="", sample="", threshold="", title="", missing=(None,), **kwargs):
        if isinstance(rows,dict):
            rows = rows["by_time"]
        table = []
        for raw in rows:
            item = dict(raw)
            for role, name in (columns or {}).items():
                item[role] = raw[name]
            for k,v in item.items():
                if v is None or (isinstance(v,Real) and np.isnan(v)) or (
                        isinstance(v,(str,Real)) and v in missing):
                    item[k] = None
            table.append(item)
        def label(value):
            return fill(str((labels or {}).get(value,value)),width=22)
        with style():
            if ax is None:
                fig = Figure(figsize=size,layout="constrained")
                FigureCanvasAgg(fig)
                ax = fig.subplots()
            else:
                fig = ax.figure
            ax.set_facecolor("white")
            ax.spines[["right","top"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=5,colors=INK)
            if title:
                ax.set_title(fill(title,52),loc="left")
            if table:
                func(ax,table,label,order,**kwargs)
            else:
                _blank(ax)
            note = "  /  ".join(str(s) for s in (source,sample,threshold) if s)
            if note:
                ax.set_xlabel(ax.get_xlabel()+"\n"+fill(note,56),fontsize=8)
            return fig,ax
    return draw


def _horizontal(ax, rows, label, order, unit):
    levels = _keys(rows,"time",order)
    ax.set_yticks(range(len(levels)),[label(t)+(f" {unit}" if unit else "") for t in levels])
    ax.set_ylim(len(levels)-.4,-.65)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    index = _index(rows,"time")
    return [index.get((t,),{}) for t in levels]


@_chart
def forest(ax, rows, label, order, *, unit="", metric="delta_auc", baseline=0,
           xlabel="Difference in AUROC", interval="CI"):
    """One time, estimate and optional lower/upper pair per row, or bootstrap by_time."""
    cells = _horizontal(ax,rows,label,order,unit)
    ax.axvline(_num(baseline),color=GRAY,ls=(0,(3,3)),lw=1)
    kinds = set()
    for j,row in enumerate(cells):
        value = row.get(metric,row.get("estimate"))
        cell = value if isinstance(value,dict) else row
        point = cell.get("estimate") if isinstance(value,dict) else value
        lo,hi = cell.get("lower"),cell.get("upper")
        if (lo is None)!=(hi is None) or (point is None and lo is not None):
            raise ValueError("incomplete interval or missing estimate")
        if point is None:
            ax.text(.98,j,"NA",transform=ax.get_yaxis_transform(),ha="right",va="center",color=GRAY)
            continue
        point = _num(point)
        if lo is not None:
            if _num(lo)>_num(hi):
                raise ValueError("reversed interval")
            ax.hlines(j,lo,hi,color=TEAL,lw=1.8)
            ax.plot([lo,hi],[j,j],"|",color=TEAL,ms=8)
        kind = "Estimate only" if lo is None else f"Estimate and {interval}"
        ax.plot(point,j,"D" if lo is None else "o",ms=6,color=INK,
                mfc="white" if lo is None else INK,label=kind if kind not in kinds else None)
        kinds.add(kind)
    ax.set_xlabel(xlabel)
    ax.margins(x=.12)
    if kinds:
        _legend(ax,len(cells))


def _legend(ax,n):
    ax.set_ylim(n+.22,-.65)
    ax.legend(loc="lower center",ncol=2,borderaxespad=0,handletextpad=.45)


@_chart
def dumbbell(ax,rows,label,order,*,unit="",names=("Carry","Refresh"),xlabel="AUROC",
             limits=(0,1)):
    """Connect the two scores within each time without interpolating absent times."""
    cells = _horizontal(ax,rows,label,order,unit)
    for j,r in enumerate(cells):
        a,b = r.get("carry_auc"),r.get("refresh_auc")
        if None not in (a,b):
            ax.plot([a,b],[j,j],color="#9FB3BF",lw=2,zorder=1)
        if a is None and b is None:
            ax.text(.98,j,"NA",transform=ax.get_yaxis_transform(),va="center",ha="right",color=GRAY)
        for val,marker,col,ms in [(a,"o",ORANGE,8),(b,"D",TEAL,4.8)]:
            if val is not None:
                val = _num(val)
                if not limits[0]<=val<=limits[1]:
                    raise ValueError("point outside limits")
                ax.plot(val,j,marker,color=col,ms=ms,mfc="white" if marker=="o" else col,clip_on=False)
    for name,m,c in zip(names,("o","D"),(ORANGE,TEAL),strict=True):
        ax.plot([],[],m,color=c,mfc="white" if m=="o" else c,label=label(name))
    _legend(ax,len(cells))
    ax.set_xlim(*limits)
    ax.set_xlabel(xlabel)


@_chart
def burden_recall(ax,rows,label,order,*,xlabel="Alarms per eligible opportunity"):
    """One series per policy. Each point represents an actual attainable burden."""
    if len({r.get("mode") for r in rows})>1:
        raise ValueError("separate fixed and retrospective rules")
    levels = _keys(rows,"policy",order)
    ax.grid()
    for i,key in enumerate(levels):
        pts = sorted((_num(r["burden"],fraction=True),_num(r["recall"],fraction=True))
                     for r in rows if r["policy"]==key and None not in (r["burden"],r["recall"]))
        if pts:
            ax.plot(*zip(*pts),marker="os^DX"[i%5],color=COLORS[i%5],ls="none",
                    markerfacecolor="none" if i%2==0 else COLORS[i%5],ms=(12,7,5,6,5)[i%5],
                    markeredgewidth=1.4,label=label(key))
    if not ax.lines:
        return _blank(ax,"No defined recall")
    ax.set(xlabel=xlabel,ylabel="Event recall",ylim=(-.065,1.24))
    ax.set_yticks(np.arange(0,1.01,.25))
    ax.set_xlim(-.025,max(.1,ax.get_xlim()[1]+.015))
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1,0))
    ax.legend(loc="upper center",ncol=min(3,len(levels)),borderaxespad=0)


@_chart
def lead_time(ax,rows,label,order,*,unit,targets):
    """Nonoverlapping counts by exact lead, plus recall at or above each lead."""
    if type(targets) is not int or targets<0:
        raise ValueError("invalid target count")
    indexed = _index(rows,"lead")
    values = sorted(_keys(rows,"lead",order))
    if order is not None and list(order)!=values:
        raise ValueError("lead thresholds must increase")
    counts = [indexed.get((t,),{"count":0})["count"] for t in values]
    if any(_num(t)<0 for t in values) or any(type(x) is not int or x<0 for x in counts) or sum(counts)>targets:
        raise ValueError("invalid mutually exclusive lead counts")
    if not targets:
        return _blank(ax,"No target events")
    shares = np.array(counts)/targets
    x = np.arange(len(values))
    ax.bar(x,shares,width=.58,color=BLUE,label="Exact lead")
    ax.plot(x,shares[::-1].cumsum()[::-1],"D--",color=ORANGE,lw=1.6,ms=5,label="Recall at or above lead")
    ax.set_xticks(x,[label(t) for t in values])
    ax.set(xlabel=f"Lead time ({unit})",ylabel="Share of all target events",ylim=(0,1.24))
    ax.set_yticks(np.arange(0,1.01,.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis="y")
    ax.legend(loc="upper center",ncol=2,borderaxespad=0)


@_chart
def heatmap(ax,rows,label,order,*,budgets=None,xlabel="Retrospective alert budget",ylabel="Partition"):
    """Recall on [0,1]. Missing cells have no fill and are marked NA."""
    parts = _keys(rows,"partition",order)
    bins = _keys(rows,"budget",budgets)
    cells = _index(rows,"partition","budget")
    z = np.full((len(parts),len(bins)),np.nan)
    for i,p in enumerate(parts):
        for j,b in enumerate(bins):
            v = cells.get((p,b),{}).get("value")
            if v is not None:
                z[i,j] = _num(v,fraction=True)
    cmap = LinearSegmentedColormap.from_list("rate",["#F0F6F7","#7CC0B9","#00574F"])
    ax.imshow(z,aspect="auto",cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,"NA" if np.isnan(v) else f"{v:.1%}",ha="center",va="center",
                color="white" if v>.68 else INK,weight="bold")
    ax.set_xticks(range(len(bins)),[label(b) for b in bins])
    ax.set_yticks(range(len(parts)),[label(p) for p in parts])
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.spines[:].set_visible(False)


@_chart
def observation(ax,rows,label,order,*,categories=None,unit="",xlabel="Opportunities"):
    """Stack mutually exclusive nonnegative counts. Supply explicit zeros for absent categories."""
    levels = _horizontal(ax, [{"time":t} for t in _keys(rows,"time",order)],label,order,unit)
    times = _keys(rows,"time",order)
    cells = _index(rows,"time","status")
    left = np.zeros(len(levels))
    for j,key in enumerate(_keys(rows,"status",categories)):
        counts = [cells.get((t,key),{}).get("count") for t in times]
        if any(type(x) is not int or x<0 for x in counts):
            raise ValueError("explicit integer counts required")
        ax.barh(range(len(times)),counts,left=left,height=.57,color=COLORS[j%5],
                edgecolor="white",lw=.7,hatch=("", "///", "...", "xx", "+")[j%5],label=label(key))
        left += counts
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(xlabel)
    n = len(times)
    ax.set_ylim(n+.44,-.65)
    ax.legend(loc="lower center",ncol=3,borderaxespad=0,handletextpad=.45)


@_chart
def curve(ax,rows,label,order,*,kind,domain,bins=5):
    """ROC, precision-recall, or reliability for explicit binary labels and in-domain scores."""
    from sklearn.metrics import roc_curve, precision_recall_curve
    from sklearn.calibration import calibration_curve
    if kind not in ("roc","pr","calibration") or not domain.strip():
        raise ValueError("specify curve and evaluation domain")
    y = [r["outcome"] for r in rows]
    if any(type(t) is not int or t not in (0,1) for t in y) or len(set(y))!=2:
        raise ValueError("explicitly select an evaluable two-class population")
    p = [_num(r["score"],fraction=kind=="calibration") for r in rows]
    if kind=="roc":
        x,z,_ = roc_curve(y,p,drop_intermediate=False)
        names = "False-positive rate","True-positive rate"
    elif kind=="pr":
        z,x,_ = precision_recall_curve(y,p)
        names = "Recall","Precision"
    else:
        z,x = calibration_curve(y,p,n_bins=bins,strategy="uniform")
        names = "Mean predicted probability","Observed fraction"
    if kind=="pr":
        ax.axhline(np.mean(y),ls=":",color=GRAY)
        ax.step(x,z,where="post",color=TEAL,label=label(domain))
    else:
        ax.plot([0,1],[0,1],":",color=GRAY)
        ax.plot(x,z,"o-",color=TEAL,label=label(domain))
    ax.set(xlabel=names[0],ylabel=names[1],xlim=(-.03,1.03),ylim=(-.03,1.03))
    ax.legend(loc="best")
