"""Synthetic examples only. All inference is explicit and precedes chart creation."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from clinical_dynamic_risk import plotting as plot
from clinical_dynamic_risk.evaluation import Budget, replay, bootstrap_refresh


def gallery(task):
    if task not in {"hypotension","kidney"}:
        raise ValueError("unknown synthetic task")
    with redirect_stdout(StringIO()):
        data = runpy.run_path(str(Path(__file__).with_name(task+".py")))
    panel, events, window = (data[k] for k in ("panel","events","window"))
    time = sorted({r.time for r in panel})
    comparison = data["paired"]
    boot = bootstrap_refresh(panel, times=time[1:], unit="patient", seed=48, draws=250)
    budgets = [.1,.25,.4,.55]
    policies = ["initial","carry","refresh"]
    paths = [replay(panel,events,window=window,policy=k,rule=Budget(b,"whole"))
             for k in policies for b in budgets]
    result = replay(panel,events,window=window,policy="refresh",rule=Budget(.4,"whole"))
    lead = Counter(delta for _,delta in result["first_hits"].values())
    groups = sorted({r.component for r in panel})
    rates = []
    for i,g in enumerate(groups):
        sub = [r for r in panel if r.component==g]
        kept = {r.episode for r in sub}
        targets = [e for e in events if e.episode in kept]
        for budget in budgets:
            out = replay(sub,targets,window=window,policy="refresh",rule=Budget(budget,"whole"))
            rates.append(dict(partition=f"Group {i+1}",budget=f"{budget:.0%}",value=out["recall"]))
    statuses = ("Observed","Unknown","After exit") if task=="kidney" else ("Observed","Unknown")
    counts = Counter((r.time, "After exit" if not r.active else "Observed" if r.observed else "Unknown")
                     for r in panel)
    states = [dict(time=t,status=k,count=counts[t,k]) for t in time for k in statuses]
    name = "Recurrent hypotension" if task=="hypotension" else "Dynamic renal deterioration"
    with plot.style():
        fig = Figure(figsize=(11,10.5),layout="constrained")
        FigureCanvasAgg(fig)
        fig.get_layout_engine().set(w_pad=.23,h_pad=.18,hspace=.06,wspace=.045)
        axes = fig.subplots(3,2).flat
        fig.suptitle(name+"   /   Synthetic example",weight="bold",fontsize=16,color=plot.INK)
        plot.forest(boot,ax=axes[0],unit=window.unit,interval="95% CI",
                    title="A    Refresh minus carry",sample="Patient bootstrap, 250 draws")
        plot.dumbbell(comparison,ax=axes[1],unit=window.unit,title="B    Rankings at the same time",
                      sample="Jointly evaluable opportunities")
        plot.burden_recall(paths,ax=axes[2],labels={k:k.title() for k in policies},
                           title="C    Alarm burden and event recall",threshold="Retrospective budgets")
        plot.lead_time([dict(lead=k,count=v) for k,v in lead.items()],ax=axes[3],unit=window.unit,
                       targets=result["target_events"],title="D    Lead time at first matched alert",
                       threshold="Refresh at 40% retrospective budget")
        plot.heatmap(rates,ax=axes[4],title="E    Event recall within site groups",
                     sample="Refresh, budget applied separately per group")
        plot.observation(states,ax=axes[5],unit=window.unit,title="F    Observation status",
                         sample="All scheduled opportunities")
        return fig


if __name__=="__main__":
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else Path("gallery")
    dest.mkdir(parents=True,exist_ok=True)
    for task in ("hypotension","kidney"):
        fig = gallery(task)
        for ext in ("svg","pdf","png"):
            plot.export(fig,dest/(task+"."+ext))
        fig.clear()
