"""Headless artist and export checks, using only synthetic examples."""
import copy
import gc
import tempfile
import unittest
import weakref
from pathlib import Path
from xml.etree import ElementTree

import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from clinical_dynamic_risk import plotting as p


class TestGraphics(unittest.TestCase):
    def test_forest(self):
        raw = [dict(t=3,x=.2,l=-.1,u=.4),dict(t=1,x=-.2,l=None,u=None),
               dict(t=4,x=-99,l=None,u=None)]
        before = copy.deepcopy(raw)
        f,a = p.forest(raw,order=[1,2,3,4],columns=dict(time="t",estimate="x",lower="l",upper="u"),
                       source="Synthetic",sample="Patients",unit="h",missing=(-99,))
        self.assertEqual([t.get_text() for t in a.get_yticklabels()],["1 h","2 h","3 h","4 h"])
        self.assertEqual([t.get_text() for t in a.texts],["NA","NA"])
        self.assertEqual(len(a.collections),1)
        np.testing.assert_allclose(a.collections[0].get_segments()[0],[[-.1,2],[.4,2]])
        self.assertEqual([float(l.get_xdata()[0]) for l in a.lines if l.get_marker() in ("D","o")],[-.2,.2])
        self.assertEqual(len(a.legend_.texts),2)
        self.assertEqual(raw,before)
        self.assertIn("Patients",a.get_xlabel())
        for r in [dict(lower=0),dict(lower=.4,upper=.3)]:
            with self.assertRaises(ValueError):
                p.forest([dict(time=0,estimate=.2,**r)])
        with self.assertRaises(ValueError):
            p.forest(raw*2,columns=dict(time="t",estimate="x"))

    def test_existing_axes_and_point_only(self):
        f,a = plt.subplots()
        try:
            self.assertEqual(p.forest([dict(time=1,estimate=.02)],ax=a),(f,a))
            self.assertFalse(a.collections)
            self.assertEqual(a.legend_.texts[0].get_text(),"Estimate only")
        finally:
            plt.close(f)
        _,a = p.dumbbell([dict(time=4,carry_auc=.6,refresh_auc=.6),
                          dict(time=8,carry_auc=None,refresh_auc=None)])
        self.assertEqual(len(a.legend_.texts),2)
        self.assertEqual([l.get_xdata()[0] for l in a.lines if len(l.get_xdata())==1],[.6,.6])
        self.assertEqual(a.get_xlim(),(0.,1.))

    def test_burden(self):
        _,a = p.burden_recall([dict(policy="X",burden=.1,recall=.2),dict(policy="X",burden=.3,recall=.6)])
        np.testing.assert_allclose(a.lines[0].get_xydata(),[[.1,.2],[.3,.6]])
        _,a = p.burden_recall([dict(policy="X",burden=.1,recall=None)])
        self.assertFalse(a.lines)
        with self.assertRaises(ValueError):
            p.burden_recall([dict(policy="X",mode=m,burden=.1,recall=.2) for m in ("fixed","budget")])

    def test_lead_time(self):
        data = [dict(lead=10,count=2),dict(lead=0,count=1)]
        _,a = p.lead_time(data,unit="min",targets=4,order=[0,5,10])
        np.testing.assert_allclose(a.lines[0].get_ydata(),[.75,.5,.5])
        np.testing.assert_allclose([b.get_height() for b in a.patches],[.25,0,.5])
        with self.assertRaises(ValueError):
            p.lead_time(data,unit="min",targets=2)
        _,a = p.lead_time([dict(lead=0,count=0)],unit="h",targets=0)
        self.assertEqual(a.texts[0].get_text(),"No target events")

    def test_composition_and_missing(self):
        _,a = p.observation([dict(time=1,status="y",count=4),dict(time=1,status="n",count=1)])
        self.assertEqual([(b.get_x(),b.get_width()) for b in a.patches],[(0,4),(4,1)])
        with self.assertRaises(ValueError):
            p.observation([dict(time=1,status="x",count=-1)])
        _,a = p.heatmap([dict(partition="a",budget="B",value=.5)],budgets=["B","C"])
        self.assertEqual([t.get_text() for t in a.texts],["50.0%","NA"])
        self.assertTrue(a.images[0].get_array().mask[0,1])

    def test_curves(self):
        rows=[dict(outcome=y,score=x) for y,x in [(1,.9),(0,.4),(1,.6),(0,.1)]]
        for kind in ("roc","pr","calibration"):
            _,a=p.curve(rows,kind=kind,domain="Held-out cases")
            self.assertEqual(len(a.lines),2)
            self.assertEqual(a.legend_.texts[0].get_text(),"Held-out cases")
            if kind=="roc":
                self.assertAlmostEqual(np.trapezoid(a.lines[1].get_ydata(),a.lines[1].get_xdata()),1)
            with self.assertRaises(ValueError):
                p.curve(rows[:1],kind=kind,domain="No controls")

    def test_isolation_geometry_and_release(self):
        nums=plt.get_fignums()
        original=mpl.rcParams.copy()
        for chart in (p.forest,p.dumbbell,p.burden_recall,p.heatmap,p.observation,p.lead_time):
            _,a=chart([])
            self.assertFalse(a.axison)
        fig,a = p.forest([dict(time="huge",estimate=.1)],size=(7,4),labels={"huge":"Long label "*14})
        fig.canvas.draw()
        for text in a.get_yticklabels()+a.legend_.texts+[a.xaxis.label]:
            self.assertTrue(fig.bbox.contains(*text.get_window_extent().get_points()[0]))
            self.assertTrue(fig.bbox.contains(*text.get_window_extent().get_points()[1]))
        with tempfile.TemporaryDirectory() as d:
            for ext in ("svg","png","pdf","tiff"):
                path=p.export(fig,Path(d)/("plot."+ext),dpi=120)
                if ext in ("png","tiff"):
                    with Image.open(path) as im:
                        self.assertEqual(im.size,(840,480))
                        im.load()
                if ext=="pdf":
                    self.assertIn(b"/FontFile2",path.read_bytes())
                if ext=="svg":
                    svg=ElementTree.parse(path).getroot()
                    self.assertEqual(svg.get("width"),"504pt")
                    self.assertTrue(svg.findall(".//{*}text"))
        self.assertEqual(plt.get_fignums(),nums)
        self.assertEqual({k:v for k,v in original.items() if k!="backend"},
                         {k:v for k,v in mpl.rcParams.copy().items() if k!="backend"})
        ref=weakref.ref(fig)
        del text,a,fig
        gc.collect()
        self.assertIsNone(ref())


if __name__=="__main__":
    unittest.main(verbosity=2)
