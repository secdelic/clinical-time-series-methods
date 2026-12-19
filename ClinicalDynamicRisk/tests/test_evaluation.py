"""Synthetic acceptance tests and slow independent ratio, pair and replay calculations."""
from dataclasses import replace
from random import Random
from unittest import TestCase, main

from clinical_dynamic_risk.evaluation import (
    prepare, compare_refresh, bootstrap_refresh, Event, Window, Fixed, Budget, replay, bootstrap_replay
)


def row(i, t, y, old, score, **kw):
    ids = dict(patient=f"p{i%4}", stay=f"s{i}", episode=f"e{i}", fold=f"f{i%2}")
    ref = dict(**ids, time=0, visible=0, score=old)
    data = dict(**ids, component=f"g{i%2}", key=f"k{i}-{t}", time=t,
                visible=t if score is not None else None, score=score, outcome=y,
                observed=y is not None, evaluable=y is not None, issued=True,
                eligible=True, reference=ref)
    data.update(kw)
    return data


def small():
    return [row(0,1,1,.5,.9), row(1,1,0,.5,.8), row(2,1,0,.2,.8),
            row(3,1,1,.1,.9), row(0,2,0,.5,.7), row(1,2,1,.5,.4),
            row(4,2,0,.1,.4), row(5,2,None,.3,.9)]


def brute(rows, arm):
    # Quadratic enumeration and precision at each positive's full tie boundary.
    pairs = [(r.outcome, r.score if arm else r.reference.score) for r in rows]
    pos = [s for y,s in pairs if y]
    neg = [s for y,s in pairs if not y]
    if not pos or not neg:
        return None
    wins = sum((x > z)+.5*(x == z) for x in pos for z in neg)
    ap = sum(sum(s >= x for s in pos)/sum(s >= x for _,s in pairs) for x in pos)
    return wins/(len(pos)*len(neg)), ap/len(pos), len(pos)*len(neg)


def sample(panel, unit, rng):
    groups = sorted(set(getattr(r,unit) for r in panel))
    return [(j, r) for j in range(len(groups))
            for pick in [rng.choice(groups)] for r in panel if getattr(r,unit) == pick]


class Ranking(TestCase):
    def test_hand(self):
        data = compare_refresh(prepare(small()))
        a,b = data["by_time"]
        # At 1, carry wins 1 + 1/2 of four pairs. Refresh wins all four.
        # At 2, carry wins 1 + 1/2 of two. Refresh wins 1/2.
        self.assertEqual((a["carry_auc"], a["refresh_auc"]), (.375, 1))
        self.assertEqual((b["carry_auc"], b["refresh_auc"]), (.75, .25))
        self.assertEqual((a["weight"], b["weight"]), (4/6,2/6))
        self.assertEqual(data["weighted_delta_auc"], .25)
        self.assertEqual(b["refresh_ap"], 1/3)
        self.assertEqual(data["common_n"], 7)
        self.assertEqual(b["unpaired"], {"unknown":1})

    def test_exclusions(self):
        rows = [row(0,2,1,.2,.3,reference=None), row(1,2,None,.1,.3),
                row(2,2,1,.2,None), row(3,2,0,.5,.1,evaluable=False), row(4,2,1,.3,.2),
                row(5,2,0,.2,.1,issued=False), row(6,2,1,.2,.1,eligible=False)]
        data = compare_refresh(prepare(rows), times=[2,3])
        a,b = data["by_time"]
        self.assertEqual((a["total"],a["n"],len(a["unpaired"])), (7,1,6))
        self.assertEqual((a["status"],b["status"]), ("single_class","empty"))
        self.assertIsNone(data["weighted_delta_auc"])
        self.assertIsNone(compare_refresh(prepare([]))["weighted_delta_auc"])
        ci = bootstrap_refresh(prepare(rows), unit="patient", draws=10, seed=0)
        self.assertEqual(ci["weighted"]["delta_auc"]["invalid"], 10)

    def test_identity(self):
        a = small()[0]
        b = a["reference"]
        for field, value in [("fold","other"), ("time",3), ("episode","xx"), ("visible",1),
                             ("patient","xx"), ("stay","xx")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                prepare([dict(a,reference=dict(b,**{field:value}))])
        with self.assertRaises(ValueError):
            prepare([dict(a,reference=None)], baselines=[b,b])
        for bad in [dict(a,visible=2),dict(a,score=float("nan")),dict(a,key=2),
                    dict(a,outcome=None),dict(a,outcome=2),dict(a,evaluable=1)]:
            with self.assertRaises(ValueError):
                prepare([bad])
        for bad in [dict(a,key="new"),dict(a,time=2),row(4,3,1,.3,.2,component="g1"),
                    row(4,3,1,.3,.2,fold="other",reference=None)]:
            with self.assertRaises(ValueError):
                prepare([a,bad])
        with self.assertRaises(ValueError):
            prepare([a], columns={"key":"episode"})

    def test_mapping(self):
        a = small()[0]
        ref = a.pop("reference")
        a["rank"] = a.pop("score")
        ref["initial"] = ref.pop("score")
        panel = prepare([a], columns={"score":"rank"}, baselines=[ref],
                        baseline_columns={"score":"initial"})
        self.assertEqual(panel, prepare([small()[0]]))

    def test_whole_cluster_against_explicit_copies(self):
        panel = prepare(small())
        for unit in ("patient","stay","component"):
            rng = Random(123)
            res = bootstrap_refresh(panel, unit=unit, draws=80, seed=123, keep_draws=True)
            for j in range(80):
                data = sample(panel,unit,rng)
                values = []
                for t in (1,2):
                    block = [r for _,r in data if r.time==t and r.evaluable]
                    a,b = brute(block,True), brute(block,False)
                    values.append((a[0]-b[0],a[1]-b[1],a[2]) if a else (None,None,0))
                for index,k in enumerate(("delta_auc","delta_ap")):
                    for cell, v in zip(res["by_time"],values,strict=True):
                        self.assertAlmostEqual(cell[k]["samples"][j],v[index])
                    den = sum(v[2] for v in values)
                    recomputed = sum(v[2]*v[index] for v in values if v[2])/den if den else None
                    fixed = (4*values[0][index]+2*values[1][index])/6 if all(v[2] for v in values) else None
                    self.assertAlmostEqual(res["weighted"][k]["samples"][j],recomputed)
                    self.assertAlmostEqual(res["fixed"][k]["samples"][j],fixed)
            self.assertGreater(res["weighted"]["delta_auc"]["valid"],0)
            self.assertGreater(res["fixed"]["delta_auc"]["invalid"],0)

    def test_custom_weights(self):
        ci = bootstrap_refresh(prepare(small()), unit="patient", draws=10, seed=99,
                               fixed_weights={1:0,2:1})
        self.assertEqual(ci["fixed"]["delta_auc"]["estimate"], -.5)
        with self.assertRaises(ValueError):
            bootstrap_refresh(prepare(small()), unit="stay", draws=1, seed=3, fixed_weights={1:1})


W = Window("ticks",4,True,True,2,2,"first","key")
F = Fixed(.5,"include")


def check(panel, events, window=W, rule=F, policy="refresh", links=None):
    return replay(panel, events, window=window, policy=policy, rule=rule, links=links)


def slow(copies, events, policy, fraction):
    # Expand physical copies with independent (copy, episode, event) keys.
    # Enumerate every cutoff and scan every earlier alarm without library helpers.
    scores = [(j,r,r.score if policy=="refresh" else r.reference.score) for j,r in copies]
    universe = {(j,e.episode,e.key):e.time for j,r in copies for e in events
                if e.episode==r.episode and e.matchable}
    best = []
    for cut in sorted({s for _,_,s in scores}, reverse=True):
        sent = []
        for j,r,s in sorted(scores, key=lambda item:item[1].time):
            if s>=cut and all((j,r.episode)!=(k,x.episode) or r.time-x.time>=2 for k,x in sent):
                sent.append((j,r))
        if len(best)<len(sent)<=fraction*len(scores):
            best = sent
    hits = {}
    matched = judged = 0
    for j,r in best:
        if not r.evaluable:
            continue
        judged += 1
        choices = [(t,tag) for tag,t in universe.items()
                   if tag[:2]==(j,r.episode) and r.time<=t<=r.time+4]
        if choices:
            matched += 1
            t,tag = min(choices)
            hits.setdefault(tag,t-r.time)
    return dict(hits=len(hits), duplicates=matched-len(hits), burden=len(best)/len(scores),
                recall=len(hits)/len(universe) if universe else None,
                early_recall=sum(x>=2 for x in hits.values())/len(universe) if universe else None,
                precision=len(hits)/judged if judged else None)


class Alarms(TestCase):
    def test_overlap_silence_lead(self):
        panel = prepare([row(0,t,1,.8,.8) for t in range(5)])
        events = [Event("e0",k,t,True) for k,t in [("a",2),("b",3),("c",4)]]
        a = check(panel,events)
        self.assertEqual(a["alarm_keys"],["k0-0","k0-2","k0-4"])
        self.assertEqual((a["raw"],a["suppressed"],a["duplicates"],a["zero_lead"]),(5,2,1,1))
        self.assertEqual((a["covered"],a["matchable"],a["hits"],a["early_recall"]),(3,3,2,1/3))
        self.assertEqual(a["first_hits"],{"a":("k0-0",2),"c":("k0-4",0)})
        self.assertEqual(check(panel,events,policy="initial")["covered"],3)
        self.assertEqual(check(panel,events,policy="initial")["matchable"],1)
        self.assertEqual(check(panel,events,policy="carry")["alarm_keys"],a["alarm_keys"])

    def test_bounds_and_links(self):
        panel = prepare([row(0,0,1,.5,.5)])
        events = [Event("e0","a",4,True),Event("e0","b",0,True),Event("e0","c",2,False)]
        for left,right in [(True,True),(False,True),(True,False),(False,False)]:
            a = check(panel,events,replace(W,left_closed=left,right_closed=right))
            self.assertEqual((a["target_events"],a["covered"],a["zero_lead"]),(2,left+right,int(left)))
        self.assertEqual(check(panel,events,links=[("k0-0","a")])["early_hits"],1)
        self.assertEqual(check(panel,events,links=[])["matchable"],0)
        for links in [[("k0-0","c")],[("x","a")],[("k0-0","a")]*2]:
            with self.assertRaises(ValueError):
                check(panel,events,links=links)
        with self.assertRaises(ValueError):
            check(panel,events+events)
        with self.assertRaises(ValueError):
            check(panel,events+[Event("e0","d",4,True)],replace(W,event_ties="reject"))
        self.assertEqual(check(panel,events,rule=Fixed(.5,"exclude"))["alarms"],0)
        self.assertIsNone(check(prepare([]),[])["recall"])

    def test_future_invariance_and_unknown(self):
        data = [row(0,t,1,.9,.9,exit_visible=4) for t in range(6)]
        altered = [dict(r,observed=False,evaluable=False,outcome=None) for r in data]
        for rule in (F,Budget(.5,"whole")):
            a = check(prepare(data),[Event("e0","a",3,True)],rule=rule)
            b = check(prepare(altered),[],rule=rule)
            for key in ("issued_keys","alarm_keys"):
                self.assertEqual(a[key],b[key])
            self.assertEqual((b["unknown"],b["known"],b["hits"]),(2,0,0))
        later = check(prepare([dict(r,exit_visible=5) for r in data]),[])
        self.assertEqual(a["alarm_keys"],later["alarm_keys"][:2])
        self.assertEqual(later["alarm_keys"][-1],"k0-4")
        a = check(prepare([row(0,0,1,.7,.7,evaluable=False)]),[Event("e0","a",2,True)])
        self.assertEqual((a["known_excluded"],a["hits"]),(1,0))

    def test_whole_ties_no_deployment_cut(self):
        exact = prepare([row(i,0,0,.5,100-i) for i in range(100)])
        self.assertEqual(check(exact,[],rule=Budget(.29,"whole"))["alarms"],29)
        panel = prepare([row(i,0,0,.5,.7) for i in range(3)])
        a = check(panel,[],rule=Budget(.6,"whole"))
        self.assertEqual(a["alarms"],0)
        self.assertNotIn("threshold",a)
        with self.assertRaises(ValueError):
            check(panel,[],rule=Fixed({"f0":.2},"include"))

    def test_fixed_distinct_policies(self):
        panel = prepare([row(i,t,1,.7 if i else .1,.9 if i==0 else .1)
                         for i in (0,1) for t in (0,2)])
        events = [Event("e0","v",3,True)]
        res = bootstrap_replay(panel,events,window=W,policy="refresh",reference="carry",
                               unit="stay",rule=F,draws=50,seed=11,keep_draws=True)
        self.assertFalse(res["budget_reselected"])
        self.assertEqual(res["delta"]["recall"]["estimate"],1)
        self.assertIn(2, res["delta"]["hits"]["samples"])
        self.assertIn(2, res["delta"]["duplicates"]["samples"])
        self.assertGreater(res["delta"]["recall"]["invalid"],0)

    def test_rebudget_and_duplicate_copies(self):
        data = [row(i,t,1 if i!=2 else None,old,s)
                for i,(old,scores) in enumerate([(.8,[.4,.9,.7]),(.3,[.8,.2,.8]),
                                                 (.7,[.3,.3,.6]),(.9,[.9,.9,.1]),(.4,[.7,.6,.7])])
                for t,s in enumerate(scores)]
        panel = prepare(data)
        events = [Event(f"e{i}",f"v{i}",3,True) for i in [0,1,3,4]]+[Event("e0","extra",4,True)]
        for unit in ("patient","stay","component"):
            rng = Random(17)
            result = bootstrap_replay(panel,events,window=W,policy="refresh",reference="carry",
                                      rule=Budget(.55,"whole"),unit=unit,seed=17,draws=50,keep_draws=True)
            for j in range(50):
                copies = sample(panel,unit,rng)
                a,b = [slow(copies,events,p,.55) for p in ("refresh","carry")]
                for k in a:
                    delta = a[k]-b[k] if a[k] is not None and b[k] is not None else None
                    self.assertAlmostEqual(result["delta"][k]["samples"][j],delta)
            self.assertTrue(result["budget_reselected"])


if __name__ == "__main__":
    main(verbosity=2)
