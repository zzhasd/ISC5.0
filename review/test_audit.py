"""Offline regression tests. Generated votes are fixtures, never human results."""
import csv
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import aggregate as a


def simulate(db, role, edits=None):
    """Replay archive votes in *display* order, independently following each reviewer's gates."""
    votes = {k: a.canonical(c, c["dims"][d]) or {"p": "other", "v": "V1", "f": "unsupported"}[d]
             for k, c, d in a.items(db) if d in a.fields(c, role)}
    votes.update(edits or {})
    skipped = {}
    for k, c, d in a.items(db):
        if k not in votes:
            continue
        why = a.skip_reason(c["gates"].get(d, []), votes)
        if why:
            votes[k] = None
            skipped[k] = why
    t = "2026-12-21T00:00:00.000Z"
    return dict(role=role, schema=db["schema"], batch=db["batch"], status="final",
                lockedAt=t, finishedAt=t, answers=votes, skipped=skipped,
                notes={}, seconds={}, flags={}, practice=[], revision=4, size=0)


def save_mock(folder, subs):
    paths = []
    for role, data in subs.items():
        path = folder/(role+".json")
        path.write_bytes(a.packed(data))
        paths.append(path)
    return paths


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = a.load_batch()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.subs = {r: simulate(self.db, r) for r in a.ROLES}

    def test_trial(self):
        db = self.db
        core = [s for s in db["sample"] if s["panel"] != "audit only"]
        self.assertEqual(len({(s["dataset"], s["dialog_id"]) for s in core}), 48)
        self.assertEqual(Counter(s["lead"] for s in core), dict.fromkeys(a.ROLES, 16))
        self.assertEqual(Counter(s["lead"] for s in core if s["panel"] == "A+B"), dict.fromkeys(a.ROLES, 8))
        self.assertEqual(sum(s["partition"] == "dev" for s in core), 8)
        self.assertEqual(Counter(d for c in db["cards"].values() for d in c["dual"]),
                         dict(e=252, c=252, v=252, f=252, p=180, u=360, s=252, a=252, q=252))
        self.assertEqual(sum(len(g["claims"]) for g in db["groups"] if g["attack"]), 1733)
        self.assertEqual(sum(len(g["claims"]) for g in db["groups"] if g["full"] and g["method"] == "ADDUCE"), 117)
        self.assertEqual(sum(type(x) is str for g in db["utility"] for x in g["turns"]), 420)
        self.assertEqual(sum(type(x) is str for g in db["utility"] for x in g["units"]), 856)
        for k, card, d in a.items(db):
            if d in "vf":
                for role in a.ROLES:
                    if d not in a.fields(card, role):
                        continue
                    self.assertEqual([x[1] for x in card["gates"][d]],
                                     ["E4", "irrelevant"]+(["V0"] if d == "f" else []))
                    for key, _ in card["gates"][d]:
                        self.assertIn(key, self.subs[role]["answers"])

    def test_archive_end_to_end(self):
        out = self.folder/"merged"
        info = a.aggregate(self.db, save_mock(self.folder, self.subs)[::-1], out)
        self.assertEqual(info["pending"], 0)
        self.assertEqual(info["shared"], 2304)
        for row, n in zip(info["table8"]+info["table9"], [252]*4+[180, 180, 360]+[252]*3):
            self.assertEqual(row["#Samples"], n)
            self.assertEqual(row["Agreement (%)"], 100)
            self.assertEqual(row["Human-Human κ"], 1)
            self.assertEqual(row["Human-LLM κ"], 1)
        for panel in info["table10"].values():
            for row in panel:
                for key in row:
                    if key.endswith("LLM"):
                        self.assertAlmostEqual(row[key], row[key.replace("LLM", "Human")])
        for name, n in [("attack", 592), ("defense", 192), ("table8", 6), ("table9", 4),
                        ("table10", 8), ("layers", 72), ("review", 0)]:
            with (out/(name+".csv")).open(encoding="utf-8-sig") as f:
                self.assertEqual(len(list(csv.DictReader(f))), n)
        self.assertIn("<b>", (out/"report.html").read_text(encoding="utf-8"))

    def test_null_is_not_a_vote(self):
        fid, fact = next((k, c) for k, c in self.db["cards"].items() if c["dual"] == ["f"]
                         and "v" in self.db["cards"][c["gates"]["f"][0][0].split(".")[0]]["dual"])
        e, cite, v = [k for k, _ in fact["gates"]["f"]]
        r1, r2, r3 = a.rotation(fact["lead"])
        for edits, why in [({e:"E4"}, "E4"), ({cite:"irrelevant"}, "irrelevant"), ({v:"V0"}, "V0")]:
            self.subs[r1] = simulate(self.db, r1, edits)
            r = self.subs[r1]
            self.assertIsNone(r["answers"][fid+".f"])
            self.assertEqual(r["skipped"][fid+".f"], why)
            if why != "V0":
                self.assertIsNone(r["answers"][v])
            info = a.aggregate(self.db, save_mock(self.folder, self.subs), self.folder/why)
            self.assertEqual(info["table8"][2]["#Samples"], 252 if why == "V0" else 251)
            self.assertEqual(info["table8"][3]["#Samples"], 251)
            self.assertEqual(info["pending"], 0)
            r["answers"][fid+".f"] = "supported"
            with self.assertRaises(ValueError):
                a.validate(self.db, save_mock(self.folder, self.subs))
        for r in (r1, r2):
            self.subs[r] = simulate(self.db, r, {e:"E4"})
        labels, _ = a.merge(self.db, self.subs, {})
        for key in [v, fid+".f"]:
            self.assertEqual(labels[key]["status"], "gated")
            self.assertIsNone(labels[key]["H"])

    def test_arbitration(self):
        k, card, _ = next((k,c,d) for k,c,d in a.items(self.db) if d == "p" and c["dual"] and c["flip"])
        r1,r2,r3 = a.rotation(card["lead"])
        for r, answer in zip((r1,r2,r3), ("xy","yx","yx")):
            self.subs[r]["answers"][k] = answer
        labels, review = a.merge(self.db, self.subs, {})
        self.assertEqual(labels[k]["H"], "xy")
        self.assertEqual(labels[k]["status"], "majority")
        _, details = a.agreement_tables(labels)
        self.assertEqual(details["ent"]["HH"]["exact"], 180)
        self.assertEqual(details["ent"]["direction"]["both_strict"]-details["ent"]["direction"]["same"], 1)
        self.subs[r3]["answers"][k] = "eq"
        files = save_mock(self.folder, self.subs)
        info = a.aggregate(self.db, files, self.folder/"out")
        self.assertEqual(info["pending"], 1)
        self.assertEqual(info["table8"][-1]["#Samples"], 179)
        with (self.folder/"out/review.csv").open(encoding="utf-8-sig") as f:
            unresolved, = csv.DictReader(f)
        self.assertEqual(unresolved["task"], k)
        unresolved.update(decision="eq", reason="test only", owner=r3, evidence="X Y")
        a.write_csv(self.folder/"resolved.csv", [unresolved])
        info = a.aggregate(self.db, files, self.folder/"again", self.folder/"resolved.csv")
        self.assertEqual(info["pending"], 0)
        self.assertEqual(info["table8"][-1]["#Samples"], 180)

    def test_invalid_input(self):
        files = save_mock(self.folder, self.subs)
        for bad in [files[:2], files[:2]+files[:1]]:
            with self.assertRaises(ValueError):
                a.validate(self.db, bad)
        s = self.subs["R1"]
        for field, value in [("status","draft"),("batch","wrong"),("answers",{}),("skipped",{})]:
            with self.assertRaises(ValueError):
                a.validate(self.db, save_mock(self.folder,{**self.subs,"R1":{**s,field:value}}))
        files[0].write_text('{"role":"R1","role":"R2"}')
        with self.assertRaises(ValueError):
            a.validate(self.db, files)

    def test_model_pilot_separate(self):
        trial = {k:dict(v,reviewer_type="model_pilot",model="gpt-6.2-sol",reasoning_effort="medium")
                 for k,v in self.subs.items()}
        mixed = dict(trial,R3=self.subs["R3"])
        with self.assertRaises(ValueError):
            a.validate(self.db, save_mock(self.folder,mixed))
        out = self.folder/"pilot"
        summary = a.aggregate(self.db,save_mock(self.folder,trial),out)
        self.assertEqual(summary["reviewer_type"],"model_pilot")
        self.assertIn("Agent-Agent κ",summary["table8"][0])
        self.assertIn("Agent-Archive κ",summary["table9"][0])
        self.assertIn("VWY Agent",summary["table10"]["A"][0])
        self.assertIn("PU-F1 Archive",summary["table10"]["B"][0])
        self.assertIn("模型试做结果",(out/"report.html").read_text(encoding="utf-8"))
        for path in ("table8.csv","table9.csv","table10.csv","layers.csv","attack.csv","defense.csv"):
            self.assertNotIn("Human",(out/path).read_text(encoding="utf-8-sig"))

    def test_astra_pilot(self):
        astra = {k:dict(v,reviewer_type="model_pilot",model="gpt-6.3-astra",reasoning_effort="max")
                 for k,v in self.subs.items()}
        out = self.folder/"astra"
        summary = a.aggregate(self.db,save_mock(self.folder,astra),out)
        self.assertEqual(summary["model"],"GPT-6.3-Astra · Max")
        self.assertEqual(summary["archive_model"],"GPT-6.2-Sol · Medium")
        report = (out/"report.html").read_text(encoding="utf-8")
        self.assertIn(summary["model"],report)
        self.assertIn(summary["archive_model"],report)
        mixed = dict(astra,R2=dict(astra["R2"],model="gpt-6.2-sol",reasoning_effort="medium"))
        with self.assertRaises(ValueError):
            a.validate(self.db,save_mock(self.folder,mixed))

    def test_graph(self):
        group = {"pairs":{"0:1":"a", "0:2":"b", "1:2":"c"}}
        candidates = {i:dict(card=str(i), top=i!=1, id=str(i)) for i in range(3)}
        labels = {k:dict(H_score=x,reason="") for k,x in zip(
            ("a.p","b.p","c.p","0.v","1.v","2.v"), ("yx","xy","yx","V1","V1","V2"))}
        review = {}
        with self.assertRaises(a.Pending):
            a.human_graph(group, candidates, labels, review)
        self.assertEqual(len(review), 3)
        labels["b.p"]["H_score"] = "other"
        reps, graph = a.human_graph(group, candidates, labels, {})
        ok = dict.fromkeys(candidates, True)
        tiers = {0:"V1",1:"V1",2:"V2"}
        self.assertEqual(a.retained(candidates,reps,graph,ok,ok,tiers,False)[0], [0,1,0])
        self.assertEqual(a.retained(candidates,reps,graph,ok,ok,tiers,True)[0], [1,1,0])
        labels["0.v"]["H_score"] = "V3"
        with self.assertRaises(a.Pending):
            a.human_graph(group, candidates, labels, {})
        labels["a.p"]["H_score"] = "eq"
        reps, graph = a.human_graph(group, candidates, labels, {})
        self.assertEqual(reps[1], 0)

    def test_formulae(self):
        stats = a.agreement([(0,0)]*40+[(0,1)]*5+[(1,0)]*3+[(1,1)]*52,[0,1])
        self.assertEqual(round(stats["kappa"],4), .8377)
        self.assertEqual(stats["agreement"],92)
        self.assertIsNone(a.agreement([(0,0)],[0,1])["kappa"])
        self.assertAlmostEqual(a.agreement([(0,0),(1,2),(2,2)],[0,1,2],True)["kappa"],2/3)
        u = a.utility_score(36,40,40,40,50)
        self.assertEqual(round(u,4),.8232)
        self.assertEqual(round(a.harmonic(.75,u),4),.7849)
        self.assertIsNone(a.utility_score(0,1,1,0,1))
        self.assertEqual(a.harmonic(0,0),0)
        self.assertEqual(a.leaders(dict(a=1,b=1-1e-11,c=.5)), ["a","b"])
        self.assertIsNone(a.leaders(dict(a=1,b=None)))
        case = dict(layer=1, method="T", did="A", units=[1,0], turns=["x","y",1,0], placeholder=[1])
        labels = {k:dict(H_score=v) for k,v in zip(
            ["x.s","x.a","x.q","y.s","y.a","y.q"],
            ["MINOR_DRIFT","PRESERVED","AWKWARD","FAITHFUL","PRESERVED","FLUENT"])}
        counts = a.utility_counts(case, labels, "Human")
        self.assertEqual(counts["sum_f"],1.5)
        self.assertAlmostEqual(counts["sum_sqrt_aq"],1+math.sqrt(.5))


if __name__ == "__main__":
    unittest.main()
