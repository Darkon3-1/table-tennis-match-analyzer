"""Report inputs against the labels (plan 5.1): what a report built from a run folder would cite, and how much of it
is real rally strokes. No AI calls: it scores the code-made report inputs (app/report.aggregate), the part that decides
what CAN be cited, plus, with --reports, what the saved report.json files did cite.

python eval/report_check.py --tag NAME [--matches 3-22] [--reports] [--old]
  --old      the aggregation without the stroke context (the behaviour before plan 5.1), for a before/after
  --reports  also score the report.json in each run folder (what the model actually cited)

Needs TT_DATA pointing at a scratch data folder (app.db is opened by the app modules; nothing is written to it).
Labels: eval/labels/match_<N>.json (serves, not_strokes, stroke_windows). A cited time counts as
  serve  - near a labelled serve of the player (+-0.4 s)        non   - a labelled non-stroke (+-0.1 s)
  rally  - a labelled real stroke in a stroke window (+-0.35 s)  ?     - not covered by the labels
"real share" = rally / (rally + serve + non), over the cited times the labels cover. A serve rule's (SRV-*) citations
of serves count as real: that rule is about serves.
"""
import argparse, json, os, statistics, sys
from bisect import bisect_left
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))


def load(p, d=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return d


def near(ts, t, tol):
    ts = sorted(ts)
    i = bisect_left(ts, t - tol)
    return i < len(ts) and ts[i] <= t + tol


def labels(mid):
    L = load(WEB / "eval" / "labels" / f"match_{mid}.json", {}) or {}
    serves = [x["t"] for x in L.get("serve_truth", []) if x.get("is_serve")]
    serves += [x["t"] for x in L.get("serves", []) if x.get("server") == "player"]
    for w in L.get("stroke_windows", []):
        serves += list(w.get("serve_times") or [])
    nons = [x["t"] for x in L.get("not_strokes", [])]
    real = [t for w in L.get("stroke_windows", []) for t in (w.get("real_times") or []) if not near(serves, t, 0.4)]
    return serves, nons, real


def kind(t, lab):
    serves, nons, real = lab
    return "serve" if near(serves, t, 0.4) else "non" if near(nons, t, 0.1) else "rally" if near(real, t, 0.35) else "?"


def cites_from_agg(agg):
    """What a report would cite: the top 3 candidates' times (top issues) and the strengths' times."""
    top = [(c["rule"], t) for c in agg["candidates"][:3] for t in c["times"][:6]]
    good = [(g["rule"], t) for g in agg["good_form"][:5] for t in g["times"][:6]]
    return top, good


def cites_from_report(rep):
    top = [(i.get("rule"), t) for i in rep.get("top_issues") or [] for t in i.get("times") or []]
    good = [(s.get("rule"), t) for k in ("strengths", "other_findings") for s in rep.get(k) or []
            for t in s.get("times") or []]
    return top, good


def tally(pairs, lab):
    """A serve rule (SRV-*) is about serves: its serve citations are the right strokes and count with "rally" (the
    real strokes for that rule); for every other rule a serve is the wrong stroke."""
    c = {"serve": 0, "non": 0, "rally": 0, "?": 0}
    for rule, t in pairs:
        k = kind(t, lab)
        if k == "serve" and str(rule or "").upper().startswith("SRV"):
            k = "rally"
        c[k] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--reports", action="store_true"); ap.add_argument("--old", action="store_true")
    a = ap.parse_args()
    from app import report
    if a.old:
        report.stroke_context = lambda run: {}
    a_, _, b_ = a.matches.partition("-")
    ids = range(int(a_), int(b_) + 1) if b_ else [int(a_)]
    tot = {k: {"serve": 0, "non": 0, "rally": 0, "?": 0} for k in ("top", "good", "rep_top", "rep_good")}
    rows = []
    for mid in ids:
        run = WEB / "data" / "eval_runs" / a.tag / str(mid) / "run"
        lab = labels(mid)
        agg = report.aggregate(run)
        top, good = cites_from_agg(agg)
        t1, g1 = tally(top, lab), tally(good, lab)
        for k in t1:
            tot["top"][k] += t1[k]; tot["good"][k] += g1[k]
        row = {"match": mid, "top_rules": [c["rule"] for c in agg["candidates"][:3]],
               "top": t1, "good": g1, "left_out": agg.get("left_out"), "judged": agg["judged_strokes"],
               "ends": [c.get("ends") for c in agg["candidates"][:3]]}
        if a.reports:
            rep = load(run / "report.json") or {}
            rt, rg = cites_from_report(rep)
            row["rep_top"], row["rep_good"] = tally(rt, lab), tally(rg, lab)
            row["rep_top_rules"] = [i.get("rule") for i in rep.get("top_issues") or []]
            for k in t1:
                tot["rep_top"][k] += row["rep_top"][k]; tot["rep_good"][k] += row["rep_good"][k]
        rows.append(row)
        print(mid, row["top_rules"], "top", t1, "good", g1, "left out", row["left_out"])

    def share(c):
        n = c["rally"] + c["serve"] + c["non"]
        return f"{c['rally']}/{n} = {c['rally'] / n:.0%}" if n else "n/a"
    print("\nWould-be top-issue citations:", tot["top"], "real share", share(tot["top"]))
    print("Would-be strength citations:", tot["good"], "real share", share(tot["good"]))
    allc = {k: tot["top"][k] + tot["good"][k] for k in tot["top"]}
    print("All would-be citations real share:", share(allc))
    first = [r["top_rules"][0] for r in rows if r["top_rules"]]
    print(f"Matches with a top candidate: {len(first)}/{len(rows)}; RPS-01 first in {first.count('RPS-01')}")
    if a.reports:
        print("Saved reports, top issues:", tot["rep_top"], share(tot["rep_top"]), "| strengths+other:",
              tot["rep_good"], share(tot["rep_good"]))
    out = WEB / "eval" / "results" / f"report_check_{a.tag}{'_old' if a.old else ''}.json"
    out.write_text(json.dumps({"rows": rows, "totals": tot}, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
