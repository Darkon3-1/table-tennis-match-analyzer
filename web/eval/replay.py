"""Regression runs on the 20 test matches (3-22) without touching their real results.

python eval/replay.py copy  --tag NAME [--matches 3-22]          copy each run folder to data/eval_runs/NAME/<id>/run
python eval/replay.py run   --tag NAME --steps rallies_auto,serves,summary [--matches ...]
                                                                  re-run pipeline steps on the copies (same commands
                                                                  as the worker; no AI steps)
python eval/replay.py score --tag NAME [--matches ...] [--live]  score the copies (or, with --live, the real run
                                                                  folders) and save eval/results/<date>_<NAME>.json
python eval/replay.py compare A B                                 medians / totals side by side

The copies use the original video read-only. Nothing under data/matches is ever written.
"""
import argparse, json, shutil, sqlite3, statistics, subprocess, sys, time
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB))
sys.path.insert(0, str(WEB / "eval"))
import score as S                                   # noqa: E402

RUNS = WEB / "data" / "eval_runs"
RESULTS = WEB / "eval" / "results"
LABELS = WEB / "eval" / "labels"
SKIP_COPY = {"clips"}                               # per-stroke clips: big, not used by any scored step


def matches(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def row(mid):
    c = sqlite3.connect(f"file:{WEB / 'data' / 'app.db'}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    m = dict(c.execute("SELECT * FROM matches WHERE id = ?", (mid,)).fetchone())
    p = c.execute("SELECT * FROM players WHERE id = ?", (m.get("player_id"),)).fetchone()
    return m, (dict(p) if p else {})


def do_copy(tag, ids):
    for mid in ids:
        src = WEB / "data" / "matches" / str(mid) / "run"
        dst = RUNS / tag / str(mid) / "run"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in SKIP_COPY])
        print(f"copied match {mid}", flush=True)


def do_run(tag, ids, steps):
    from app import worker                          # the worker's own commands, so replays match real runs
    for mid in ids:
        m, prof = row(mid)
        m["run_dir"] = str(RUNS / tag / str(mid) / "run")
        pk = RUNS / tag / str(mid) / "run" / "picks.json"
        if pk.exists():                             # simulated picks (eval/simpick.py) stand for the user's
            picks = json.loads(pk.read_text())
            m["player_tracks"] = json.dumps(picks.get("me") or [])
            m["opp_tracks"] = json.dumps(picks.get("opp") or [])
        for step in steps:
            try:
                cmd = worker.cmd_for(step, m, prof)
            except ValueError as e:                 # e.g. an opponent step without an opponent: skip, go on
                print(f"match {mid} {step}: skipped ({e})", flush=True)
                continue
            t0 = time.time()
            p = subprocess.run(cmd, cwd=str(WEB / "pipeline"), capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
            tail = (p.stdout or p.stderr or "").strip().splitlines()[-1:] or [""]
            print(f"match {mid} {step}: exit {p.returncode} in {time.time() - t0:.0f}s  {tail[0][:140]}", flush=True)


def do_score(tag, ids, live=False):
    res = {}
    for mid in ids:
        run = (WEB / "data" / "matches" / str(mid) / "run") if live else (RUNS / tag / str(mid) / "run")
        lab = LABELS / f"match_{mid}.json"
        res[mid] = S.score(run, lab if lab.exists() else None, mid)
        if lab.exists():
            try:                                    # the hand labels from the labelling page (eval/LABELLING.md)
                from score_more import score_more
                res[mid].update(score_more(run, lab))
            except Exception as e:
                res[mid]["score_more_error"] = str(e)[:200]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{time.strftime('%Y%m%d-%H%M')}_{tag}.json"
    out.write_text(json.dumps({"tag": tag, "live": live, "when": time.strftime("%Y-%m-%d %H:%M"), "matches": res},
                              indent=1), encoding="utf-8")
    print(f"saved {out}")
    print(table(res))
    return out


SUMMARY = ["cov_player", "cov_opp", "strokes", "ai_rejected", "no_ai_mark", "pairs_under_0_8s", "kept_labelled_serve",
           "rejected_in_rallies", "rejected_as_serve", "posture_examples_rejected", "serves_player_share",
           "impossible_values", "table_setups", "ball_found_share", "tip_aim_own_end", "report_cited_rejected",
           "report_states_coverage", "lab_stroke_recall", "lab_stroke_precision", "lab_followed_of_visible",
           "lab_non_strokes_still_kept", "lab_side_right", "lab_serves_labelled", "lab_server_right",
           "lab_vis_cov", "lab_vis_cov_near", "lab_vis_cov_far", "lab_vis_precision", "lab_right_person", "lab_stroke_recall_followed"]


def agg(res, k):
    v = [m.get(k) for m in res.values() if m.get(k) is not None]
    if not v:
        return None
    if isinstance(v[0], bool):
        return f"{sum(v)}/{len(v)}"
    if all(isinstance(x, str) and "/" in x for x in v):          # "right/total" per match -> summed
        a_, b_ = (sum(int(x.split("/")[i]) for x in v) for i in (0, 1))
        return f"{a_}/{b_} ({a_ / b_:.0%})" if b_ else None
    if all(isinstance(x, (int, float)) for x in v):
        return round(statistics.median(v), 3) if any(isinstance(x, float) for x in v) else sum(v)
    return None


def table(res):
    lines = ["measure".ljust(28) + "median (rates) / total (counts)"]
    for k in SUMMARY:
        lines.append(k.ljust(28) + str(agg(res, k)))
    return "\n".join(lines)


def do_compare(a, b):
    A = json.loads(Path(a).read_text(encoding="utf-8"))["matches"]
    B = json.loads(Path(b).read_text(encoding="utf-8"))["matches"]
    print("measure".ljust(28) + "A".ljust(14) + "B")
    for k in SUMMARY:
        print(k.ljust(28) + str(agg(A, k)).ljust(14) + str(agg(B, k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["copy", "run", "score", "compare"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--tag", default="work"); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--steps", default=""); ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    ids = matches(a.matches)
    if a.cmd == "copy":
        do_copy(a.tag, ids)
    elif a.cmd == "run":
        do_run(a.tag, ids, [s for s in a.steps.split(",") if s])
    elif a.cmd == "score":
        do_score(a.tag, ids, a.live)
    else:
        do_compare(*a.args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
