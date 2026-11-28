"""Run the app's AI step (analyze) and report on COPIES of the test matches, to measure the AI-dependent targets of
the feature plan (serves labelled as serves, report top issues on real rally strokes, report states coverage).

python eval/ai_replay.py --tag p2 --matches 3-22 [--lanes 3] [--report-only]

Uses the owner's AI connection (real AI calls: they count towards the ChatGPT plan). The real matches are not
touched: each copy's run folder is used instead of the match's own; usage is recorded without a match id (so the
real matches' cost display is unchanged) and the progress history is not updated.
"""
import argparse, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB)); sys.path.insert(0, str(WEB / "eval"))
from replay import matches  # noqa: E402
from app import ai, analyze, db, report, progress  # noqa: E402

TAG = None
_one = db.one


def _one_copy(sql, *args):
    """matches rows point at the copy's run folder."""
    row = _one(sql, *args)
    if row and "FROM matches" in sql and "run_dir" in row and TAG:
        row = dict(row)
        row["run_dir"] = str(WEB / "data" / "eval_runs" / TAG / str(row["id"]) / "run")
    return row


def _complete(uid, step, instructions, parts, log=None, match_id=None, **kw):
    return ai.complete(uid, step, instructions, parts, log=log, match_id=None, **kw)


CLASSIFY_ONLY = False


def one(mid, report_only):
    t0 = time.time()
    try:
        if not report_only:
            tot = analyze.run(mid, complete=_complete, classify_only=CLASSIFY_ONLY)
            print(f"match {mid}: AI check{'' if CLASSIFY_ONLY else ' + judging'} done ({tot.get('calls')} calls, "
                  f"{time.time() - t0:.0f} s)", flush=True)
            if CLASSIFY_ONLY:
                return
        report.run(mid, complete=_complete)
        print(f"match {mid}: report done ({time.time() - t0:.0f} s)", flush=True)
    except Exception as e:
        print(f"match {mid}: FAILED {e}\n{traceback.format_exc()[-600:]}", flush=True)


def main():
    global TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p2"); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--lanes", type=int, default=3); ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--classify-only", action="store_true", help="only the AI stroke check (+ rallies/serves again)")
    a = ap.parse_args()
    TAG = a.tag
    global CLASSIFY_ONLY
    CLASSIFY_ONLY = a.classify_only
    db.one = _one_copy                      # every module that reads the match row gets the copy's folder
    analyze.db.one = _one_copy
    report.db.one = _one_copy
    progress.snapshot = lambda m: None      # no history entries for copies
    with ThreadPoolExecutor(a.lanes) as ex:
        list(ex.map(lambda mid: one(mid, a.report_only), matches(a.matches)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
