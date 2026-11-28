"""Who-served accuracy for points.py variants, read-only on the eval copies (no files written).

python eval/serve_decode.py --tag p2 [--matches 3-22]

Each variant rebuilds the points (pipeline/points.build) with some module settings changed and scores them like
eval/score.py's lab_server_right: a labelled serve is right when the app's nearest serve within 1 s has the same server.
"""
import argparse, json, sys
from contextlib import contextmanager
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "pipeline"))
import points  # noqa: E402

VARIANTS = {
    "now": {},
    "no_routine": {"PRE_POINT_S": 0},
    "alternation": {"ALTERNATION": True},
    "alt_no_routine": {"ALTERNATION": True, "PRE_POINT_S": 0},
    "same_side_keep": {"PRE_POINT_MERGE": "keep"},
    "same_side_merge": {"PRE_POINT_MERGE": "merge"},
    "alt_merge": {"ALTERNATION": True, "PRE_POINT_MERGE": "merge"},
    "alt_let": {"ALTERNATION": True, "LET_AWARE": True},
}


@contextmanager
def settings(**kw):
    old = {k: getattr(points, k) for k in kw}
    for k, v in kw.items():
        setattr(points, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(points, k, v)


def score(run, labels):
    res = points.build(run)
    serves = [{"t": p["serve_t"], "server": p["server"]} for p in res["points"]]
    ls = labels.get("serves", [])
    right = 0
    for x in ls:
        s = min(serves, key=lambda s: abs(s["t"] - x["t"])) if serves else None
        if s and abs(s["t"] - x["t"]) <= 1.0 and s.get("server") == x["server"]:
            right += 1
    return right, len(ls), len(serves)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="p2"); ap.add_argument("--matches", default="3-22")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args()
    lo, hi = map(int, a.matches.split("-"))
    names = [v for v in a.variants.split(",") if v in VARIANTS]
    tot = {v: [0, 0, 0] for v in names}
    for mid in range(lo, hi + 1):
        run = WEB / "data" / "eval_runs" / a.tag / str(mid) / "run"
        lab = WEB / "eval" / "labels" / f"match_{mid}.json"
        if not run.exists() or not lab.exists():
            continue
        L = json.loads(lab.read_text(encoding="utf-8"))
        row = []
        for v in names:
            if v == "alt_let" and not hasattr(points, "LET_AWARE"):
                continue
            with settings(**VARIANTS[v]):
                try:
                    r, n, k = score(run, L)
                except Exception as e:
                    row.append(f"{v}: error {type(e).__name__}"); continue
            tot[v][0] += r; tot[v][1] += n; tot[v][2] += k
            row.append(f"{v} {r}/{n} ({k} pts)")
        print(mid, " | ".join(row), flush=True)
    print("TOTAL", " | ".join(f"{v} {t[0]}/{t[1]} = {100 * t[0] / max(1, t[1]):.0f}% ({t[2]} points)" for v, t in tot.items() if t[1]))


if __name__ == "__main__":
    main()
