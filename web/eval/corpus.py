"""Training videos (the corpus): run the analysis on videos that are NOT matches in the app (no match row, no history,
no notifications), so their strokes, serves and tosses can be checked on the review page (/admin/review) and used to
train and test the models. Videos are only read, never moved or changed.

python eval/corpus.py add <folder|video>     register every video in the folder (data/corpus/index.json)
python eval/corpus.py prep [--limit N] [--lanes K]   people + table + first guess at the two players (then: pick screen)
python eval/corpus.py run [--limit N] [--lanes K]    the analysis for videos whose players were confirmed on the pick screen
python eval/corpus.py ai [--limit N]         the AI stroke check (real AI calls on the owner's ChatGPT connection)
python eval/corpus.py items                  (re)build the review queue from every finished video
python eval/corpus.py pictures               cut the pick screen's pictures for prepped videos that lack them
python eval/corpus.py status                 one line per video
python eval/corpus.py remove <cid>           take a video out (not a usable singles match); the file is not touched

Per video: data/corpus/<cid>/info.json {cid, n, video, state, picks...} and data/corpus/<cid>/run/ (the same files
as a match's run folder). States: new -> prepped (needs the players confirmed) -> picked -> analysed -> checked (AI).
A failed step is recorded in info.json ("error") and the video is skipped until the next run of the command.

The steps are the app's own commands (app/worker.cmd_for), with a stand-in match row; the AI check is app/analyze.run
with the database lookups pointed at that stand-in (as eval/ai_replay.py does for copies).
"""
import argparse, hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB)); sys.path.insert(0, str(WEB / "pipeline"))
CORPUS = Path(os.environ.get("TT_CORPUS") or WEB / "data" / "corpus")    # tests use a scratch folder
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
ID_BASE = 900000                       # stand-in match ids: far above real ones, so no correction or note ever matches

PREP = ["detect", "purity", "table", "gallery"]
MAIN = ["table", "follow", "quality", "dense", "strokes", "table", "ball", "strokes_ball", "ball_features", "racket",
        "classify", "contact", "tosses", "frames", "rallies_auto", "serves", "summary",
        "opp_follow", "opp_dense", "opp_strokes", "opp_classify", "opp_tosses", "opp_check", "rallies_auto", "serves"]
OPTIONAL = {"purity", "ball", "strokes_ball", "ball_features", "racket", "contact", "tosses", "rallies_auto", "serves",
            "opp_tosses", "opp_check", "quality"}


def label(i):
    return f"training video #{i['n']}"


def cid_for(video):
    p = Path(video)
    return hashlib.sha1(f"{p.name}|{p.stat().st_size}".encode("utf-8")).hexdigest()[:10]


def index():
    f = CORPUS / "index.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def save_index(ix):
    CORPUS.mkdir(parents=True, exist_ok=True)
    tmp = CORPUS / "index.json.tmp"
    tmp.write_text(json.dumps(ix, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(CORPUS / "index.json")


def info(cid):
    f = CORPUS / cid / "info.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def save_info(i):
    d = CORPUS / i["cid"]
    d.mkdir(parents=True, exist_ok=True)
    cur = info(i["cid"])
    if cur and cur.get("state") == "removed" and i.get("state") != "removed":
        return                               # taken out while a step was running: it stays out
    tmp = d / "info.json.tmp"
    tmp.write_text(json.dumps(i, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "info.json")


def stand_in(i):
    """The match row the pipeline commands and the AI step read."""
    p = i.get("picks") or {}
    return {"id": ID_BASE + i["n"], "user_id": i.get("user_id") or 1, "player_id": None, "run_dir": str(CORPUS / i["cid"] / "run"),
            "video_path": i["video"], "player_tracks": json.dumps(p.get("me") or []), "opp_tracks": json.dumps(p.get("opp") or []),
            "excluded_tracks": json.dumps(p.get("exclude") or []), "ball_colour": "auto", "dry_run": 0, "kind": "match",
            "title": label(i), "status": "measured"}


def prof_for(i):
    return {"handedness": (i.get("picks") or {}).get("me_hand") or "right", "name": "Player A", "level": None,
            "height_cm": None, "is_self": 0, "id": None}


def _patch_opp_hand(i):
    from app import vision
    vision.opp_hand = lambda m: (i.get("picks") or {}).get("opp_hand") or "right"


_CMD_LOCK = __import__("threading").Lock()


def step(i, name):
    from app import worker
    with _CMD_LOCK:                          # the opponent's hand is patched in globally: one command at a time (lanes)
        _patch_opp_hand(i)
        cmd = worker.cmd_for(name, stand_in(i), prof_for(i))
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(WEB / "pipeline"), capture_output=True, text=True, encoding="utf-8", errors="replace")
    last = ((p.stdout or p.stderr or "").strip().splitlines() or [""])[-1]
    log = CORPUS / i["cid"] / "steps.log"
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name} exit {p.returncode} {time.time() - t0:.0f}s\n"
                f"{(p.stdout or '')[-3000:]}\n{(p.stderr or '')[-3000:]}\n")
    print(f"  {i['cid']} {name}: exit {p.returncode} in {time.time() - t0:.0f}s  {last[:120]}", flush=True)
    if p.returncode != 0 and name not in OPTIONAL:
        raise RuntimeError(f"{name} failed (exit {p.returncode}): {last[:200]}")


def cmd_add(folder):
    ix = index()
    have = {x["cid"] for x in ix}
    n = max([x["n"] for x in ix], default=0)
    added = 0
    src = Path(folder)
    for v in ([src] if src.is_file() else sorted(src.iterdir())):
        if v.suffix.lower() not in VIDEO_EXT or not v.is_file():
            continue
        cid = cid_for(v)
        if cid in have:
            continue
        n += 1
        # no title: a video's name holds the players' names, and training data is never tied to a person; the file path
        # stays only as the pointer to the file (local, never exported)
        i = {"cid": cid, "n": n, "video": str(v.resolve()), "state": "new", "added": time.strftime("%Y-%m-%d %H:%M")}
        save_info(i)
        ix.append({"cid": cid, "n": n})
        have.add(cid); added += 1
    save_index(ix)
    print(f"{added} videos added ({len(ix)} in the corpus)")


def todo(state, limit):
    out = []
    for x in index():
        i = info(x["cid"])
        if i and i["state"] == state and not i.get("error"):
            out.append(i)
    return out[:limit] if limit else out


def _lanes(fn, items, lanes):
    """Several videos at once: the ball step keeps about one processor core busy for an hour on an 11-minute video
    (22 Nov 2026), so 3-4 lanes use the 6-core processor; the graphics card is shared."""
    if lanes <= 1:
        for i in items:
            fn(i)
        return
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(lanes) as ex:
        list(ex.map(fn, items))


def _prep_one(i):
    import autopick
    print(f"{i['cid']} {label(i)}", flush=True)
    (CORPUS / i["cid"] / "run").mkdir(parents=True, exist_ok=True)
    try:
        for s in PREP:
            step(i, s)
        guess, _ = autopick.pick(CORPUS / i["cid"] / "run")
        i["guess"] = guess
        i["state"] = "prepped"
        save_info(i)
        try:                                 # the pick screen's pictures, ready before anyone opens it
            from app import main as _app_main, routes_review  # noqa: F401 (routes_review is loaded by app.main)
            routes_review.make_pick_pictures(i["cid"])
        except Exception as e:
            print(f"  {i['cid']} pick pictures: {e}", flush=True)
    except Exception as e:
        i["error"] = str(e)[:300]
    save_info(i)


def _run_one(i):
    print(f"{i['cid']} {label(i)}", flush=True)
    t0 = time.time()
    try:
        for s in MAIN:
            step(i, s)
        i["state"] = "analysed"
        i["run_secs"] = round(time.time() - t0)
        i.pop("error", None)
    except Exception as e:
        i["error"] = str(e)[:300]
    save_info(i)


def cmd_prep(limit, lanes=1):
    _lanes(_prep_one, todo("new", limit), lanes)


def cmd_run(limit, lanes=1):
    _lanes(_run_one, todo("picked", limit), lanes)


def cmd_ai(limit):
    """The AI stroke check (classify only: no judging, no report) with the database lookups pointed at the stand-in.
    Usage is recorded without a match id, so no real match's cost display changes."""
    from app import ai, analyze, db, players, progress
    cur = {}
    real_one = db.one

    def one(sql, *args):
        if "FROM matches" in sql and args and args[0] == cur.get("id"):
            return cur
        return real_one(sql, *args)
    db.one = one
    analyze.db.one = one
    progress.snapshot = lambda m: None
    real_for = players.for_match
    players.for_match = lambda m: cur_prof if m.get("id") == cur.get("id") else real_for(m)

    def complete(uid, step_, instructions, parts, log=None, match_id=None, **kw):
        return ai.complete(uid, step_, instructions, parts, log=log, match_id=None, **kw)
    owner = real_one("SELECT id FROM users WHERE role = 'admin' ORDER BY id LIMIT 1")
    for i in todo("analysed", limit):
        i["user_id"] = owner["id"]
        cur.clear(); cur.update(stand_in(i))
        cur_prof = dict(real_one("SELECT * FROM players WHERE owner_user_id = ? AND is_self = 1", owner["id"]) or {})
        cur_prof.update(prof_for(i))
        _patch_opp_hand(i)
        t0 = time.time()
        print(f"{i['cid']} {label(i)}: AI check", flush=True)
        try:
            tot = analyze.run(cur["id"], complete=complete, classify_only=True)
            i["state"] = "checked"
            i["ai"] = {"calls": tot.get("calls"), "input_tokens": tot.get("input_tokens"), "secs": round(time.time() - t0)}
            i.pop("error", None)
        except Exception as e:
            i["error"] = f"AI check: {e}"[:300]
            traceback.print_exc()
        save_info(i)


def cmd_status():
    for x in index():
        i = info(x["cid"]) or {}
        print(f"{x['cid']}  {i.get('state', '?'):9}  {('ERROR ' + i['error'][:60]) if i.get('error') else '':70}  {label(x)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add", "prep", "run", "ai", "items", "status", "retry", "remove", "pictures"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=1, help="prep / run: this many videos at once")
    a = ap.parse_args()
    if a.cmd == "add":
        cmd_add(a.folder)
    elif a.cmd == "prep":
        cmd_prep(a.limit, a.lanes)
    elif a.cmd == "run":
        cmd_run(a.limit, a.lanes)
    elif a.cmd == "ai":
        cmd_ai(a.limit)
    elif a.cmd == "items":
        from app import review
        print(review.build_items())
    elif a.cmd == "pictures":
        from app import main as _app_main, routes_review  # noqa: F401 (routes_review is loaded by app.main)
        for x in index():
            i = info(x["cid"])
            if i and i["state"] == "prepped":
                print(x["cid"], routes_review.make_pick_pictures(x["cid"]), "pictures", flush=True)
    elif a.cmd == "remove":                    # take a video out of the training set (the file itself is not touched)
        i = info(a.folder)
        if not i:
            sys.exit(f"no video {a.folder}")
        i["state"], i["removed"] = "removed", time.strftime("%Y-%m-%d %H:%M")
        save_info(i)
        print(f"removed {a.folder} {label(i)}")
    elif a.cmd == "retry":                     # clear the errors so the next prep / run / ai tries again
        for x in index():
            i = info(x["cid"])
            if i and i.get("error"):
                i.pop("error"); save_info(i)
    else:
        cmd_status()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
