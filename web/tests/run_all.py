"""Run every test in order (from web/).

python tests/run_all.py <scratch_dir> [<match_video> <ref_run> <ref_track_ids>]
Without the optional arguments the real-clip flow test is skipped and the later tests reuse the existing
<scratch_dir>/m2test data (if present). Test data never goes into web/data.
"""
import os, shutil, stat, subprocess, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # test output may hold any character


def _force(func, path, *exc):
    os.chmod(path, stat.S_IWRITE)   # uploaded videos are stored read-only on purpose; test copies may be removed
    func(path)


def wipe(d):
    if Path(d).exists():
        shutil.rmtree(d, onexc=_force)

S = Path(sys.argv[1])
tests = [("test_m1.py", S / "m1test", True), ("test_ai.py", S / "aitest", True), ("test_reliability.py", S / "reltest", True),
         ("test_security.py", S / "sectest", True),
         ("test_supervisor.py", S / "suptest2", True),
         ("test_budget.py", S / "budtest", True), ("test_notify.py", S / "nottest", True),
         ("test_training.py", S / "trtest", True), ("test_compare.py", S / "cmptest", True),
         ("test_coachplan.py", S / "cptest", True), ("test_ball.py", S / "balltest", True),
         ("test_vision_app.py", S / "vistest", True), ("test_ballmodel_ui.py", S / "bmuitest", True),
         ("test_ballmodel.py", S / "bmtest", True), ("test_ends.py", S / "endstest", True),
         ("test_people.py", S / "peopletest", True), ("test_report_rules.py", S / "reportrules", True),
         ("test_contact.py", S / "contacttest", True), ("test_tosses.py", S / "tossestest", True),
         ("test_opp_check.py", S / "oppchecktest", True),
         ("test_review_fixes.py", S / "reviewfixtest", True),
         ("test_technique_checks.py", S / "techchecktest", True), ("test_review.py", S / "reviewtest", True)]
if len(sys.argv) >= 5:
    tests.append(("test_m2_flow.py", S / "m2test", True))
tests += [(t, S / "m2test", False) for t in ("test_analyze.py", "test_report.py", "test_coach.py", "test_viewer.py", "test_progress.py", "test_corrections.py", "test_lifecycle.py", "test_players.py")]
ok = True
for name, d, fresh in tests:
    if fresh and name != "test_m2_flow.py":
        wipe(d)
    if fresh and name == "test_m2_flow.py":
        wipe(d / "data")
    args = [sys.executable, str(Path(__file__).parent / name), str(d)]
    if name == "test_m2_flow.py":
        args += [sys.argv[2], "45", "20", sys.argv[3], sys.argv[4]]
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
    print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {name}: {last}")
    if r.returncode:
        ok = False
        print(r.stderr[-1500:])
sys.exit(0 if ok else 1)
