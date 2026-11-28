"""Auto-label every video listed in a text file (one path per line) into one set, one after another.

python ballmodel/label_list.py <list.txt> <data/ballmodel/club> [--windows 40] [--candidates 100]

Runs autolabel.py per video (it skips videos already done and the whole test videos), so it can be re-run safely.
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list"); ap.add_argument("out")
    ap.add_argument("--windows", type=int, default=40); ap.add_argument("--candidates", type=int, default=100)
    a = ap.parse_args()
    vids = [l.strip() for l in Path(a.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, v in enumerate(vids, 1):
        print(f"== {i}/{len(vids)} {Path(v).name}", flush=True)
        subprocess.run([sys.executable, "-u", str(HERE / "autolabel.py"), a.out, "--videos-from", v,
                        "--windows", str(a.windows), "--candidates", str(a.candidates)], stdin=subprocess.DEVNULL)
    print("all listed videos labelled", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
