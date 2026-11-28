"""Compile compact "judge sheets" from the rulebook: only what judging needs, filtered by camera view.

python judge_sheets.py build [--rulebook ../../rulebook] [--out ../judge_sheets]
    Parses every fault rule (### ID title) into fields and writes rules.json.
python judge_sheets.py sheet <file_key[,file_key...]> --view S [--out ../judge_sheets]
    Prints a compact sheet: rules whose View field names this view (or names no view), each with
    Evidence, View, Not a fault when, Confidence ceiling, Support; citations stripped. Rules whose View
    excludes the view are listed by ID only, as "not judgeable from this view".

Views: B behind, F front/facing, S side, D diagonal, H high.
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEAD = re.compile(r"^###\s+([A-Z]{2,4}-\d+[a-z]?)\s+(.*)$")
FIELD = re.compile(r"^- \*\*([^*:]+):?\*\*:?\s*(.*)$")
CITE = re.compile(r"\s*\[[^\[\]]*?@[^\[\]]*?\]")
KEEP = ("Evidence", "View", "Not a fault when", "Confidence ceiling", "Support")


def parse(rulebook):
    rules = {}
    for sub in ("strokes", "fundamentals"):
        for f in sorted((rulebook / sub).glob("*.md")):
            cur, field = None, None
            for line in f.read_text(encoding="utf-8").splitlines():
                h = HEAD.match(line)
                if h:
                    cur = {"id": h.group(1), "title": h.group(2).strip(), "file": f.stem, "fields": {}}
                    rules[cur["id"]] = cur; field = None
                    continue
                if cur is None:
                    continue
                if line.startswith("## ") or line.startswith("---") or line.startswith("### "):
                    cur = None; continue
                m = FIELD.match(line)
                if m:
                    field = m.group(1).strip()
                    if field.startswith("Evidence"):
                        field = "Evidence"
                    cur["fields"][field] = m.group(2).strip()
                elif field and line.startswith("  "):
                    cur["fields"][field] += " " + line.strip()
    for sub in ("strokes", "fundamentals"):
        for f in sorted((rulebook / sub).glob("*.md")):
            for line in f.read_text(encoding="utf-8").splitlines():
                m = re.match(r"^\|\s*([A-Z]{2,4}-G\d+)\s*\|\s*([^|]+)\|", line)
                if m:
                    rules[m.group(1)] = {"id": m.group(1), "title": m.group(2).strip(), "file": f.stem,
                                         "kind": "good", "fields": {}}
    for r in rules.values():
        r["raw"] = {k: re.sub(r"\s+", " ", v).strip() for k, v in r["fields"].items()}   # with citations (reports)
        r["cites"] = sorted(set(re.findall(r"([A-Za-z0-9_-]{11}) @ ([0-9:]+(?:-[0-9:]+)?)", " ".join(r["raw"].values()))))
        for k in list(r["fields"]):
            r["fields"][k] = re.sub(r"\s+", " ", CITE.sub("", r["fields"][k])).strip()
    return rules


VIEW_TOKENS = re.compile(r"\b(S|F|B|D|H)\b")


def judgeable(rule, view):
    v = rule["fields"].get("View", "")
    toks = set(VIEW_TOKENS.findall(v))
    if not toks:
        return True                     # no view constraint stated
    if view in toks:
        return True
    if view == "D" and toks & {"S", "F", "B"}:
        return True                     # review_method: D counts as the closer of S or B/F, one step lower
    return False


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--rulebook", default=str(HERE.parent.parent / "rulebook"))
    b.add_argument("--out", default=str(HERE.parent / "judge_sheets"))
    s = sp.add_parser("sheet"); s.add_argument("files"); s.add_argument("--view", required=True)
    s.add_argument("--out", default=str(HERE.parent / "judge_sheets"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "build":
        rules = parse(Path(a.rulebook))
        json.dump(rules, open(out / "rules.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"{sum(1 for r in rules.values() if r.get('kind') != 'good')} fault rules and {sum(1 for r in rules.values() if r.get('kind') == 'good')} good-form markers parsed")
        return
    rules = json.load(open(out / "rules.json", encoding="utf-8"))
    keys = set(a.files.split(","))
    yes, no = [], []
    for r in rules.values():
        if r["file"] not in keys:
            continue
        if r.get("kind") == "good":
            continue
        (yes if judgeable(r, a.view) else no).append(r)
    lines = [f"# Judge sheet: {', '.join(sorted(keys))} · view {a.view}", ""]
    for r in yes:
        lines.append(f"## {r['id']} {r['title']}")
        for k in KEEP:
            if k in r["fields"]:
                lines.append(f"- {k}: {r['fields'][k]}")
        lines.append("")
    if no:
        lines.append("Not judgeable from this view (fault rules): " + ", ".join(r["id"] for r in no))
    good = [r for r in rules.values() if r["file"] in keys and r.get("kind") == "good"]
    if good:
        lines += ["", "## Good-form markers (use these IDs for 'good')"]
        lines += [f"- {r['id']}: {re.sub(CITE, '', r['title'])}" for r in good]
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
