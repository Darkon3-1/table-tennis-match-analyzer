"""Build a local labelling page (gold standard): the player labels a sample of their own strokes.

python label_page.py <run_dir> [--n 40] [--seed 7]

Writes <run_dir>/label.html (open it in a browser; images are loaded from <run_dir>/frames/). Choices are
kept in the browser while labelling; "Export" downloads labels_gold.json, to be saved into <run_dir>.
The sample is stratified over the code classifier's classes (classes.json) and includes strokes it sent to AI.
No server, no network; the page never uploads anything.
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Stroke labels</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#111;--fg:#eee;--mut:#9aa;--acc:#ffd84d;--card:#1c1c1c;--sel:#2e6bd8}
@media (prefers-color-scheme: light){:root{--bg:#f6f6f4;--fg:#1a1a1a;--mut:#555;--acc:#9a6b00;--card:#fff;--sel:#2e6bd8}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);padding:10px 16px;border-bottom:1px solid #444;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
main{padding:12px 16px;max-width:1200px;margin:auto}
.card{background:var(--card);border-radius:10px;padding:10px;margin:0 0 14px}
.card img{width:100%;height:auto;border-radius:6px}
.row{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;align-items:center}
.row span{color:var(--mut);min-width:64px}
button{background:transparent;color:var(--fg);border:1px solid #666;border-radius:6px;padding:6px 10px;cursor:pointer;font:inherit}
button.on{background:var(--sel);border-color:var(--sel);color:#fff}
.done{outline:2px solid var(--acc)}
#exp{border-color:var(--acc);color:var(--acc)}
h2{font-size:15px;margin:0 0 6px} small{color:var(--mut)}
</style></head><body>
<header><b>Label your strokes</b><span id="cnt"></span>
<small>4 frames per stroke: backswing, just before contact, contact (estimate), finish.</small>
<button id="exp">Export labels</button></header>
<main id="m"></main>
<script>
const S=__DATA__;
const KEY='tt_labels_'+__RUN__;
let L={};try{L=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const opts={mine:['stroke','not a stroke','not me'],side:['FH','BH','unsure'],type:['serve','push','flick','drive','loop','block','counter','smash','other','unsure']};
function save(){try{localStorage.setItem(KEY,JSON.stringify(L))}catch(e){}cnt()}
function cnt(){const n=Object.values(L).filter(v=>v.mine&&(v.mine!=='stroke'||(v.side&&v.type))).length;document.getElementById('cnt').textContent=n+' / '+S.length+' done'}
const m=document.getElementById('m');
S.forEach((s,i)=>{const c=document.createElement('div');c.className='card';c.id='c'+i;
 c.innerHTML='<h2>#'+(i+1)+' &nbsp;'+s.label+'</h2><img loading="lazy" src="'+s.img+'" alt="stroke frames">';
 for(const k of ['mine','side','type']){const r=document.createElement('div');r.className='row';r.innerHTML='<span>'+k+'</span>';
  opts[k].forEach(o=>{const b=document.createElement('button');b.textContent=o;
   if((L[s.t]||{})[k]===o)b.classList.add('on');
   b.onclick=()=>{L[s.t]=L[s.t]||{};L[s.t][k]=o;[...r.querySelectorAll('button')].forEach(x=>x.classList.toggle('on',x===b));mark(i);save()};
   r.appendChild(b)});c.appendChild(r)}
 m.appendChild(c);mark(i)});
function mark(i){const v=L[S[i].t]||{};document.getElementById('c'+i).classList.toggle('done',!!v.mine&&(v.mine!=='stroke'||(v.side&&v.type)))}
document.getElementById('exp').onclick=()=>{const out=S.map(s=>Object.assign({t:s.t},L[s.t]||{}));
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
 a.download='labels_gold.json';a.click()};
cnt();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    run = Path(a.run)
    classes = json.load(open(run / "classes.json"))
    have = {p.name for p in (run / "frames").glob("s_*.jpg")}
    by = defaultdict(list)
    for c in classes:
        if f"s_{c['t']:.2f}.jpg" in have:
            by[(c["side"], c["family"], c["needs_ai"])].append(c)
    rnd = random.Random(a.seed)
    groups = sorted(by)
    pick = []
    while len(pick) < a.n and any(by[g] for g in groups):   # round-robin over classes
        for g in groups:
            if by[g] and len(pick) < a.n:
                pick.append(by[g].pop(rnd.randrange(len(by[g]))))
    pick.sort(key=lambda c: c["t"])
    data = [{"t": c["t"], "img": f"frames/s_{c['t']:.2f}.jpg",
             "label": f"{int(c['t'] // 60)}:{c['t'] % 60:05.2f}"} for c in pick]
    html = HTML.replace("__DATA__", json.dumps(data)).replace("__RUN__", json.dumps(run.name))
    (run / "label.html").write_text(html, encoding="utf-8")
    json.dump(pick, open(run / "label_sample.json", "w"), indent=1)
    print(f"{len(data)} strokes -> {run / 'label.html'}")


if __name__ == "__main__":
    main()
