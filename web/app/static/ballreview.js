/* Checking auto-found ball positions (/admin/ballmodel/review): one frame at a time with rings over the balls and
   close-ups beside it. Tap a ring to remove it, tap elsewhere to add a ball, tap inside a close-up to move that ball.
   Saves are same-origin JSON fetches; the next frame (already preloaded) shows at once while the save runs.
   Without this script the page still works as plain forms (Looks right / No ball / Skip). */
(function () {
  'use strict';
  const root = document.getElementById('bmr');
  const form = document.getElementById('bmr-form');
  if (!root || !form) return;
  const $ = id => document.getElementById(id);
  const img = $('bmr-img'), ov = $('bmr-ov'), zooms = $('bmr-zooms'), cap = $('bmr-cap'), msg = $('bmr-msg');
  const evalBox = $('bmr-evalbox'), undoBtn = $('bmr-undo'), count = $('bmr-count'), bar = $('bmr-bar');
  const NS = 'http://www.w3.org/2000/svg', EVAL_MODE = root.dataset.mode === 'eval';
  const filt = {src: root.dataset.src, how: root.dataset.how, mode: root.dataset.mode};
  let queue = [], cur = null, balls = [], maybe = [], history = [];
  let checked = +root.dataset.checked || 0, total = +root.dataset.total || 0, nEval = +(($('bmr-neval') || {}).textContent || 0);
  let chain = Promise.resolve(), refills = 0;
  try { queue = JSON.parse($('bmr-items').textContent) || []; } catch (e) { queue = []; }
  undoBtn.hidden = false;

  const fmtT = t => Math.floor(t / 60) + ':' + (t % 60).toFixed(1).padStart(4, '0');
  const size = b => Math.max(b[2], b[3]);
  const say = t => { msg.textContent = t || ''; };
  function median(a) { if (!a.length) return 0; const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; }

  function progress() {
    count.textContent = checked.toLocaleString() + ' of ' + total.toLocaleString() + ' checked';
    bar.style.width = (total ? Math.min(100, 100 * checked / total) : 0).toFixed(1) + '%';
    if ($('bmr-neval')) $('bmr-neval').textContent = nEval;
  }
  function preload() { queue.slice(0, 3).forEach(it => { const i = new Image(); i.src = it.src; }); }

  function show(it, savedBalls, savedEval) {
    cur = it;
    if (!it) {
      document.querySelector('.bmr-grid').hidden = true; form.hidden = true; $('bmr-empty').hidden = false;
      return;
    }
    document.querySelector('.bmr-grid').hidden = false; form.hidden = false; $('bmr-empty').hidden = true;
    balls = (savedBalls || it.balls).map(b => b.slice(0, 4));
    maybe = it.maybe.map(b => b.slice(0, 4));
    evalBox.checked = savedEval !== undefined ? !!savedEval : EVAL_MODE;
    img.width = it.W; img.height = it.H;
    ov.setAttribute('viewBox', `0 0 ${it.W} ${it.H}`);
    if (img.getAttribute('src') !== it.src) { img.src = it.src; }
    cap.textContent = (it.source === 'club' ? 'Club' : 'Tutorial') + ' · ' + it.video + ' · ' + fmtT(it.t);
    form.elements.img.value = it.img;
    say('');
    if (img.complete && img.naturalWidth) render(); else img.onload = render;
    preload();
  }

  // scale: frame pixels per screen pixel (the frame is shown smaller than its size, on a phone ~3x)
  const scale = () => cur.W / Math.max(1, img.getBoundingClientRect().width);
  const ringR = b => Math.max(size(b) * 0.75, 10 * scale());

  function render() {
    if (!cur) return;
    form.elements.balls.value = JSON.stringify(balls);
    while (ov.firstChild) ov.removeChild(ov.firstChild);
    const draw = (b, i, cls) => {
      const c = document.createElementNS(NS, 'circle');
      c.setAttribute('cx', b[0]); c.setAttribute('cy', b[1]); c.setAttribute('r', ringR(b)); c.setAttribute('class', cls);
      ov.appendChild(c);
      const t = document.createElementNS(NS, 'text');
      t.setAttribute('x', b[0] + ringR(b) + 3 * scale()); t.setAttribute('y', b[1] - ringR(b));
      t.setAttribute('font-size', 13 * scale()); t.setAttribute('class', cls.replace('ring', 'lbl'));
      t.textContent = String(i + 1);
      ov.appendChild(t);
    };
    balls.forEach((b, i) => draw(b, i, 'ring'));
    maybe.forEach((b, i) => draw(b, balls.length + i, 'ring maybe'));
    renderZooms();
  }

  function renderZooms() {
    zooms.textContent = '';
    const spots = balls.map((b, i) => ({b, i, kind: 'ball'})).concat(maybe.map((b, i) => ({b, i, kind: 'maybe'})));
    if (!spots.length) {
      const p = document.createElement('p'); p.className = 'muted small';
      p.textContent = 'No ball marked. Tap the ball in the picture if there is one.';
      zooms.appendChild(p); return;
    }
    spots.forEach((s, n) => {
      const side = Math.max(40, 4 * size(s.b));                       // 4x for a ball up to 10 px
      const fig = document.createElement('figure'); fig.className = 'bmr-zoom' + (s.kind === 'maybe' ? ' maybe' : '');
      const cv = document.createElement('canvas'); cv.width = cv.height = 240;
      const x0 = s.b[0] - side / 2, y0 = s.b[1] - side / 2, k = 240 / side;
      const g = cv.getContext('2d');
      g.fillStyle = '#000'; g.fillRect(0, 0, 240, 240);
      try { g.drawImage(img, x0, y0, side, side, 0, 0, 240, 240); } catch (e) { /* not loaded yet */ }
      g.strokeStyle = s.kind === 'maybe' ? '#ffc24a' : '#2fd27a'; g.lineWidth = 2;
      if (s.kind === 'maybe') g.setLineDash([6, 5]);
      g.beginPath(); g.arc(120, 120, size(s.b) / 2 * k + 7, 0, 2 * Math.PI); g.stroke();
      cv.setAttribute('role', 'img');
      cv.setAttribute('aria-label', `Close-up ${n + 1}`);
      cv.title = s.kind === 'maybe' ? 'Tap the ball here to mark it' : 'Tap to move this mark onto the ball';
      cv.addEventListener('click', e => {                               // re-centre the mark where the ball really is
        const r = cv.getBoundingClientRect();
        const fx = x0 + (e.clientX - r.left) / r.width * side, fy = y0 + (e.clientY - r.top) / r.height * side;
        if (s.kind === 'ball') balls[s.i] = [fx, fy, s.b[2], s.b[3]];
        else { maybe.splice(s.i, 1); balls.push([fx, fy, s.b[2], s.b[3]]); }
        render();
      });
      const cap2 = document.createElement('figcaption');
      const lab = document.createElement('b'); lab.textContent = String(n + 1);      // the number beside its ring
      const btn = document.createElement('button'); btn.type = 'button';
      btn.textContent = s.kind === 'maybe' ? 'It’s the ball' : 'Not a ball';
      btn.addEventListener('click', () => {
        if (s.kind === 'ball') balls.splice(s.i, 1); else { maybe.splice(s.i, 1); balls.push(s.b); }
        render();
      });
      cap2.append(lab, btn); fig.append(cv, cap2); zooms.appendChild(fig);
    });
  }

  ov.addEventListener('click', e => {
    if (!cur) return;
    const r = img.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width * cur.W, y = (e.clientY - r.top) / r.height * cur.H;
    const near = list => {
      let best = -1, bd = Infinity;
      list.forEach((b, i) => { const d = Math.hypot(b[0] - x, b[1] - y); if (d <= ringR(b) + 6 * scale() && d < bd) { bd = d; best = i; } });
      return best;
    };
    let i = near(balls);
    if (i >= 0) { balls.splice(i, 1); render(); return; }
    i = near(maybe);
    if (i >= 0) { balls.push(maybe[i]); maybe.splice(i, 1); render(); return; }
    const s = median(balls.concat(cur.balls).map(size)) || 0.015 * cur.H;
    balls.push([x, y, s, s]);
    render();
  });

  async function post(url, body) {
    const r = await fetch(url, {method: 'POST', credentials: 'same-origin', cache: 'no-store',
                                headers: {'Content-Type': 'application/json', 'Accept': 'application/json'}, body: JSON.stringify(body)});
    let d = null; try { d = await r.json(); } catch (e) { /* not JSON */ }
    if (r.status === 401 || r.redirected) throw new Error('you were signed out: reload the page');
    if (!r.ok) throw new Error((d && typeof d.detail === 'string' && d.detail) || ('the server said ' + r.status));
    return d;
  }

  function act(kind) {
    if (!cur) return;
    const it = cur, status = kind === 'skip' ? 'skip' : 'confirmed';
    const saved = kind === 'none' ? [] : balls.map(b => b.map(v => Math.round(v * 10) / 10));
    const ev = status === 'confirmed' && evalBox.checked;
    history.push({it, balls: saved, eval: ev, status});
    checked++; if (ev) nEval++;
    progress();
    undoBtn.disabled = false;
    show(queue.shift() || null);
    const req = ++refills;
    // earlier saves are done by the time this one is sent (one at a time): only the frame on screen is unsaved
    chain = chain.then(() => post('/admin/ballmodel/review', Object.assign({img: it.img, status, balls: saved, eval: ev ? 1 : 0,
                                                                           exclude: cur ? [cur.img] : []}, filt)))
      .then(d => {
        if (req !== refills) return;            // a later save brings a fresher list
        checked = d.checked; total = d.total; progress();
        const shown = new Set(history.map(h => h.it.img)); if (cur) shown.add(cur.img);
        queue = d.items.filter(x => !shown.has(x.img));
        if (!cur) show(queue.shift() || null);
        preload();
      })
      .catch(err => {                           // not saved: go back to that frame so nothing is lost
        say('Not saved (' + err.message + '). Try again.');
        const h = history.pop(); if (!h) return;
        if (cur) queue.unshift(cur);
        checked--; if (h.eval) nEval--; progress();
        show(h.it, h.balls, h.eval);
      });
  }

  function undo() {
    const h = history.pop();
    if (!h) return;
    undoBtn.disabled = !history.length;
    if (cur) queue.unshift(cur);
    checked--; if (h.eval) nEval--; progress();
    show(h.it, h.status === 'skip' ? undefined : h.balls, h.eval);
    chain = chain.then(() => post('/admin/ballmodel/review/undo', {img: h.it.img})).catch(err => say('Undo failed (' + err.message + ').'));
  }

  form.addEventListener('submit', e => {
    e.preventDefault();
    const b = e.submitter; act(b && b.value || 'ok');
  });
  undoBtn.addEventListener('click', undo);
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target, tag = t && t.tagName;
    if (tag === 'SELECT' || tag === 'TEXTAREA' || (tag === 'INPUT' && t.type !== 'checkbox')) return;
    const k = e.key.toLowerCase();
    if (k === 'enter' && tag === 'BUTTON') return;      // the focused button handles its own Enter
    const map = {enter: () => act('ok'), y: () => act('ok'), n: () => act('none'), s: () => act('skip'), u: undo,
                 e: () => { evalBox.checked = !evalBox.checked; }};
    if (map[k]) { e.preventDefault(); map[k](); }
  });
  if (window.ResizeObserver) new ResizeObserver(() => cur && render()).observe(img); else addEventListener('resize', render);

  show(queue.shift() || null);
})();
