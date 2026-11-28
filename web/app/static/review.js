// Review page (/admin/review/check): one moment at a time - the clip, what the analysis says, approve or fix.
(() => {
  const $ = id => document.getElementById(id);
  const root = $('rv'); if (!root) return;
  const CFG = JSON.parse($('rv-cfg').textContent);
  const EV_KEYS = CFG.event_order;            // the order of the buttons (key 1 = the first); JSON objects come sorted
  const QS = root.dataset.qs || '';
  const v = $('rv-video'), cv = $('rv-ov'), ctx = cv.getContext('2d');
  const SKEL = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [0, 5], [0, 6]];

  let queue = [], cur = null, track = null, seen = new Set(), loading = false, wide = false;
  let formMode = null;            // null | 'fix' | 'add'
  let form = {}, startedAt = 0, contactT = null, addT = null;
  let speed = 0.5, showSkel = true, showBall = true, zoom = false;
  const history = [];             // {id, verdict, text, item}
  const sess = {n: 0, ok: 0, secs: 0};
  const preloads = [];

  const fmt = x => { const m = Math.floor(x / 60), s = (x - 60 * m).toFixed(2); return m + ':' + (s < 10 ? '0' : '') + s; };
  const evName = k => (CFG.events[k] || [k])[0];
  const sideName = k => CFG.sides[k] || '';
  const err = msg => { const e = $('rv-err'); e.textContent = msg || ''; e.hidden = !msg; };

  async function api(path, body) {
    const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {});
    if (!r.ok) { let t = ''; try { t = (await r.json()).detail || ''; } catch (e) {} throw new Error(t || ('error ' + r.status)); }
    return r.json();
  }

  // ------------------------------------------------------------------ queue
  async function fill() {
    if (loading) return; loading = true;
    try {
      const ex = [...seen].slice(-200).join(',');
      const d = await api('/admin/review/api/queue?' + QS + '&n=8&exclude=' + ex);
      for (const it of d.items) if (!seen.has(it.id) && !queue.some(q => q.id === it.id)) queue.push(it);
      $('rv-left').textContent = d.left + ' to go with these filters';
    } catch (e) { err('Could not load the next moments: ' + e.message); }
    loading = false;
    preload();
  }
  function preload() {                 // the next two clips start cutting / downloading now
    queue.slice(0, 2).forEach((it, i) => {
      if (!preloads[i]) { preloads[i] = document.createElement('video'); preloads[i].muted = true; preloads[i].preload = 'auto'; }
      if (preloads[i].dataset.id !== String(it.id)) { preloads[i].dataset.id = it.id; preloads[i].src = it.clip; }
    });
  }
  async function next() {
    closeForm();
    if (!queue.length) await fill();
    if (!queue.length) { $('rv-main').hidden = true; $('rv-empty').hidden = false; return; }
    show(queue.shift());
    if (queue.length < 4) fill();
  }

  // ------------------------------------------------------------------ one item
  function describe(p, who) {
    if (!p || !p.event) return 'Added by you';
    let s = evName(p.event);
    if (p.event === 'stroke' || p.event === 'serve') {
      const parts = [p.side && p.side !== '?' ? sideName(p.side) : 'side unknown'];
      if (p.event === 'stroke' && p.type) parts.push(p.type);
      s = parts.join(' ') + (p.event === 'serve' ? ' serve' : '');
      s = s.charAt(0).toUpperCase() + s.slice(1);
    }
    return s;
  }
  function labelText(l) {
    if (!l || !l.event) return '';
    let s = evName(l.event);
    if (l.event === 'stroke' || l.event === 'serve') s = (l.side && l.side !== '?' ? sideName(l.side) + ' ' : '') + (l.type || '') + (l.event === 'serve' ? ' serve' : (l.type ? '' : 'stroke'));
    return s.trim() + ' · player ' + (l.who || '?') + (l.contact_t != null ? ' · contact ' + fmt(l.contact_t) : '');
  }
  function show(it) {
    cur = it; seen.add(it.id); track = null; contactT = null; wide = false;
    $('rv-wide').setAttribute('aria-pressed', 'false');
    $('rv-main').hidden = false; $('rv-empty').hidden = true; err('');
    const p = it.prop || {};
    $('rv-src').textContent = (it.title.length > 48 ? it.title.slice(0, 46) + '…' : it.title) + ' · ' + fmt(it.t) + (it.split === 'test' ? ' · TEST SET' : '') + (it.bucket === 'random' ? ' · random sample' : '');
    $('rv-what').textContent = describe(p, it.who);
    $('rv-sub').textContent = 'Player ' + it.who + (it.who === 'A' ? ' (orange box)' : ' (orange box; the other player is blue)') +
      (p.opp_next_s != null && p.opp_next_s <= 5 ? ' · the other player hits ' + p.opp_next_s.toFixed(1) + ' s later' : '');
    const fl = $('rv-flags'); fl.innerHTML = '';
    (p.flags || []).forEach(f => { const li = document.createElement('li'); li.textContent = f; fl.appendChild(li); });
    const why = $('rv-why'); why.innerHTML = '';
    const dl = document.createElement('dl');
    const add = (k, val) => { if (val == null || val === '') return; const dt = document.createElement('dt'); dt.textContent = k; const dd = document.createElement('dd'); dd.textContent = val; dl.append(dt, dd); };
    if (p.ai) add('AI checker', [p.ai.what, p.ai.side, p.ai.family, p.ai.class_conf && ('(' + p.ai.class_conf + ')')].filter(Boolean).join(' ') + (p.ai.note ? ' — “' + p.ai.note + '”' : ''));
    else add('AI checker', 'not asked');
    add('Code', p.code); add('Toss seen in the video', p.toss_seen);
    if (p.serve_row) add('Serve table', 'server: ' + p.serve_row.server + (p.serve_row.likely === false ? ' (set apart)' : '') + (p.serve_row.toss_cm ? ' · toss ' + p.serve_row.toss_cm + ' cm' : ''));
    why.appendChild(dl);
    const done = $('rv-done');
    if (it.verdict) { done.hidden = false; done.textContent = 'Already checked: ' + (it.verdict === 'approved' ? 'right' : it.verdict) + (it.label && it.label.event ? ' — ' + labelText(it.label) : ''); }
    else done.hidden = true;
    loadClip();
    startedAt = performance.now();
    api('/admin/review/api/track/' + it.id).then(t => { if (cur && cur.id === it.id && !wide) { track = t; ticks(); setZoom(zoom); } }).catch(() => {});
  }
  function loadClip() {
    $('rv-load').hidden = false; $('rv-load').textContent = 'Cutting the clip…';
    v.src = cur.clip + (wide ? '?span=wide' : '');
    v.playbackRate = speed; v.loop = $('rv-loop').getAttribute('aria-pressed') === 'true';
    v.play().catch(() => {});
  }
  const clipT0 = () => track ? track.t0 : (wide ? Math.max(0, cur.t - CFG.wide) : cur.clip_t0);
  const clipT1 = () => track ? track.t1 : cur.t + (wide ? CFG.wide : CFG.after);
  const absT = () => clipT0() + v.currentTime;

  v.addEventListener('loadeddata', () => { $('rv-load').hidden = true; v.playbackRate = speed; });
  v.addEventListener('error', () => { $('rv-load').textContent = "The clip couldn't be made (the video may be gone)."; });
  v.addEventListener('play', () => $('rv-play').textContent = '❚❚');
  v.addEventListener('pause', () => $('rv-play').textContent = '▶');

  // ------------------------------------------------------------------ overlay + timeline
  function nearest(arr, t, tol) {
    if (!arr || !arr.length) return null;
    let lo = 0, hi = arr.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid].t < t) lo = mid + 1; else hi = mid; }
    let best = arr[lo]; if (lo > 0 && Math.abs(arr[lo - 1].t - t) < Math.abs(best.t - t)) best = arr[lo - 1];
    return Math.abs(best.t - t) <= tol ? best : null;
  }
  function geom() {                       // source pixels -> canvas pixels (object-fit: contain)
    const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const W = cur.W || v.videoWidth || 1920, H = cur.H || v.videoHeight || 1080;
    if (cv.width !== Math.round(r.width * dpr)) { cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr); }
    const s = Math.min(r.width / W, r.height / H);
    return {s: s * dpr, ox: (r.width - W * s) / 2 * dpr, oy: (r.height - H * s) / 2 * dpr, dpr};
  }
  function draw() {
    requestAnimationFrame(draw);
    if (!cur) return;
    const t = absT(), g = geom();
    ctx.clearRect(0, 0, cv.width, cv.height);
    const X = x => g.ox + x * g.s, Y = y => g.oy + y * g.s;
    if (track) {
      const o = nearest(track.other, t, 0.12);
      if (o) { ctx.strokeStyle = 'rgba(106,168,255,.8)'; ctx.lineWidth = 1.5 * g.dpr; ctx.strokeRect(X(o.box[0]), Y(o.box[1]), (o.box[2] - o.box[0]) * g.s, (o.box[3] - o.box[1]) * g.s); }
      const p = nearest(track.person, t, 0.12);
      if (p) {
        ctx.strokeStyle = '#ff9a4d'; ctx.lineWidth = 2.5 * g.dpr;
        ctx.strokeRect(X(p.box[0]), Y(p.box[1]), (p.box[2] - p.box[0]) * g.s, (p.box[3] - p.box[1]) * g.s);
        ctx.fillStyle = '#ff9a4d'; ctx.font = `${13 * g.dpr}px system-ui`; ctx.fillText('Player ' + cur.who, X(p.box[0]), Y(p.box[1]) - 4 * g.dpr);
        if (showSkel && p.kp && p.kp.length >= 17) {
          ctx.strokeStyle = 'rgba(255,230,120,.9)'; ctx.lineWidth = 2 * g.dpr;
          SKEL.forEach(([a, b]) => { const A = p.kp[a], B = p.kp[b]; if (A[2] > 0.3 && B[2] > 0.3) { ctx.beginPath(); ctx.moveTo(X(A[0]), Y(A[1])); ctx.lineTo(X(B[0]), Y(B[1])); ctx.stroke(); } });
          [9, 10].forEach(k => { const W_ = p.kp[k]; if (W_[2] > 0.3) { ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(X(W_[0]), Y(W_[1]), 3.5 * g.dpr, 0, 7); ctx.fill(); } });
        }
      }
      if (showBall && track.ball.length) {
        for (const b of track.ball) {
          const dt = t - b[0]; if (dt < -0.02 || dt > 0.4) continue;
          ctx.fillStyle = `rgba(60,255,122,${dt < 0.04 ? 1 : 0.6 - dt})`;
          ctx.beginPath(); ctx.arc(X(b[1]), Y(b[2]), (dt < 0.04 ? 6 : 3) * g.dpr, 0, 7); ctx.fill();
        }
      }
    }
    const t0 = clipT0(), t1 = clipT1(), span = Math.max(0.1, t1 - t0);
    $('rv-head').style.left = (100 * Math.min(1, Math.max(0, (t - t0) / span))) + '%';
    $('rv-mark').style.left = (100 * (cur.t - t0) / span) + '%';
    $('rv-clock').textContent = fmt(t);
    $('rv-tl').setAttribute('aria-valuenow', Math.round(100 * (t - t0) / span));
    $('rv-badge').hidden = Math.abs(t - (contactT ?? cur.t)) > 0.07;
  }
  requestAnimationFrame(draw);
  function ticks() {
    const box = $('rv-ticks'); box.innerHTML = '';
    if (!track) return;
    const t0 = track.t0, span = Math.max(0.1, track.t1 - t0);
    for (const n of track.near) {
      if (n.id === cur.id) continue;
      const d = document.createElement('div');
      d.className = 'rv-tick ' + n.who + (n.verdict ? ' done' : '');
      d.style.left = (100 * (n.t - t0) / span) + '%';
      d.title = 'Player ' + n.who + ': ' + (n.ev ? evName(n.ev) : 'added') + ' at ' + fmt(n.t);
      box.appendChild(d);
    }
  }
  function seekTo(abs) { v.currentTime = Math.max(0, Math.min((v.duration || 99) - 0.01, abs - clipT0())); }
  const tl = $('rv-tl');
  const tlSeek = e => { const r = tl.getBoundingClientRect(); const f = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); v.pause(); seekTo(clipT0() + f * (clipT1() - clipT0())); };
  tl.addEventListener('pointerdown', e => { tl.setPointerCapture(e.pointerId); tlSeek(e); tl.onpointermove = tlSeek; });
  tl.addEventListener('pointerup', () => { tl.onpointermove = null; });

  // ------------------------------------------------------------------ playback controls
  const fps = () => (cur && cur.fps) || 30;
  const step = n => { v.pause(); v.currentTime = Math.max(0, Math.min((v.duration || 99) - 0.001, v.currentTime + n / fps())); };
  $('rv-play').onclick = () => v.paused ? v.play() : v.pause();
  $('rv-prev').onclick = () => step(-1); $('rv-next').onclick = () => step(1);
  $('rv-restart').onclick = () => { v.currentTime = 0; v.play(); };
  $('rv-jump').onclick = () => { v.pause(); seekTo(contactT ?? cur.t); };
  function setSpeed(s) { speed = s; v.playbackRate = s; document.querySelectorAll('.rv-speed').forEach(b => b.setAttribute('aria-pressed', String(+b.dataset.speed === s))); }
  document.querySelectorAll('.rv-speed').forEach(b => b.onclick = () => setSpeed(+b.dataset.speed));
  const toggle = (id, fn) => { const b = $(id); b.onclick = () => { const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); fn(on); }; };
  toggle('rv-skel', on => showSkel = on);
  toggle('rv-ballb', on => showBall = on);
  toggle('rv-loop', on => v.loop = on);
  toggle('rv-zoom', on => setZoom(on));
  toggle('rv-wide', on => { wide = on; const t = absT(); track = null; loadClip();
    api('/admin/review/api/track/' + cur.id + (on ? '?span=wide' : '')).then(d => { track = d; ticks(); setZoom(zoom); });
    v.addEventListener('loadeddata', () => seekTo(t), {once: true}); });
  function setZoom(on) {
    zoom = on;
    const wrap = $('rv-zoomwrap');
    if (!on || !track || !track.person.length) { wrap.style.transform = ''; return; }
    const p = nearest(track.person, cur.t, 0.6) || track.person[Math.floor(track.person.length / 2)];
    const W = cur.W || 1920, H = cur.H || 1080;
    const cx = (p.box[0] + p.box[2]) / 2 / W, cy = (p.box[1] + p.box[3]) / 2 / H;
    const bh = (p.box[3] - p.box[1]) / H;
    const k = Math.max(1.4, Math.min(3.5, 0.75 / Math.max(0.05, bh)));
    wrap.style.transformOrigin = `${(cx * 100).toFixed(1)}% ${(cy * 100).toFixed(1)}%`;
    wrap.style.transform = `scale(${k.toFixed(2)})`;
  }

  // ------------------------------------------------------------------ labelling
  const chipSets = ['ev', 'who', 'side', 'type', 'toss', 'spin'];
  function paint() {
    chipSets.forEach(s => $('rv-' + s).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(form[s] === b.dataset.v))));
    const isStroke = CFG.stroke_events.includes(form.ev);
    document.querySelectorAll('.rv-stroke').forEach(e => e.hidden = !isStroke);
    document.querySelectorAll('.rv-only-stroke').forEach(e => e.hidden = form.ev !== 'stroke');
    document.querySelectorAll('.rv-only-serve').forEach(e => e.hidden = form.ev !== 'serve');
    $('rv-ctval').textContent = contactT == null ? 'same as the moment' : 'at ' + fmt(contactT);
    $('rv-ctclear').hidden = contactT == null;
  }
  chipSets.forEach(s => $('rv-' + s).addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    form[s] = (form[s] === b.dataset.v && (s === 'type' || s === 'spin')) ? '' : b.dataset.v;
    if (s === 'ev' && CFG.stroke_events.includes(form.ev) && !form.side) form.side = '?';
    paint();
  }));
  function openForm(mode, ev) {
    formMode = mode;
    const p = (cur && cur.prop) || {};
    const l = cur && cur.label;
    if (mode === 'add') { addT = absT(); v.pause(); form = {ev: ev || 'stroke', who: cur.who, side: '?', type: '', toss: '', spin: ''}; contactT = null;
      $('rv-addnote').hidden = false; $('rv-addnote').textContent = 'A moment the analysis missed, at ' + fmt(addT) + ' (the playhead).';
      $('rv-form-h').textContent = 'Add a missed moment'; }
    else { const base = l && l.event ? l : {event: p.event, who: cur.who, side: p.side, type: p.type, toss: p.toss};
      form = {ev: ev || base.event || '', who: base.who || cur.who, side: base.side || '', type: base.type || '', toss: base.toss || '', spin: base.spin || ''};
      $('rv-addnote').hidden = true; $('rv-form-h').textContent = 'What is it really?'; }
    if (CFG.stroke_events.includes(form.ev) && !form.side) form.side = '?';
    $('rv-notein').value = ''; $('rv-ferr').textContent = '';
    $('rv-form').hidden = false; paint();
  }
  function closeForm() { formMode = null; $('rv-form').hidden = true; }
  $('rv-fix').onclick = () => openForm('fix');
  $('rv-add').onclick = () => openForm('add');
  $('rv-cancel').onclick = closeForm;
  $('rv-ctset').onclick = () => { contactT = Math.round(absT() * 1000) / 1000; paint(); };
  $('rv-ctclear').onclick = () => { contactT = null; paint(); };
  $('rv-form').addEventListener('submit', e => { e.preventDefault(); saveForm(); });

  function labelFromForm() {
    const l = {event: form.ev, who: form.who, side: form.side, type: form.type, toss: form.toss, spin: form.spin};
    if (contactT != null) l.contact_t = contactT;
    const n = $('rv-notein').value.trim(); if (n) l.note = n;
    return l;
  }
  async function saveForm() {
    if (!form.ev) { $('rv-ferr').textContent = 'Choose what it is (keys 1–9).'; return; }
    if (form.ev === 'serve' && !form.toss) form.toss = '?';
    const it = cur;
    try {
      if (formMode === 'add') {
        const d = await api('/admin/review/api/add', {src: it.src, key: it.key, who: form.who, t: contactT ?? addT, label: labelFromForm()});
        remember({id: d.id, verdict: 'added', text: 'Added ' + labelText({...labelFromForm(), who: form.who}) + ' at ' + fmt(contactT ?? addT), item: null});
        closeForm(); contactT = null;
        api('/admin/review/api/track/' + it.id + (wide ? '?span=wide' : '')).then(d2 => { if (cur && cur.id === it.id) { track = d2; ticks(); } });
        return;                          // stay on this clip: there may be more to add or to check
      }
      await saveVerdict('corrected', labelFromForm());
    } catch (e2) { $('rv-ferr').textContent = 'Not saved: ' + e2.message; }
  }
  async function saveVerdict(verdict, label) {
    const it = cur; if (!it) return;
    const secs = (performance.now() - startedAt) / 1000;
    try {
      const d = await api('/admin/review/api/label', {id: it.id, verdict, label: label || null, secs});
      sess.n++; sess.secs += secs; if (verdict === 'approved') sess.ok++;
      const txt = verdict === 'approved' ? '✓ ' + describe(it.prop) : verdict === 'corrected' ? '✗ → ' + labelText(d.label) : (verdict === 'unsure' ? 'Not sure' : 'Skipped');
      remember({id: it.id, verdict, text: fmt(it.t) + ' ' + txt, item: it});
      $('rv-prop').classList.remove('rv-flash'); void $('rv-prop').offsetWidth; $('rv-prop').classList.add('rv-flash');
      next();
    } catch (e) { err('Not saved: ' + e.message); }
  }
  function remember(h) {
    history.unshift(h); if (history.length > 30) history.pop();
    $('rv-undo').disabled = false;
    const ol = $('rv-hist'); ol.innerHTML = '';
    history.slice(0, 8).forEach(x => {
      const li = document.createElement('li');
      li.className = x.verdict === 'approved' ? 'ok' : (x.verdict === 'corrected' || x.verdict === 'added') ? 'fix' : 'meh';
      const a = document.createElement('a'); a.href = '#'; a.textContent = x.text;
      a.onclick = async e => { e.preventDefault(); if (!x.item) return; const it = await api('/admin/review/api/item/' + x.id); queue.unshift(cur); show(it); };
      li.appendChild(a); ol.appendChild(li);
    });
    $('rv-sess').textContent = '· this session: ' + sess.n + ' checked, ' + (sess.n ? Math.round(100 * sess.ok / sess.n) : 0) + '% right as proposed, ' +
      (sess.n ? (sess.secs / sess.n).toFixed(1) : 0) + ' s each';
  }
  async function undo() {
    const h = history.shift(); if (!h) return;
    try {
      await api('/admin/review/api/undo', {id: h.id});
      if (h.item) { if (cur) queue.unshift(cur); seen.delete(h.id); const it = await api('/admin/review/api/item/' + h.id); show(it); }
      else if (cur) api('/admin/review/api/track/' + cur.id).then(d => { track = d; ticks(); });
      if (h.verdict !== 'added') { sess.n = Math.max(0, sess.n - 1); if (h.verdict === 'approved') sess.ok = Math.max(0, sess.ok - 1); }
    } catch (e) { err('Undo failed: ' + e.message); }
    $('rv-undo').disabled = !history.length;
    remember.length; const ol = $('rv-hist'); if (ol.firstChild) ol.removeChild(ol.firstChild);
  }
  $('rv-ok').onclick = () => saveVerdict('approved');
  $('rv-unsure').onclick = () => saveVerdict('unsure');
  $('rv-skip').onclick = () => saveVerdict('skipped');
  $('rv-undo').onclick = undo;

  // ------------------------------------------------------------------ keyboard
  document.addEventListener('keydown', e => {
    if (!cur || e.ctrlKey || e.metaKey || e.altKey) return;
    const tgt = e.target instanceof Element ? e.target : document.body;
    const inText = tgt.matches('input, textarea, select');
    if (inText && e.key !== 'Escape' && e.key !== 'Enter') return;
    const k = e.key;
    if (k === ' ' && !tgt.matches('button')) { e.preventDefault(); v.paused ? v.play() : v.pause(); return; }
    if (k === 'ArrowLeft' || k === 'ArrowRight') { e.preventDefault(); const d = k === 'ArrowLeft' ? -1 : 1; if (e.shiftKey) { v.pause(); v.currentTime = Math.max(0, v.currentTime + d * 0.25); } else step(d); return; }
    if (k === 'Escape') { if (formMode) { e.preventDefault(); closeForm(); } return; }
    if (k === 'Enter') { if (tgt.matches('button') && !formMode) return; e.preventDefault(); formMode ? saveForm() : saveVerdict('approved'); return; }
    if (k === 'Backspace') { e.preventDefault(); undo(); return; }
    const lk = k.toLowerCase();
    if (/^[1-9]$/.test(k)) { const ev = EV_KEYS[+k - 1]; if (!ev) return; e.preventDefault(); if (!formMode) openForm('fix', ev); else { form.ev = ev; if (CFG.stroke_events.includes(ev) && !form.side) form.side = '?'; paint(); } return; }
    const acts = {
      a: () => !formMode && saveVerdict('approved'), x: () => openForm('fix'), u: () => saveVerdict('unsure'), s: () => saveVerdict('skipped'),
      m: () => openForm('add'), j: () => $('rv-jump').click(), r: () => $('rv-restart').click(), g: () => $('rv-zoom').click(),
      k: () => $('rv-skel').click(), o: () => $('rv-ballb').click(), l: () => $('rv-loop').click(), w: () => $('rv-wide').click(),
      c: () => { if (!formMode) openForm('fix'); $('rv-ctset').click(); },
      f: () => { if (!formMode) openForm('fix'); form.side = 'FH'; paint(); }, b: () => { if (!formMode) openForm('fix'); form.side = 'BH'; paint(); },
      '[': () => setSpeed(speed === 1 ? 0.5 : 0.25), ']': () => setSpeed(speed === 0.25 ? 0.5 : 1),
    };
    if (acts[lk]) { e.preventDefault(); acts[lk](); }
  });

  window.addEventListener('resize', () => setZoom(zoom));
  fill().then(next);
})();
