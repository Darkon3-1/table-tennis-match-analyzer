/* Stroke viewer: clip + pose skeleton overlay, frame stepping, drawing tools, notes (text, drawings, voice).
   All text from the server is inserted with textContent (never innerHTML). POSTs are same-origin fetches. */
(function () {
  'use strict';
  const root = document.getElementById('viewer');
  if (!root) return;
  const MID = root.dataset.mid, T = parseFloat(root.dataset.t), OPEN = parseInt(root.dataset.open || '0', 10) || null;
  const $ = id => document.getElementById(id);
  const v = $('vv'), cv = $('vc'), ctx = cv.getContext('2d'), stage = $('stage'), msg = $('vmsg');
  const scrub = $('scrub'), clock = $('clock'), cmark = $('cmark'), bplay = $('bplay'), bsave = $('bsave');
  const list = $('notes'), status = $('nstatus');
  const BONES = [[5, 6, 'c'], [5, 11, 'c'], [6, 12, 'c'], [11, 12, 'c'], [5, 7, 'l'], [7, 9, 'l'], [11, 13, 'l'], [13, 15, 'l'],
                 [6, 8, 'r'], [8, 10, 'r'], [12, 14, 'r'], [14, 16, 'r'], [0, 1, 'c'], [0, 2, 'c'], [1, 3, 'c'], [2, 4, 'c']];
  const BONE_COL = {c: 'rgba(238,242,249,.9)', l: '#5aa2ff', r: '#ff9a4d'};
  let start = Math.max(0, T - 1.2), contact = T - start, dur = 2.0, fps = 60, fw = 0, fh = 0;
  let pose = null, notes = [], shapes = [], current = null, anglePts = null, hover = null;
  let tool = 'none', color = '#ff7a1a', skelOn = true, pinned = null, started = false;
  let ball = null, ballOn = true;               // ball positions + table outline (app/vision.py viewer_overlay)

  const fmt = s => { s = Math.max(0, s); const m = Math.floor(s / 60); return m + ':' + (s - m * 60).toFixed(2).padStart(5, '0'); };
  const say = (text, bad) => { status.textContent = text; status.classList.toggle('warn', !!bad); };
  const at = () => Math.round((start + v.currentTime) * 1000) / 1000;

  async function call(url, body, type) {
    const opt = {method: body === undefined ? 'GET' : 'POST', credentials: 'same-origin', headers: {}};
    if (body !== undefined) { opt.body = body; if (type) opt.headers['Content-Type'] = type; }
    const r = await fetch(url, opt);
    let d = null; try { d = await r.json(); } catch (_) {}
    if (!r.ok) throw new Error((d && typeof d.detail === 'string' && d.detail) || ('the server said ' + r.status));
    return d;
  }

  /* ---------- sizes ---------- */
  function setAspect(w, h) {
    if (!(w > 0 && h > 0)) return;
    if (!fw) { fw = w; fh = h; }
    stage.style.setProperty('--ar', (w / h).toFixed(4));
    resize();
  }
  function resize() {
    const r = stage.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr));
    render();
  }
  if (window.ResizeObserver) new ResizeObserver(resize).observe(stage); else addEventListener('resize', resize);

  /* ---------- skeleton ---------- */
  function kpAt(c) {
    const F = pose && pose.frames; if (!F || !F.length) return null;
    let lo = 0, hi = F.length;                       // first frame with F[i].c >= c
    while (lo < hi) { const mid = (lo + hi) >> 1; if (F[mid].c < c) lo = mid + 1; else hi = mid; }
    const a = F[lo - 1] || F[lo], b = F[lo] || F[lo - 1];
    if (Math.min(Math.abs(c - a.c), Math.abs(b.c - c)) > 0.07) return null;   // the player wasn't tracked here
    if (a === b || b.c - a.c > 0.1) return (Math.abs(c - a.c) <= Math.abs(b.c - c) ? a : b).k;
    const f = (c - a.c) / (b.c - a.c);
    return a.k.map((p, j) => { const q = b.k[j]; return [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, Math.min(p[2], q[2])]; });
  }
  function drawSkeleton(c) {
    const k = kpAt(c); if (!k) return;
    const sx = cv.width / pose.w, sy = cv.height / pose.h, lw = Math.max(2, cv.height / 200);
    ctx.save(); ctx.lineCap = 'round'; ctx.shadowColor = 'rgba(0,0,0,.7)'; ctx.shadowBlur = 3;
    for (const [i, j, side] of BONES) {
      if (k[i][2] < 0.3 || k[j][2] < 0.3) continue;
      ctx.strokeStyle = BONE_COL[side]; ctx.lineWidth = side === 'c' && i < 5 ? lw * 0.6 : lw;
      ctx.beginPath(); ctx.moveTo(k[i][0] * sx, k[i][1] * sy); ctx.lineTo(k[j][0] * sx, k[j][1] * sy); ctx.stroke();
    }
    for (let i = 5; i < 17; i++) {
      if (k[i][2] < 0.3) continue;
      ctx.fillStyle = i % 2 ? BONE_COL.l : BONE_COL.r;
      ctx.beginPath(); ctx.arc(k[i][0] * sx, k[i][1] * sy, lw * 1.1, 0, 7); ctx.fill();
    }
    ctx.restore();
  }

  /* ---------- auto angles: joints tapped on the skeleton (Angle tool + "Auto angle"), measured on every frame ---- */
  // joint -> [end, corner, end] keypoints and the limb colour of the corner
  const JOINTS = {7: [5, 7, 9, 'l'], 8: [6, 8, 10, 'r'], 13: [11, 13, 15, 'l'], 14: [12, 14, 16, 'r'],
                  5: [7, 5, 11, 'l'], 6: [8, 6, 12, 'r'], 11: [5, 11, 13, 'l'], 12: [6, 12, 14, 'r']};
  const JOINT_NAME = {7: 'L elbow', 8: 'R elbow', 13: 'L knee', 14: 'R knee', 5: 'L shoulder', 6: 'R shoulder', 11: 'L hip', 12: 'R hip'};
  let autoOn = false, tracked = [];
  function nearestJoint(p, c) {
    const k = kpAt(c); if (!k) return null;
    let best = null;
    for (const j of Object.keys(JOINTS).map(Number)) {
      if (k[j][2] < 0.3) continue;
      const d = Math.hypot(k[j][0] / pose.w - p[0], (k[j][1] / pose.h - p[1]) * cv.height / cv.width);
      if (d < 0.06 && (!best || d < best[1])) best = [j, d];
    }
    return best && best[0];
  }
  function drawAutoAngles(c) {
    const k = kpAt(c); if (!k || !tracked.length) return;
    const sx = cv.width / pose.w, sy = cv.height / pose.h, lw = Math.max(2.5, cv.height / 160);
    ctx.save(); ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.shadowColor = 'rgba(0,0,0,.75)'; ctx.shadowBlur = 4;
    for (const j of tracked) {
      const [ia, ib, ic, side] = JOINTS[j];
      if (k[ia][2] < 0.3 || k[ib][2] < 0.3 || k[ic][2] < 0.3) continue;      // that joint isn't seen in this frame
      const a = [k[ia][0] * sx, k[ia][1] * sy], b = [k[ib][0] * sx, k[ib][1] * sy], d = [k[ic][0] * sx, k[ic][1] * sy];
      const col = BONE_COL[side];
      let a1 = Math.atan2(a[1] - b[1], a[0] - b[0]), a2 = Math.atan2(d[1] - b[1], d[0] - b[0]), dd = a2 - a1;
      while (dd > Math.PI) dd -= 2 * Math.PI; while (dd < -Math.PI) dd += 2 * Math.PI;
      const r = Math.min(Math.hypot(a[0] - b[0], a[1] - b[1]), Math.hypot(d[0] - b[0], d[1] - b[1]), cv.height / 14) * 0.55;
      ctx.strokeStyle = col; ctx.beginPath(); ctx.arc(b[0], b[1], r, a1, a1 + dd, dd < 0); ctx.stroke();
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(b[0], b[1], lw * 1.6, 0, 7); ctx.fill();
      label(`${JOINT_NAME[j]} ${Math.round(Math.abs(dd) * 180 / Math.PI)}°`, b[0] + r + lw * 2, b[1] - cv.height / 30, col);
    }
    ctx.restore();
  }

  /* ---------- ball and table (detected by classical computer vision; same clip mapping as the skeleton) ---------- */
  function drawBall(c) {
    if (!ball) return;
    const sx = cv.width / ball.w, sy = cv.height / ball.h, lw = Math.max(1.5, cv.height / 300);
    ctx.save(); ctx.lineJoin = 'round'; ctx.shadowColor = 'rgba(0,0,0,.7)'; ctx.shadowBlur = 3;
    const tb = ball.table;
    if (tb && tb.polygon && tb.polygon.length > 2) {
      ctx.strokeStyle = 'rgba(90,162,255,.9)'; ctx.lineWidth = lw; ctx.setLineDash([lw * 4, lw * 3]);
      ctx.beginPath(); tb.polygon.forEach((p, i) => i ? ctx.lineTo(p[0] * sx, p[1] * sy) : ctx.moveTo(p[0] * sx, p[1] * sy));
      ctx.closePath(); ctx.stroke();
      if (tb.net) { ctx.setLineDash([]); ctx.strokeStyle = 'rgba(238,242,249,.85)'; ctx.lineWidth = lw * 1.4;
        ctx.beginPath(); ctx.moveTo(tb.net[0][0] * sx, tb.net[0][1] * sy); ctx.lineTo(tb.net[1][0] * sx, tb.net[1][1] * sy); ctx.stroke(); }
      ctx.setLineDash([]);
    }
    const P = ball.points || [], tol = 0.6 / fps, trail = 0.3;
    // the recent path (fading), then the ball at this frame (a ring where it was detected)
    for (const p of P) {
      if (p.c > c + tol || p.c < c - trail) continue;
      const a = 1 - (c - p.c) / trail;
      ctx.fillStyle = `rgba(255,122,26,${(0.25 + 0.5 * Math.max(0, a)).toFixed(2)})`;
      ctx.beginPath(); ctx.arc(p.x * sx, p.y * sy, Math.max(2, lw * 1.2), 0, 7); ctx.fill();
    }
    const now = P.find(p => Math.abs(p.c - c) <= tol);
    if (now) { ctx.strokeStyle = '#ffc24a'; ctx.lineWidth = lw * 1.5;
      ctx.beginPath(); ctx.arc(now.x * sx, now.y * sy, Math.max(8, now.r * sx * 1.6), 0, 7); ctx.stroke(); }
    ctx.restore();
  }

  /* ---------- drawings (0-1 coordinates of the frame) ---------- */
  const P = p => [p[0] * cv.width, p[1] * cv.height];
  function angleDeg(a, b, c) {
    const ux = (a[0] - b[0]) * cv.width, uy = (a[1] - b[1]) * cv.height, vx = (c[0] - b[0]) * cv.width, vy = (c[1] - b[1]) * cv.height;
    const n = Math.hypot(ux, uy) * Math.hypot(vx, vy); if (!n) return 0;
    return Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / n))) * 180 / Math.PI;
  }
  function label(text, x, y, col) {
    const fs = Math.max(13, cv.height / 32); ctx.font = `700 ${fs}px system-ui, sans-serif`;
    const w = ctx.measureText(text).width + fs * 0.8, h = fs * 1.5;
    x = Math.min(Math.max(2, x), cv.width - w - 2); y = Math.min(Math.max(2, y), cv.height - h - 2);
    ctx.shadowBlur = 0; ctx.fillStyle = 'rgba(8,13,24,.85)'; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = col; ctx.textBaseline = 'middle'; ctx.fillText(text, x + fs * 0.4, y + h / 2);
  }
  function drawShape(s, preview) {
    const lw = Math.max(2.5, cv.height / 160), pts = s.pts.map(P);
    ctx.save(); ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = lw; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.shadowColor = 'rgba(0,0,0,.75)'; ctx.shadowBlur = 4;
    if (preview) ctx.setLineDash([lw * 2, lw * 2]);
    ctx.beginPath();
    if (s.type === 'pen' || s.type === 'line' || (s.type === 'angle' && pts.length < 3)) {
      pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke();
      if (s.type !== 'pen') pts.forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], lw * 1.3, 0, 7); ctx.fill(); });
    } else if (s.type === 'circle') {
      const r = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
      ctx.arc(pts[0][0], pts[0][1], r, 0, 7); ctx.stroke();
    } else if (s.type === 'angle') {
      const [a, b, c] = pts;
      ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.stroke();
      const r = Math.min(Math.hypot(a[0] - b[0], a[1] - b[1]), Math.hypot(c[0] - b[0], c[1] - b[1]), cv.height / 12);
      let a1 = Math.atan2(a[1] - b[1], a[0] - b[0]), a2 = Math.atan2(c[1] - b[1], c[0] - b[0]), d = a2 - a1;
      while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
      ctx.beginPath(); ctx.arc(b[0], b[1], r * 0.6, a1, a1 + d, d < 0); ctx.stroke();
      [a, b, c].forEach(p => { ctx.beginPath(); ctx.arc(p[0], p[1], lw * 1.3, 0, 7); ctx.fill(); });
      label(Math.round(angleDeg(s.pts[0], s.pts[1], s.pts[2])) + '°', b[0] + lw * 4, b[1] - cv.height / 18, s.color);
    }
    ctx.restore();
  }

  function render(ct) {
    if (ct == null) ct = v.currentTime || 0;
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (ballOn && ball) drawBall(ct);
    if (skelOn && pose) drawSkeleton(ct);
    if (pose && tracked.length) drawAutoAngles(ct);          // follows the clip while it plays or steps
    if (v.paused) {
      const tol = 0.6 / fps;
      for (const n of notes) if (n.kind === 'drawing' && (n.id === pinned || Math.abs(n.at - start - ct) < tol)) n.shapes.forEach(s => drawShape(s));
      shapes.forEach(s => drawShape(s));
      if (current) drawShape(current, true);
      if (anglePts) drawShape({type: 'angle', color, pts: hover ? anglePts.concat([hover]).slice(0, 3) : anglePts}, true);
    }
    clock.textContent = fmt(start + ct);
    if (document.activeElement !== scrub) scrub.value = ct;
    document.querySelectorAll('.vw-at').forEach(e => { e.textContent = fmt(start + ct); });
    bsave.disabled = !shapes.length;
    bsave.textContent = shapes.length ? 'Save drawing at ' + fmt(start + ct) : 'Save drawing';
  }

  /* ---------- video sync ---------- */
  if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
    const onFrame = (now, meta) => { render(meta.mediaTime); v.requestVideoFrameCallback(onFrame); };
    v.requestVideoFrameCallback(onFrame);
  } else {
    let raf = 0;
    const tick = () => { render(); if (!v.paused) raf = requestAnimationFrame(tick); };
    v.addEventListener('play', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
    v.addEventListener('timeupdate', () => render());
  }
  v.addEventListener('seeked', () => render());
  v.addEventListener('pause', () => { bplay.textContent = 'Play'; render(); });
  v.addEventListener('play', () => { bplay.textContent = 'Pause'; pinned = null; anglePts = null; render(); markList(); });
  v.addEventListener('loadedmetadata', () => {
    setAspect(v.videoWidth, v.videoHeight);
    if (isFinite(v.duration) && v.duration > 0) { dur = v.duration; scrub.max = dur; placeMarks(); }
  });
  v.addEventListener('loadeddata', () => {
    msg.hidden = true;
    if (!started) { started = true; const n = OPEN && notes.find(x => x.id === OPEN); n ? jump(n) : seek(contactFrame()); }
  });
  v.addEventListener('error', () => {
    msg.hidden = false;
    msg.textContent = "The clip couldn't be loaded. If the uploaded video was deleted (retention), only clips watched before still play.";
  });

  function seek(c) {
    c = Math.max(0, Math.min(c, (isFinite(v.duration) ? v.duration : dur) - 0.4 / fps));
    v.currentTime = c; render(c);
  }
  function step(d) {
    v.pause(); pinned = null;
    const k = Math.floor(v.currentTime * fps + 1e-3);
    seek((k + d + 0.5) / fps);                     // the middle of the frame: never ambiguous between two frames
  }
  function togglePlay() {
    if (v.paused) { if (v.ended || v.currentTime >= v.duration - 0.02) v.currentTime = 0; v.play().catch(() => {}); }
    else v.pause();
  }
  bplay.onclick = togglePlay;
  $('bprev').onclick = () => step(-1);
  $('bnext').onclick = () => step(1);
  const contactFrame = () => Math.floor(contact * fps + 1e-3) / fps + 0.5 / fps;   // middle of the contact frame
  $('bcontact').onclick = () => { v.pause(); pinned = null; seek(contactFrame()); };
  scrub.addEventListener('input', () => { v.pause(); pinned = null; seek(parseFloat(scrub.value)); });
  document.querySelectorAll('[data-rate]').forEach(b => b.onclick = () => {
    v.defaultPlaybackRate = v.playbackRate = parseFloat(b.dataset.rate);
    document.querySelectorAll('[data-rate]').forEach(x => x.setAttribute('aria-pressed', x === b));
  });
  v.defaultPlaybackRate = v.playbackRate = 0.5;
  $('skel').onchange = e => { skelOn = e.target.checked; render(); };
  $('balls').onchange = e => { ballOn = e.target.checked; render(); };
  document.addEventListener('keydown', e => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (tag === 'input' && e.target.type !== 'range' && e.target.type !== 'checkbox' || tag === 'textarea' || tag === 'select'
        || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === ',') { e.preventDefault(); step(-1); }
    else if (e.key === '.') { e.preventDefault(); step(1); }
    else if (e.key === ' ' && tag !== 'button' && tag !== 'a') { e.preventDefault(); togglePlay(); }
  });

  function placeMarks() {
    cmark.hidden = false;
    cmark.style.setProperty('--p', Math.max(0, Math.min(1, contact / dur)));
    document.querySelectorAll('.vw-nmark').forEach(e => e.remove());
    for (const n of notes) {
      const s = document.createElement('span'); s.className = 'vw-nmark k-' + n.kind;
      s.style.setProperty('--p', Math.max(0, Math.min(1, (n.at - start) / dur)));
      $('scrubbox').appendChild(s);
    }
  }

  /* ---------- tools (pointer events: mouse, pen and touch) ---------- */
  function setTool(t) {
    tool = t; anglePts = null; current = null; render();
    stage.classList.toggle('drawing', t !== 'none');
    document.querySelectorAll('[data-tool]').forEach(x => x.setAttribute('aria-pressed', x.dataset.tool === t));
    $('hint').textContent = {
      none: 'Keys: , and . step one frame, space plays or pauses. Pick a tool to draw on the paused frame.',
      pen: 'Pen: draw freehand on the paused frame.', line: 'Line: drag from one point to another.',
      circle: 'Circle: drag from the centre outwards.', angle: autoOn ? 'Auto angle: the racket elbow and both knees are followed through the clip. Tap a joint on the skeleton (elbow, knee, shoulder or hip) to add it, or tap a followed one to remove it.'
             : 'Angle: tap three points (end, corner, end), or tick Auto angle and tap a joint on the skeleton.'}[t];
    $('autobox').hidden = t !== 'angle';
    render();
  }
  document.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
  document.querySelectorAll('[data-color]').forEach(b => b.onclick = () => {
    color = b.dataset.color;
    document.querySelectorAll('[data-color]').forEach(x => x.setAttribute('aria-pressed', x === b));
  });
  const pt = e => { const r = cv.getBoundingClientRect();
    return [Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (e.clientY - r.top) / r.height))]; };
  const total = () => shapes.reduce((n, s) => n + s.pts.length, 0);
  cv.addEventListener('pointerdown', e => {
    if (tool === 'none') { if (e.button === 0) togglePlay(); return; }
    e.preventDefault();
    if (!v.paused) v.pause();
    if (shapes.length >= 60) { say('That is a lot of shapes: save this drawing first.', true); return; }
    const p = pt(e); hover = p;
    if (tool === 'angle' && autoOn) {
      if (!pose) { say('No skeleton for this clip, so there is nothing to follow.', true); return; }
      const j = nearestJoint(p, v.currentTime || 0);
      if (j == null) { say('Tap closer to a joint of the skeleton: elbow, knee, shoulder or hip.', true); return; }
      tracked = tracked.includes(j) ? tracked.filter(x => x !== j) : tracked.concat([j]);
      render(); return;
    }
    if (tool === 'angle') {
      anglePts = (anglePts || []).concat([p]);
      if (anglePts.length === 3) { shapes.push({type: 'angle', color, pts: anglePts}); anglePts = null; }
      render(); return;
    }
    try { cv.setPointerCapture(e.pointerId); } catch (_) {}
    current = {type: tool, color, pts: tool === 'pen' ? [p] : [p, p]};
    render();
  });
  cv.addEventListener('pointermove', e => {
    if (tool === 'none') return;
    const p = pt(e); hover = p;
    if (current) {
      if (current.type === 'pen') {
        const q = current.pts[current.pts.length - 1];
        if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.003 && current.pts.length < 2000 && total() + current.pts.length < 7900) current.pts.push(p);
      } else current.pts[1] = p;
      render();
    } else if (anglePts) render();
  });
  function finish() {
    if (!current) return;
    const s = current; current = null;
    if (s.type === 'pen') { if (s.pts.length === 1) s.pts.push(s.pts[0]); shapes.push(s); }
    else if (Math.hypot(s.pts[1][0] - s.pts[0][0], s.pts[1][1] - s.pts[0][1]) > 0.004) shapes.push(s);
    render();
  }
  cv.addEventListener('pointerup', finish);
  cv.addEventListener('pointercancel', finish);
  cv.addEventListener('pointerleave', () => { if (anglePts && !current) { hover = null; render(); } });
  $('bundo').onclick = () => { if (anglePts) anglePts = anglePts.length > 1 ? anglePts.slice(0, -1) : null; else shapes.pop(); render(); };
  $('bclear').onclick = () => { shapes = []; anglePts = null; current = null; pinned = null; tracked = []; render(); };
  $('autoang').onchange = e => {
    autoOn = e.target.checked; anglePts = null;
    // ticking shows angles straight away: the racket elbow and both knees; tapping a joint adds or removes one
    tracked = autoOn ? [(pose && pose.hand === 'left') ? 7 : 8, 13, 14] : [];
    if (autoOn && !pose) say('No skeleton for this clip, so there are no angles to follow.', true);
    setTool('angle');
  };

  /* ---------- notes ---------- */
  function sortNotes() { notes.sort((a, b) => a.at - b.at || a.id - b.id); }
  function jump(n) {
    v.pause(); pinned = n.id;
    seek(n.at - start);
    markList();
  }
  function markList() { list.querySelectorAll('li[data-id]').forEach(li => li.classList.toggle('on', +li.dataset.id === pinned)); }
  function renderList() {
    list.textContent = '';
    if (!notes.length) {
      const li = document.createElement('li'); li.className = 'muted small';
      li.textContent = 'No notes on this stroke yet. Pause on a frame, then draw, write a comment or record a voice note.';
      list.appendChild(li);
    }
    for (const n of notes) {
      const li = document.createElement('li'); li.className = 'vw-note'; li.dataset.id = n.id;
      const b = document.createElement('button'); b.type = 'button'; b.className = 'vw-jump';
      b.setAttribute('aria-label', 'Go to ' + n.ts + ': ' + n.label);
      const tg = document.createElement('span'); tg.className = 'tag'; tg.textContent = n.ts;
      const kd = document.createElement('span'); kd.className = 'vk k-' + n.kind;
      kd.textContent = {drawing: 'Drawing', comment: 'Comment', voice: 'Voice'}[n.kind];
      b.append(tg, kd);
      if (n.text) { const tx = document.createElement('span'); tx.className = 'vt'; tx.textContent = n.text; b.appendChild(tx); }
      b.onclick = () => jump(n);
      li.appendChild(b);
      if (n.kind === 'voice' && n.audio) {
        const au = document.createElement('audio'); au.controls = true; au.preload = 'none'; au.src = n.audio;
        au.setAttribute('aria-label', 'Voice note by ' + n.author + ' at ' + n.ts); li.appendChild(au);
      }
      const meta = document.createElement('div'); meta.className = 'vw-meta';
      const who = document.createElement('span');
      who.textContent = (n.mine ? 'You' : n.author) + (n.role === 'coach' ? ' (coach)' : '') + (n.kind === 'voice' && n.dur ? ' · ' + Math.round(n.dur) + ' s' : '');
      meta.appendChild(who);
      if (n.can_delete) {
        const del = document.createElement('button'); del.type = 'button'; del.className = 'link'; del.textContent = 'Delete';
        del.setAttribute('aria-label', 'Delete this ' + kd.textContent.toLowerCase() + ' at ' + n.ts);
        del.onclick = async () => {
          if (!confirm('Delete this ' + kd.textContent.toLowerCase() + '?')) return;
          try { await call(`/matches/${MID}/viewer/notes/${n.id}/delete`, ''); notes = notes.filter(x => x.id !== n.id);
                if (pinned === n.id) pinned = null; renderList(); placeMarks(); render(); say('Deleted.'); }
          catch (err) { say("Couldn't delete: " + err.message, true); }
        };
        meta.appendChild(del);
      }
      li.appendChild(meta);
      list.appendChild(li);
    }
    markList();
  }
  function added(n, what) {
    notes.push(n); sortNotes(); renderList(); placeMarks(); pinned = n.id; markList(); render();
    say(what + ' saved at ' + n.ts + '.');
  }

  $('fsave').addEventListener('submit', async e => {
    e.preventDefault();
    if (!shapes.length) return;
    bsave.disabled = true;
    try {
      const n = await call(`/matches/${MID}/viewer/notes`, JSON.stringify({kind: 'drawing', t: T, at: at(), shapes, text: $('dtext').value}), 'application/json');
      shapes = []; $('dtext').value = ''; added(n, 'Drawing');
    } catch (err) { say("Couldn't save the drawing: " + err.message, true); render(); }
  });
  $('fcomment').addEventListener('submit', async e => {
    e.preventDefault();
    const text = $('ctext').value.trim();
    if (!text) { $('ctext').focus(); return; }
    try {
      v.pause();
      const n = await call(`/matches/${MID}/viewer/notes`, JSON.stringify({kind: 'comment', t: T, at: at(), text}), 'application/json');
      $('ctext').value = ''; added(n, 'Comment');
    } catch (err) { say("Couldn't save the comment: " + err.message, true); }
  });

  /* ---------- voice notes (MediaRecorder) ---------- */
  const brec = $('brec'), recLabel = $('brec-l'), rtime = $('rtime'), pv = $('vpreview'), raudio = $('raudio');
  let rec = null, timer = 0, t0 = 0, blob = null, blobSec = 0, recAt = 0, blobUrl = null;
  const LIMIT = 60, MAXB = 2 * 1024 * 1024;
  function clearPreview() { if (blobUrl) URL.revokeObjectURL(blobUrl); blobUrl = null; blob = null; raudio.removeAttribute('src'); pv.classList.add('hidden'); rtime.textContent = ''; }
  brec.onclick = async () => {
    if (rec && rec.state === 'recording') { rec.stop(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
      say('Voice notes need microphone recording: open the app over https (the Tailscale address) or on this computer.', true); return;
    }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({audio: true}); }
    catch (err) { say('No microphone access (' + err.name + '). Allow the microphone for this site and try again.', true); return; }
    clearPreview(); v.pause();
    const mt = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'].find(x => MediaRecorder.isTypeSupported(x)) || '';
    const opts = {audioBitsPerSecond: 32000}; if (mt) opts.mimeType = mt;
    const chunks = [];
    try { rec = new MediaRecorder(stream, opts); } catch (_) { rec = new MediaRecorder(stream); }
    rec.ondataavailable = e => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      stream.getTracks().forEach(tr => tr.stop()); clearInterval(timer);
      blobSec = Math.min(LIMIT, (performance.now() - t0) / 1000);
      const type = (rec.mimeType || mt || 'audio/webm').split(';')[0].replace(/^video\//, 'audio/');
      blob = new Blob(chunks, {type});
      brec.setAttribute('aria-pressed', 'false'); brec.classList.remove('on'); recLabel.textContent = 'Record voice note';
      if (blob.size > MAXB) { say('That recording is over 2 MB; record a shorter one.', true); clearPreview(); return; }
      blobUrl = URL.createObjectURL(blob); raudio.src = blobUrl; pv.classList.remove('hidden');
      rtime.textContent = Math.round(blobSec) + ' s recorded at ' + fmt(recAt);
    };
    recAt = at();
    rec.start(250); t0 = performance.now();
    brec.setAttribute('aria-pressed', 'true'); brec.classList.add('on'); recLabel.textContent = 'Stop recording';
    timer = setInterval(() => {
      const s = (performance.now() - t0) / 1000;
      rtime.textContent = 'Recording… ' + Math.floor(s) + ' / ' + LIMIT + ' s';
      if (s >= LIMIT && rec.state === 'recording') rec.stop();
    }, 250);
  };
  $('rdiscard').onclick = clearPreview;
  $('rsave').onclick = async () => {
    if (!blob) return;
    const b = $('rsave'); b.disabled = true;
    try {
      const q = new URLSearchParams({t: T, at: recAt, dur: Math.max(0.1, blobSec).toFixed(1)});
      const n = await call(`/matches/${MID}/viewer/voice?${q}`, blob, blob.type || 'audio/webm');
      clearPreview(); added(n, 'Voice note');
    } catch (err) { say("Couldn't save the voice note: " + err.message, true); }
    b.disabled = false;
  };

  /* ---------- load ---------- */
  call(`/matches/${MID}/viewer/notes?t=${encodeURIComponent(T)}`).then(d => {
    notes = d.notes || []; sortNotes(); renderList(); placeMarks();
    if (OPEN && started) { const n = notes.find(x => x.id === OPEN); if (n) jump(n); }
    render();
  }).catch(err => { list.textContent = ''; say("Couldn't load the notes: " + err.message, true); });
  call(`/matches/${MID}/viewer/pose?t=${encodeURIComponent(T)}`).then(d => {
    pose = d; fps = d.fps || fps; start = d.start; contact = d.contact; dur = d.duration || dur;
    if (!fw) setAspect(d.w, d.h);
    placeMarks(); render();
  }).catch(() => { const s = $('skel'); s.checked = false; s.disabled = true; skelOn = false;
    s.parentElement.title = 'No pose for this moment'; });
  const noBall = (text) => { const b = $('balls'); b.checked = false; b.disabled = true; ballOn = false;
    $('ballbox').title = text; $('ballnote').textContent = text; };
  call(`/matches/${MID}/viewer/ball?t=${encodeURIComponent(T)}`).then(d => {
    if (!d.ran) return noBall("Ball tracking hasn't run for this match.");
    if (!d.points.length && !d.table) return noBall('Ball and table not detected in this clip.');
    ball = d; $('balls').disabled = false;
    $('ballnote').textContent = d.points.length
      ? `Ball found in ${d.points.length} of ${d.searched} frames of this clip (gaps are normal where the ball is blurred or hidden).`
      : 'Ball not detected in this clip' + (d.table ? '; table outline shown.' : '.');
    render();
  }).catch(() => noBall('No ball data for this moment.'));
  resize();
})();
