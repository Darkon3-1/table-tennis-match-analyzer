// Labelling page (eval/label_app.py). Keyboard-first; every confirmation is saved at once, so it is resumable.
"use strict";
const $ = (s) => document.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";
const S = { mid: null, mode: null, data: null };

function el(tag, attrs = {}, parent = null) {
  const e = tag.startsWith("svg:") ? document.createElementNS(SVGNS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") e.textContent = v; else if (k === "cls") e.setAttribute("class", v); else e.setAttribute(k, v);
  }
  if (parent) parent.appendChild(e);
  return e;
}
const fmt = (t) => { const m = Math.floor(t / 60), s = t - 60 * m; return `${m}:${s.toFixed(1).padStart(4, "0")}`; };
const tkey = (t) => (Math.round(t * 10) / 10).toFixed(1);
function flash(msg, kind = "") { const s = $("#saved"); s.textContent = msg; s.className = "saved " + kind; }

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { const t = await r.text(); flash(`not saved: ${t.slice(0, 120)}`, "err"); throw new Error(t); }
  return r.json();
}

// ------------------------------------------------------------------ routing (#m=15&mode=vis&t=120)
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  return { mid: h.get("m") ? +h.get("m") : null, mode: h.get("mode") || "vis", t: h.get("t") };
}
function writeHash(extra = {}) {
  const h = new URLSearchParams({ m: S.mid, mode: S.mode, ...extra });
  history.replaceState(null, "", "#" + h.toString());
}

async function start() {
  const ms = await api("/api/matches");
  const sel = $("#match");
  el("option", { value: "", text: "— match —" }, sel);
  for (const m of ms) el("option", { value: m.id, text: `${m.id}: ${m.title}` }, sel);
  const rows = $("#match-rows");
  for (const m of ms) {
    const tr = el("tr", { cls: "row" }, rows);
    const cell = (txt, done) => el("td", { text: txt, cls: done ? "done" : "" }, tr);
    cell(m.id); cell(m.title); cell(fmt(m.duration || 0));
    cell(`${m.vis_done} / ${m.vis_total}`, m.vis_done >= m.vis_total);
    cell(m.setups ? `${m.setups_done} / ${m.setups}` : "–", m.setups && m.setups_done >= m.setups);
    cell(`${m.serves}${m.serves_complete ? " (complete)" : ""}`, m.serves_complete);
    cell(`${m.frames_cached} / ${m.vis_total}${m.proxy ? " + video" : ""}`);
    tr.onclick = () => { location.hash = `m=${m.id}&mode=vis`; };
  }
  sel.onchange = () => { if (sel.value) location.hash = `m=${sel.value}&mode=${S.mode || "vis"}`; };
  for (const b of document.querySelectorAll("#modes button")) b.onclick = () => { if (S.mid) { location.hash = `m=${S.mid}&mode=${b.dataset.mode}`; } };
  window.addEventListener("hashchange", route);
  document.addEventListener("keydown", onKey);
  route();
}

async function route() {
  const h = readHash();
  if (!h.mid) {
    for (const v of document.querySelectorAll("main")) v.classList.add("hidden");
    $("#list-view").classList.remove("hidden");
    S.mid = null; return;
  }
  if (h.mid !== S.mid) {
    S.mid = h.mid; S.data = null; flash("loading…");
    S.data = await api(`/api/match/${S.mid}`);
    flash("");
    $("#match").value = S.mid;
    visInit(); tableInit(); serveInit();
  }
  S.mode = h.mode;
  for (const v of document.querySelectorAll("main")) v.classList.add("hidden");
  $(`#${S.mode}-view`).classList.remove("hidden");
  for (const b of document.querySelectorAll("#modes button")) b.setAttribute("aria-selected", b.dataset.mode === S.mode);
  if (S.mode === "vis") visShow(h.t != null ? +h.t : null);
  if (S.mode === "table") tableShow();
  if (S.mode === "serve") serveShow();
  if (S.mode !== "serve") { const v = $("#sv-video"); if (!v.paused) v.pause(); }
}

function onKey(e) {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT" && e.target.type !== "checkbox") return;
  if (e.ctrlKey || e.metaKey) return;
  const fn = { vis: visKey, table: tableKey, serve: serveKey }[S.mode];
  if (S.mid && fn && fn(e) !== false) e.preventDefault();
}

// ================================================================== mode 1: who is visible, every 5 s
const V = { times: [], i: 0, labels: {}, cur: null, active: "player" };

function visInit() {
  const d = S.data;
  V.times = Object.values(d.grid).map((f) => f.t).sort((a, b) => a - b);
  V.labels = {};
  for (const e of d.visibility_5s) V.labels[tkey(e.t)] = e;
  $("#role-player .who").textContent = d.info.player;
  $("#role-opponent .who").textContent = d.info.opponent;
  const strip = $("#vis-strip"); strip.innerHTML = "";
  V.times.forEach((t, i) => { const c = el("i", { title: fmt(t) }, strip); c.onclick = () => visGo(i); });
  for (const r of ["player", "opponent"]) {
    document.querySelector(`#role-${r}`).onclick = () => { V.active = r; visRender(); };
  }
  visRefs();
}

function visStrip() {
  const cells = $("#vis-strip").children;
  V.times.forEach((t, i) => {
    const l = V.labels[tkey(t)], g = S.data.grid[tkey(t)];
    cells[i].className = (l && l.confirmed ? "conf" : (l || (g && Object.keys(g.sug).length)) ? "sug" : "") + (i === V.i ? " cur" : "");
  });
}

function nearestIdx(t) { let b = 0; V.times.forEach((x, i) => { if (Math.abs(x - t) < Math.abs(V.times[b] - t)) b = i; }); return b; }

function visShow(t) {
  if (t != null) V.i = nearestIdx(t);
  else if (V.cur == null) { const u = V.times.findIndex((x) => !(V.labels[tkey(x)] || {}).confirmed); V.i = u < 0 ? 0 : u; }
  visGo(V.i);
}

// the working state of one frame: {player: {state, i, box, tid, end, src}, opponent: {...}}
function visState(t) {
  const k = tkey(t), g = S.data.grid[k] || { dets: [], sug: {} }, lab = V.labels[k];
  const st = { player: null, opponent: null };
  const fromEntry = (e, role, src) => {
    if (!e[role]) return null;
    const r = { state: e[role], box: e[`${role}_box`], tid: e[`${role}_tid`], end: e[`${role}_end`], src };
    if (r.state === "box" && r.box) {
      let best = -1, bi = 0;
      g.dets.forEach((d, j) => { const v = iou(d.box, r.box); if (v > bi) { bi = v; best = j; } });
      r.i = bi > 0.6 ? best : null;
    }
    return r;
  };
  if (lab && lab.confirmed) {
    for (const r of ["player", "opponent"]) st[r] = fromEntry(lab, r, "confirmed");
    return { st, g, confirmed: true };
  }
  for (const r of ["player", "opponent"]) {
    const s = g.sug[r];
    if (lab && lab[r]) st[r] = fromEntry(lab, r, (lab.by || "auto").replace("auto:", "app "));
    else if (s && s.state === "box") st[r] = { state: "box", i: s.i, box: g.dets[s.i].box, tid: g.dets[s.i].tid, src: s.src === "track" ? "app track" : "app follow" };
    else if (s) st[r] = { state: "nobox", ghost: s.box, src: s.src };
  }
  // continuity from the frame before (the owner's own label): same track, else about the same place
  const prev = V.labels[tkey(t - S.data.step)];
  if (prev && prev.confirmed) {
    for (const r of ["player", "opponent"]) {
      if (st[r] || !prev[r]) continue;
      if (prev[r] === "box" && prev[`${r}_box`]) {
        let j = g.dets.findIndex((d) => d.tid != null && d.tid === prev[`${r}_tid`]);
        let src = "same track as 5 s before";
        if (j < 0) {
          let bi = 0.3; j = -1;
          g.dets.forEach((d, q) => { const v = iou(d.box, prev[`${r}_box`]); if (v > bi) { bi = v; j = q; } });
          src = "same place as 5 s before";
        }
        if (j >= 0) st[r] = { state: "box", i: j, box: g.dets[j].box, tid: g.dets[j].tid, end: prev[`${r}_end`], src };
      } else if (prev[r] !== "box") st[r] = { state: prev[r], end: prev[`${r}_end`], src: "as 5 s before" };
    }
    for (const r of ["player", "opponent"]) {        // a box can't be both
      const o = r === "player" ? "opponent" : "player";
      if (st[r] && st[o] && st[r].i != null && st[r].i === st[o].i && st[r].src.startsWith("same")) st[r] = null;
    }
  }
  return { st, g, confirmed: false };
}

function iou(a, b) {
  const x0 = Math.max(a[0], b[0]), y0 = Math.max(a[1], b[1]), x1 = Math.min(a[2], b[2]), y1 = Math.min(a[3], b[3]);
  const i = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9);
}

function netY(t) {
  for (const s of S.data.table_setups) if (s.t0 <= t && t <= s.t1 && s.net) return (s.net[0][1] + s.net[1][1]) / 2;
  return null;
}

// near/far: the lower feet in the image are nearer the camera; alone, compare with the net's height
function fillEnds(t, st) {
  const p = st.player, o = st.opponent;
  const box = (r) => r && r.state === "box" ? r.box : (r && r.ghost) || null;
  const ny = netY(t);
  for (const [r, other] of [[p, o], [o, p]]) {
    if (!r || r.end || (r.state !== "box" && r.state !== "nobox")) continue;
    const b = box(r), ob = box(other);
    if (b && ob) r.end = b[3] >= ob[3] ? "near" : "far";
    else if (b && ny != null) r.end = b[3] >= ny ? "near" : "far";
    else if (other && other.end) r.end = other.end === "near" ? "far" : "near";
    else {
      const prev = V.labels[tkey(t - S.data.step)];
      const who = r === p ? "player" : "opponent";
      if (prev && prev[`${who}_end`]) r.end = prev[`${who}_end`];
    }
  }
}

function visGo(i) {
  V.i = Math.max(0, Math.min(V.times.length - 1, i));
  const t = V.times[V.i];
  V.cur = visState(t);
  fillEnds(t, V.cur.st);
  V.active = "player";
  V.touched = { player: false, opponent: false };
  const img = $("#vis-img");
  $("#vis-loading").classList.remove("hidden");
  img.onload = () => { $("#vis-loading").classList.add("hidden"); visRender(); };
  img.onerror = () => { setTimeout(() => { if (V.times[V.i] === t) img.src = `/frame/${S.mid}/${t}.jpg?r=${Date.now()}`; }, 1500); };
  img.src = `/frame/${S.mid}/${t}.jpg?v=2`;
  // warm the next frames
  for (let k = 1; k <= 3; k++) if (V.times[V.i + k] != null) new Image().src = `/frame/${S.mid}/${V.times[V.i + k]}.jpg?v=2`;
  writeHash({ t });
  visRender();
}

function visOrder(g, st) {
  // numbering: the player's box first, the opponent's second, then the rest by size (largest first)
  const idx = g.dets.map((_, j) => j);
  const rank = (j) => (st.player && st.player.i === j ? 0 : st.opponent && st.opponent.i === j ? 1 : 2);
  const area = (d) => (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]);
  idx.sort((a, b) => rank(a) - rank(b) || area(g.dets[b]) - area(g.dets[a]));
  return idx;
}

function visRender() {
  const t = V.times[V.i], { st, g } = V.cur, W = S.data.info.W, H = S.data.info.H;
  $("#vis-t").textContent = `${fmt(t)}  (${t.toFixed(0)} s)`;
  $("#vis-n").textContent = `${V.i + 1} / ${V.times.length}` + (V.cur.confirmed ? " · confirmed" : "");
  const svg = $("#vis-svg"); svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "none");
  if (!V.order || V.orderT !== t) { V.order = visOrder(g, st); V.orderT = t; }
  const fs = Math.max(18, H / 32);
  // drawn largest first, so a small box inside a big one stays clickable
  const area = (j) => (g.dets[j].box[2] - g.dets[j].box[0]) * (g.dets[j].box[3] - g.dets[j].box[1]);
  const drawOrder = V.order.map((j, n) => [j, n]).sort((a, b) => area(b[0]) - area(a[0]));
  drawOrder.forEach(([j, n]) => {
    const d = g.dets[j], b = d.box;
    let cls = "box";
    let tag = null;
    for (const r of ["player", "opponent"]) {
      if (st[r] && st[r].state === "box" && st[r].i === j) { cls += " " + r + (st[r].src === "confirmed" || st[r].src === "owner" ? "" : " sug"); tag = r; }
    }
    const rect = el("svg:rect", { x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1], cls }, svg);
    rect.onclick = (ev) => visAssign(ev.shiftKey ? "opponent" : V.active, j);
    if (n < 10) el("svg:text", { x: b[0] + 3, y: b[1] - 4, cls: "num", "font-size": fs, text: (n + 1) % 10 }, svg);
    if (tag) el("svg:text", { x: b[0] + fs * 1.1, y: b[1] - 4, cls: "tag " + tag, "font-size": fs * 0.8, text: tag === "player" ? S.data.info.player : S.data.info.opponent }, svg);
  });
  for (const r of ["player", "opponent"]) {
    const s = st[r];
    if (s && s.state === "nobox" && s.ghost) {
      const b = s.ghost;
      el("svg:rect", { x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1], cls: "ghost" }, svg);
    }
    const card = document.querySelector(`#role-${r}`);
    card.classList.toggle("active", V.active === r);
    const label = !s ? "?" : s.state === "box" ? `box ${V.order.indexOf(s.i) + 1}` : s.state === "nobox" ? "in view, no box" : "not in view";
    const end = s && s.end ? ` · ${s.end} end` : "";
    const how = !s ? "" : s.src === "confirmed" || s.src === "owner" ? `<span class="conf">✓</span>` : `<span class="sug">suggested (${s.src})</span>`;
    card.querySelector(".rstate").innerHTML = `${label}${end}<br>${how}`;
  }
  const missing = ["player", "opponent"].filter((r) => !st.player && r === "player" || !st.opponent && r === "opponent");
  $("#vis-hint").textContent = missing.length ? `Nothing suggested for the ${missing.join(" and ")}: pick a box, N or X.` : "";
  visStrip();
}

// crops of each person (from the first frame where we know them) so it is clear who is who
function visRefs() {
  for (const r of ["player", "opponent"]) {
    const c = document.querySelector(`#role-${r} canvas`), ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    let hit = null;
    for (const t of V.times) {
      const l = V.labels[tkey(t)];
      if (l && l[r] === "box" && l[`${r}_box`] && (l.confirmed || !hit)) { hit = [t, l[`${r}_box`]]; if (l.confirmed) break; }
    }
    if (!hit) for (const t of V.times) { const g = S.data.grid[tkey(t)], s = g.sug[r]; if (s && s.state === "box" && s.src === "follow") { hit = [t, g.dets[s.i].box]; break; } }
    if (!hit) continue;
    const im = new Image();
    im.onload = () => {
      const k = im.naturalWidth / S.data.info.W, [x0, y0, x1, y1] = hit[1].map((v) => v * k);
      const w = x1 - x0, h = y1 - y0, sc = Math.min(c.width / w, c.height / h);
      ctx.drawImage(im, x0, y0, w, h, (c.width - w * sc) / 2, (c.height - h * sc) / 2, w * sc, h * sc);
    };
    im.src = `/frame/${S.mid}/${hit[0]}.jpg?v=2`;
  }
}

function otherRole(r) { return r === "player" ? "opponent" : "player"; }

function visSet(role, val) {
  const st = V.cur.st, o = otherRole(role);
  st[role] = { ...val, src: "owner" };
  if (val.state === "box" && st[o] && st[o].i === val.i) st[o] = null;
  st[role].end = null;
  if (st[o] && st[o].src !== "owner" && st[o].state === "box") st[o].end = null;
  fillEnds(V.times[V.i], st);
  V.touched[role] = true;
  if (role === "player" && !V.touched.opponent) { V.active = "opponent"; visRender(); return; }
  visCommit();
}

function visAssign(role, j) {
  const d = V.cur.g.dets[j];
  V.active = role;
  visSet(role, { state: "box", i: j, box: d.box, tid: d.tid });
}

async function visCommit() {
  const t = V.times[V.i], st = V.cur.st;
  for (const r of ["player", "opponent"]) {
    if (!st[r]) { V.active = r; visRender(); $("#vis-hint").textContent = `Say where the ${r} is first (box number, N or X).`; return; }
  }
  const e = { t, confirmed: true, by: "owner" };
  for (const r of ["player", "opponent"]) {
    const s = st[r];
    e[r] = s.state; e[`${r}_box`] = s.state === "box" ? s.box : null; e[`${r}_tid`] = s.state === "box" ? s.tid : null;
    e[`${r}_end`] = s.end || null;
  }
  V.labels[tkey(t)] = e;
  const i = V.i;
  visGo(i + 1);
  try {
    const r = await api(`/api/save/${S.mid}/visibility`, { entries: [e] });
    flash(`saved ${fmt(t)} · ${r.n} confirmed`, "ok");
    if (r.n <= 2) visRefs();
  } catch (err) { delete V.labels[tkey(t)]; visGo(i); }
}

function visKey(e) {
  const k = e.key, st = V.cur && V.cur.st;
  if (!st) return false;
  if (/^[0-9]$/.test(k)) {
    const n = k === "0" ? 9 : +k - 1;
    if (V.order[n] != null) visAssign(V.active, V.order[n]);
    return;
  }
  switch (k.toLowerCase()) {
    case "n": visSet(V.active, { state: "nobox", ghost: st[V.active] && st[V.active].ghost }); return;
    case "x": visSet(V.active, { state: "out" }); return;
    case "enter": visCommit(); return;
    case "tab": V.active = otherRole(V.active); visRender(); return;
    case "e": {
      for (const r of ["player", "opponent"]) if (st[r] && (st[r].state === "box" || st[r].state === "nobox")) st[r].end = st[r].end === "near" ? "far" : "near";
      visRender(); return;
    }
    case "backspace": st[V.active] = null; V.touched[V.active] = false; visRender(); return;
    case "arrowleft": visGo(V.i - (e.shiftKey ? 10 : 1)); return;
    case "arrowright": visGo(V.i + (e.shiftKey ? 10 : 1)); return;
    case "u": case " ": {
      let j = V.times.findIndex((x, q) => q > V.i && !(V.labels[tkey(x)] || {}).confirmed);
      if (j < 0) j = V.times.findIndex((x) => !(V.labels[tkey(x)] || {}).confirmed);
      if (j >= 0) visGo(j); else flash("every frame of this match is confirmed", "ok");
      return;
    }
  }
  return false;
}

// ================================================================== mode 2: table corners per camera set-up
const T = { setups: [], i: 0, sel: 0, drag: null };
const PT_NAMES = ["1", "2", "3", "4", "N1", "N2"];

function tableInit() {
  T.setups = S.data.table_setups.map((s) => JSON.parse(JSON.stringify(s)));
  T.i = Math.max(0, T.setups.findIndex((s) => !s.confirmed));
  T.sel = 0;
  const film = $("#tb-film"); film.innerHTML = "";
  for (const t of Object.values(S.data.grid).map((f) => f.t).sort((a, b) => a - b)) {
    const f = el("figure", { "data-t": t }, film);
    el("img", { loading: "lazy", src: `/frame/${S.mid}/${t}.jpg?v=2`, alt: "" }, f);
    el("figcaption", { text: fmt(t) }, f);
    f.title = "click: a new camera set-up starts here (click a set-up's first frame again to merge it back)";
    f.onclick = () => tableSplit(t);
  }
  const svg = $("#tb-svg");
  svg.onpointermove = (e) => {
    if (T.drag == null) return;
    const p = svgPoint(svg, e), s = T.setups[T.i];
    setPt(s, T.drag, [Math.round(p.x), Math.round(p.y)]);
    tableRender();
  };
  svg.onpointerup = () => { T.drag = null; };
}

const COLORS = ["#ff7a1a", "#3ba0ff", "#2fd27a", "#c77dff", "#ffc24a", "#ff6b9e"];

// the set-up holding time t (a boundary frame belongs to the set-up that starts there)
function setupAt(t) {
  return T.setups.findIndex((x, i) => x.t0 - 0.01 <= t && (t < x.t1 - 0.01 || i === T.setups.length - 1));
}
function svgPoint(svg, e) { const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY; return p.matrixTransform(svg.getScreenCTM().inverse()); }
function getPt(s, k) { return k < 4 ? s.corners[k] : s.net[k - 4]; }
function setPt(s, k, v) { if (k < 4) s.corners[k] = v; else s.net[k - 4] = v; s.confirmed = false; s.by = "owner"; s._dirty = true; }

function tableShow() { tableGo(T.i); }

function tableGo(i) {
  T.i = Math.max(0, Math.min(T.setups.length - 1, i));
  const s = T.setups[T.i];
  if (!s.net) s.net = [[S.data.info.W / 2, S.data.info.H * 0.43], [S.data.info.W / 2, S.data.info.H * 0.7]];
  if (!s.corners) s.corners = null;
  const img = $("#tb-img");
  img.onload = () => tableRender();
  img.src = `/frame/${S.mid}/${s.t_still}.jpg?v=2`;
  tableRender();
}

function tableRender() {
  const s = T.setups[T.i], W = S.data.info.W, H = S.data.info.H;
  $("#tb-title").textContent = `Set-up ${T.i + 1} of ${T.setups.length}: ${fmt(s.t0)}–${fmt(s.t1)}`;
  $("#tb-from").textContent = (s.confirmed ? "✓ confirmed. " : "Not confirmed yet. ") + (s.table_visible === false ? "No table visible. " : "") + (s.guess_from ? "Start: " + s.guess_from : "") + ` · still at ${fmt(s.t_still)}`;
  const svg = $("#tb-svg"); svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("preserveAspectRatio", "none");
  if (s.table_visible !== false && s.corners) {
    el("svg:polygon", { points: s.corners.map((p) => p.join(",")).join(" "), cls: "tpoly" + (s.confirmed ? "" : " auto") }, svg);
    el("svg:line", { x1: s.net[0][0], y1: s.net[0][1], x2: s.net[1][0], y2: s.net[1][1], cls: "tnet" }, svg);
    const r = Math.max(7, W / 160), fs = Math.max(16, H / 40);
    for (let k = 0; k < 6; k++) {
      const p = getPt(s, k);
      const c = el("svg:circle", { cx: p[0], cy: p[1], r, cls: "handle" + (k >= 4 ? " net" : "") + (k === T.sel ? " sel" : "") }, svg);
      c.onpointerdown = (e) => { T.drag = k; T.sel = k; svg.setPointerCapture(e.pointerId); e.preventDefault(); tableRender(); };
      el("svg:text", { x: p[0] + r + 2, y: p[1] - r, cls: "hl", "font-size": fs, text: PT_NAMES[k] }, svg);
    }
  }
  const list = $("#tb-list"); list.innerHTML = "";
  T.setups.forEach((x, i) => {
    const li = el("li", { cls: i === T.i ? "cur" : "" }, list);
    li.innerHTML = `<span style="color:${COLORS[i % COLORS.length]}">■</span> ${fmt(x.t0)}–${fmt(x.t1)} <span class="st ${x.confirmed ? "done" : "muted"}">${x.confirmed ? "✓" : "to do"}${x.table_visible === false ? " · no table" : ""}</span>`;
    li.onclick = () => tableGo(i);
  });
  for (const f of document.querySelectorAll("#tb-film figure")) {
    const t = +f.dataset.t, k = setupAt(t);
    f.style.setProperty("--c", COLORS[(k < 0 ? 0 : k) % COLORS.length]);
    f.classList.toggle("start", k > 0 && Math.abs(T.setups[k].t0 - t) < 0.01);
    f.classList.toggle("cur", Math.abs(t - s.t_still) < 0.01);
  }
  loupe();
}

function loupe() {
  const c = $("#loupe"), ctx = c.getContext("2d"), img = $("#tb-img"), s = T.setups[T.i];
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, c.width, c.height);
  if (!img.naturalWidth || !s.corners || s.table_visible === false) return;
  const k = img.naturalWidth / S.data.info.W, p = getPt(s, T.sel), Z = 4, half = c.width / Z / 2;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, p[0] * k - half, p[1] * k - half, half * 2, half * 2, 0, 0, c.width, c.height);
  ctx.strokeStyle = "#ff7a1a"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(c.width / 2, 0); ctx.lineTo(c.width / 2, c.height); ctx.moveTo(0, c.height / 2); ctx.lineTo(c.width, c.height / 2); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.font = "bold 14px sans-serif"; ctx.fillText(PT_NAMES[T.sel], 6, 18);
}

async function tableSave(msg) {
  const body = T.setups.map(({ _dirty, ...x }) => x);
  const r = await api(`/api/save/${S.mid}/table`, { setups: body });
  S.data.table_setups = r.table_setups; S.data.table_setups_saved = true;
  flash(msg || "saved", "ok");
}

async function tableSplit(t) {
  const k = setupAt(t);
  if (k < 0) return;
  const s = T.setups[k];
  if (k > 0 && Math.abs(s.t0 - t) < 0.01) {                      // merge into the set-up before
    const p = T.setups[k - 1];
    p.t1 = s.t1; p.confirmed = false;
    T.setups.splice(k, 1);
    T.i = k - 1;
  } else if (Math.abs(s.t0 - t) < 0.01) {
    return;
  } else {                                                         // split at t
    // the new part starts from the corners the owner already placed (a camera nudge moves them a little), else from
    // the app's table for that stretch
    const mine = s.by === "owner" && s.corners;
    const g = mine ? { corners: s.corners, net: s.net, from: `copied from the set-up before (${fmt(s.t0)})` }
      : await api(`/api/guess/${S.mid}`, { t0: t, t1: s.t1 });
    const n = { t0: t, t1: s.t1, t_still: Math.round((t + s.t1) / 2 / 5) * 5, corners: g.corners.map((p) => p.slice()),
      net: (g.net || s.net).map((p) => p.slice()), table_visible: true, confirmed: false, by: mine ? "owner" : "auto", guess_from: g.from };
    s.t1 = t; s.confirmed = false;
    if (s.t_still >= t) s.t_still = Math.max(s.t0, t - 5);
    T.setups.splice(k + 1, 0, n);
    T.i = k + 1;
  }
  await tableSave("set-ups changed: confirm each changed one");
  tableGo(T.i);
}

function tableKey(e) {
  const s = T.setups[T.i], k = e.key;
  if (!s) return false;
  const nudge = { arrowleft: [-1, 0], arrowright: [1, 0], arrowup: [0, -1], arrowdown: [0, 1] }[k.toLowerCase()];
  if (nudge && s.corners) {
    const p = getPt(s, T.sel), m = e.shiftKey ? 10 : 1;
    setPt(s, T.sel, [p[0] + nudge[0] * m, p[1] + nudge[1] * m]); tableRender(); return;
  }
  switch (k.toLowerCase()) {
    case "tab": T.sel = (T.sel + (e.shiftKey ? 5 : 1)) % 6; tableRender(); return;
    case "enter": {
      s.confirmed = true; s.by = "owner";
      tableSave(`set-up ${T.i + 1} confirmed`).then(() => {
        const j = T.setups.findIndex((x) => !x.confirmed);
        if (j >= 0) tableGo(j); else { tableRender(); flash("all set-ups of this match confirmed", "ok"); }
      });
      return;
    }
    case "x": s.table_visible = s.table_visible === false; s.confirmed = false; if (s.table_visible && !s.corners) s.corners = S.data.table_setups[T.i]?.corners; tableRender(); return;
    case "r": api(`/api/guess/${S.mid}`, { t0: s.t0, t1: s.t1 }).then((g) => { s.corners = g.corners; s.net = g.net || s.net; s.guess_from = g.from; s.confirmed = false; s.table_visible = true; tableRender(); }); return;
    case ",": case ".": {
      const nt = s.t_still + (k === "," ? -5 : 5);
      if (nt >= s.t0 - 0.01 && nt <= s.t1) { s.t_still = nt; tableGo(T.i); }
      return;
    }
    case "d": {                                                     // a spread-out default shape to drag from
      const W = S.data.info.W, H = S.data.info.H;
      s.corners = [[.36 * W, .45 * H], [.64 * W, .45 * H], [.70 * W, .68 * H], [.30 * W, .68 * H]].map((p) => p.map(Math.round));
      s.net = [[.5 * W, .43 * H], [.5 * W, .70 * H]].map((p) => p.map(Math.round));
      s.table_visible = true; s.confirmed = false; s.by = "owner"; tableRender(); return;
    }
    case "p": {                                                     // start from the set-up before (a drifted camera)
      const prev = T.setups[T.i - 1];
      if (prev && prev.corners) {
        s.corners = prev.corners.map((q) => q.slice()); s.net = (prev.net || s.net).map((q) => q.slice());
        s.table_visible = true; s.confirmed = false; s.by = "owner"; s.guess_from = `copied from set-up ${T.i}`; tableRender();
      }
      return;
    }
    case "[": tableGo(T.i - 1); return;
    case "]": tableGo(T.i + 1); return;
    case "u": { const j = T.setups.findIndex((x) => !x.confirmed); if (j >= 0) tableGo(j); return; }
  }
  return false;
}

// ================================================================== mode 3: every serve
const SV = { serves: [], cands: [], rates: [0.5, 0.75, 1, 1.5, 2], rate: 2, fps: 30, poll: null };

function serveInit() {
  SV.serves = S.data.serves_all.filter((s) => s.confirmed).map((s) => ({ ...s }));
  SV.cands = S.data.serve_candidates;
  SV.fps = S.data.info.fps || 30;
  $("#sv-complete").checked = !!S.data.label_meta.serves_complete;
  $("#sv-complete").onchange = () => serveSave();
  const v = $("#sv-video");
  v.removeAttribute("src"); v.load();
  if (S.data.proxy) { v.src = `/proxy/${S.mid}.mp4`; $("#sv-prep").classList.add("hidden"); }
  else $("#sv-prep").classList.remove("hidden");
  $("#sv-make").onclick = async () => { await api(`/api/proxy/${S.mid}`, {}); servePoll(); };
  v.ontimeupdate = serveRender;
  v.onseeked = serveRender;
  v.onloadedmetadata = serveRender;
  $("#sv-line").onclick = (e) => {
    const c = e.currentTarget, r = c.getBoundingClientRect();
    v.currentTime = (e.clientX - r.left) / r.width * S.data.info.duration;
  };
}

async function servePoll() {
  clearInterval(SV.poll);
  const tick = async () => {
    const s = await api(`/api/status/${S.mid}`);
    if (s.proxy) { clearInterval(SV.poll); S.data.proxy = true; $("#sv-prep").classList.add("hidden"); $("#sv-video").src = `/proxy/${S.mid}.mp4`; return; }
    $("#sv-prog").textContent = !s.proxy_queued && s.proxy_progress == null ? "about 1 min per 10 min of video" :
      s.proxy_progress == null ? `waiting (${s.busy || "queued"})…` : s.proxy_progress < 0 ? "failed: see the server window" : `making it: ${Math.round(s.proxy_progress * 100)}%`;
  };
  SV.poll = setInterval(tick, 2000); tick();
}

function serveShow() { serveRender(); if (!S.data.proxy) servePoll(); }

function serveRender() {
  const v = $("#sv-video"), t = v.currentTime || 0, dur = S.data.info.duration;
  $("#sv-t").textContent = `${fmt(t)}  (${t.toFixed(2)} s)`;
  $("#sv-rate").textContent = `${SV.rates[SV.rate]}×`;
  const nx = SV.cands.find((c) => c.t > t + 0.5);
  $("#sv-next").textContent = nx ? `next place to check (K): ${fmt(nx.t)} · ${nx.kind}` : "no more places to check after this point";
  const c = $("#sv-line"), w = c.clientWidth;
  if (c.width !== w) c.width = w;
  const ctx = c.getContext("2d"), H = c.height, X = (x) => x / dur * w;
  ctx.clearRect(0, 0, w, H);
  ctx.fillStyle = "#6c7a94";
  for (const k of SV.cands) ctx.fillRect(X(k.t), 4, 1, 12);
  ctx.setLineDash([2, 2]);
  for (const s of S.data.serves_seed) {
    ctx.strokeStyle = s.server === "player" ? "#ff7a1a" : "#3ba0ff";
    ctx.beginPath(); ctx.moveTo(X(s.t) + 0.5, 18); ctx.lineTo(X(s.t) + 0.5, 30); ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const s of SV.serves) { ctx.fillStyle = s.server === "player" ? "#ff7a1a" : "#3ba0ff"; ctx.fillRect(X(s.t) - 1, 30, 3, 20); }
  ctx.fillStyle = "#fff"; ctx.fillRect(X(t), 0, 2, H);
  // the list
  const list = $("#sv-list");
  if (list.dataset.n !== String(SV.serves.length) + SV.serves.map((s) => s.t + s.server).join()) {
    list.dataset.n = String(SV.serves.length) + SV.serves.map((s) => s.t + s.server).join();
    list.innerHTML = "";
    for (const s of SV.serves) {
      const li = el("li", { cls: s.server, text: `${fmt(s.t)}  ${s.server === "player" ? S.data.info.player : S.data.info.opponent}` }, list);
      li.dataset.t = s.t;
      li.onclick = () => { v.pause(); v.currentTime = Math.max(0, s.t - 1); };
    }
  }
  for (const li of list.children) li.classList.toggle("near", Math.abs(+li.dataset.t - t) < 1.5);
}

async function serveSave(msg) {
  SV.serves.sort((a, b) => a.t - b.t);
  const r = await api(`/api/save/${S.mid}/serves`, { serves: SV.serves, complete: $("#sv-complete").checked });
  S.data.label_meta.serves_complete = $("#sv-complete").checked;
  flash(msg || `saved · ${r.n} serves`, "ok");
  serveRender();
}

function serveMark(server) {
  const v = $("#sv-video"), t = Math.round(v.currentTime * 100) / 100;
  v.pause();
  let s = SV.serves.find((x) => Math.abs(x.t - t) <= 1.0);
  if (s) { s.t = t; s.server = server; } else SV.serves.push({ t, server, confirmed: true, by: "owner" });
  serveSave(`serve ${fmt(t)} by ${server === "player" ? S.data.info.player : S.data.info.opponent}`);
}

function serveKey(e) {
  const v = $("#sv-video"), k = e.key.toLowerCase();
  if (!S.data.proxy && k !== "c") return false;
  const fr = 1 / SV.fps;
  switch (k) {
    case " ": v.paused ? v.play() : v.pause(); return;
    case "p": serveMark("player"); return;
    case "o": serveMark("opponent"); return;
    case "arrowleft": case "arrowright": {
      const d = (k === "arrowleft" ? -1 : 1) * (e.altKey ? 5 : e.shiftKey ? 1 : fr);
      v.pause(); v.currentTime = Math.max(0, v.currentTime + d); return;
    }
    case "k": case "j": {
      const t = v.currentTime;
      const c = k === "k" ? SV.cands.find((x) => x.t - 2 > t + 0.3) : [...SV.cands].reverse().find((x) => x.t - 2 < t - 0.3);
      if (c) { v.currentTime = Math.max(0, c.t - 2); v.play(); }
      return;
    }
    case "[": SV.rate = Math.max(0, SV.rate - 1); v.playbackRate = SV.rates[SV.rate]; serveRender(); return;
    case "]": SV.rate = Math.min(SV.rates.length - 1, SV.rate + 1); v.playbackRate = SV.rates[SV.rate]; serveRender(); return;
    case "delete": case "backspace": {
      const t = v.currentTime;
      const j = SV.serves.findIndex((x) => Math.abs(x.t - t) <= 1.5);
      if (j >= 0) { const s = SV.serves.splice(j, 1)[0]; serveSave(`removed serve at ${fmt(s.t)}`); }
      return;
    }
    case "c": $("#sv-complete").checked = !$("#sv-complete").checked; serveSave(); return;
  }
  return false;
}

start();
