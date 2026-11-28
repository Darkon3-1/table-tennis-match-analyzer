// Resumable chunked upload: survives a dropped connection; re-selecting the same file continues it.
(function () {
  const form = document.getElementById('up');
  if (!form) return;
  const bar = document.getElementById('bar'), fill = bar.firstElementChild, msg = document.getElementById('msg');
  const say = (t, cls) => { msg.className = cls || 'muted'; msg.textContent = t; };
  // ball colour: defaults to the chosen player's last choice (data-ball on each player option)
  const pl = document.getElementById('player'), ballSel = document.getElementById('ball');
  const ballDefault = () => { const o = pl && pl.selectedOptions[0]; if (ballSel && o && o.dataset.ball) ballSel.value = o.dataset.ball; };
  if (pl) { pl.addEventListener('change', ballDefault); ballDefault(); }
  // match or training session: the drill focus is asked for training sessions only
  const drillbox = document.getElementById('drillbox');
  const kindChanged = () => {
    const tr = ((form.querySelector('input[name=kind]:checked') || {}).value || '').startsWith('training');
    if (drillbox) drillbox.classList.toggle('hidden', !tr);
    const h = document.getElementById('up-h'), eb = document.getElementById('up-eyebrow'), note = document.getElementById('up-tr');
    if (h) h.textContent = tr ? 'Upload a training session' : 'Upload a match';      // heading follows the choice
    if (eb) eb.textContent = tr ? 'New training session' : 'New match';
    if (note) note.classList.toggle('hidden', !tr);
  };
  form.querySelectorAll('input[name=kind]').forEach(r => r.addEventListener('change', kindChanged));
  kindChanged();                                   // a reload can keep "Training session" checked

  async function post(url, data) {
    const fd = new FormData();
    for (const [k, v] of Object.entries(data)) fd.append(k, v);
    const r = await fetch(url, { method: 'POST', body: fd });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    return r.json();
  }

  form.addEventListener('submit', async e => {
    e.preventDefault();
    const f = document.getElementById('file').files[0];
    if (!f) return;
    document.getElementById('go').disabled = true;
    bar.classList.remove('hidden');
    try {
      const s = await post('/api/uploads', { filename: f.name, size: f.size });
      let off = s.received;
      while (off < f.size) {
        const chunk = f.slice(off, Math.min(f.size, off + s.chunk));
        let r;
        for (let attempt = 0; attempt < 8; attempt++) {
          try {
            r = await fetch(`/api/uploads/${s.id}?offset=${off}`, { method: 'PUT', body: chunk });
            break;
          } catch (err) { say('Connection lost, retrying…', 'warn'); await new Promise(z => setTimeout(z, 2000 * (attempt + 1))); }
        }
        if (!r) throw new Error('upload stopped: no connection');
        const j = await r.json();
        if (r.status === 409 || r.ok) off = j.received; else throw new Error(j.detail || 'upload failed');
        fill.style.width = (100 * off / f.size).toFixed(1) + '%';
        bar.setAttribute('aria-valuenow', Math.round(100 * off / f.size));
        say(`${(off / 1048576).toFixed(0)} / ${(f.size / 1048576).toFixed(0)} MB`);
      }
      const done = await post(`/api/uploads/${s.id}/complete`, {
        title: document.getElementById('title').value, dry_run: document.getElementById('dry').checked ? 1 : 0,
        kind: (form.querySelector('input[name=kind]:checked') || {}).value || 'match',
        drill: (document.getElementById('drill') || {}).value || '',
        player_id: (document.getElementById('player') || {}).value || '',
        ball: (document.getElementById('ball') || {}).value || '' });
      location.href = done.url;
    } catch (err) {
      say('Upload paused: ' + err.message + '. Choose the same file again to continue.', 'warn');
      document.getElementById('go').disabled = false;
    }
  });
})();
