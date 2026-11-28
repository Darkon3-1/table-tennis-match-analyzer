// Compare strokes (compare_strokes.html): two clips in step. Play / pause / frame step / speed / scrub act on both;
// the left clip leads and the right one is pulled back into step whenever they drift apart.
(function () {
  const A = document.getElementById('cs-a'), B = document.getElementById('cs-b');
  if (!A || !B) return;
  const both = [A, B], FRAME = 1 / 30, CONTACT = 1.2;
  const play = document.getElementById('cs-play'), rate = document.getElementById('cs-rate');
  const scrub = document.getElementById('cs-scrub'), clock = document.getElementById('cs-clock');
  const status = document.getElementById('cs-status');
  let playing = false;
  const dur = () => Math.min(A.duration || 2, B.duration || 2);

  both.forEach(v => {
    const msg = v.parentElement.querySelector('.cs-msg');
    v.addEventListener('waiting', () => msg.classList.remove('hidden'));
    v.addEventListener('canplay', () => msg.classList.add('hidden'));
    v.addEventListener('error', () => { msg.textContent = 'This clip could not be loaded (the video may have been deleted).'; msg.classList.remove('hidden'); });
    v.addEventListener('loadedmetadata', () => { scrub.max = dur().toFixed(2); });
    v.addEventListener('ended', () => { if (playing) stop(); });
  });
  msgOnLoad();
  function msgOnLoad() { both.forEach(v => { if (v.readyState < 2) v.parentElement.querySelector('.cs-msg').classList.remove('hidden'); }); }

  function setRate() { both.forEach(v => { v.defaultPlaybackRate = +rate.value; v.playbackRate = +rate.value; }); }
  function seek(t) {
    t = Math.max(0, Math.min(dur() - 0.01, t));
    both.forEach(v => { v.currentTime = t; });
    show(t);
  }
  function show(t) { scrub.value = t.toFixed(2); clock.textContent = t.toFixed(2) + ' s' + (Math.abs(t - CONTACT) < 0.04 ? ' · contact' : ''); }
  function stop() {
    playing = false; both.forEach(v => v.pause());
    play.textContent = '▶ Play'; play.setAttribute('aria-label', 'Play both');
  }
  async function start() {
    if (A.currentTime >= dur() - 0.05) seek(0);
    B.currentTime = A.currentTime; setRate();
    playing = true; play.textContent = '❚❚ Pause'; play.setAttribute('aria-label', 'Pause both');
    try { await Promise.all(both.map(v => v.play())); }
    catch (e) { stop(); status.textContent = 'The clips could not start: press Play again.'; return; }
    requestAnimationFrame(tick);
  }
  function tick() {
    if (!playing) return;
    if (Math.abs(A.currentTime - B.currentTime) > 0.06) B.currentTime = A.currentTime;   // pull back into step
    show(A.currentTime);
    requestAnimationFrame(tick);
  }
  const step = d => { stop(); seek(A.currentTime + d); };

  play.onclick = () => (playing ? stop() : start());
  document.getElementById('cs-back').onclick = () => step(-FRAME);
  document.getElementById('cs-fwd').onclick = () => step(FRAME);
  document.getElementById('cs-contact').onclick = () => { stop(); seek(CONTACT); };
  document.getElementById('cs-restart').onclick = () => { stop(); seek(0); };
  rate.onchange = setRate;
  scrub.oninput = () => { stop(); seek(+scrub.value); };
  setRate();
  document.addEventListener('keydown', e => {
    if (e.target.closest('input, select, textarea, button')) return;
    if (e.key === ' ') { e.preventDefault(); playing ? stop() : start(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-FRAME); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); step(FRAME); }
  });

  // picker: a new match clears its stroke (the server suggests one); a new stroke shows at once
  const form = document.getElementById('cs-form');
  if (form) {
    form.querySelectorAll('select[data-clears]').forEach(s => s.addEventListener('change', () => {
      const t = document.getElementById(s.dataset.clears); t.innerHTML = ''; t.disabled = true; form.submit();
    }));
    form.querySelectorAll('select[name=ta], select[name=tb], input[name=all]').forEach(s => s.addEventListener('change', () => form.submit()));
  }
})();
