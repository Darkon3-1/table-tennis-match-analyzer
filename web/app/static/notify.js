// Bell in the top bar: polls the unread count every 30 s while any page of the app is open, and shows a browser
// notification for new items if the user turned them on (Notifications page). Several open tabs show each item
// once (same tag; the newest id seen is shared through localStorage).
(function () {
  const bell = document.getElementById('bell');
  if (!bell) return;
  const count = bell.querySelector('.count');
  const LAST = 'tt-notify-last-' + bell.dataset.uid, ON = 'tt-notify-browser';
  const get = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
  const put = (k, v) => { try { localStorage.setItem(k, v); } catch (e) {} };
  const canShow = () => 'Notification' in window && window.isSecureContext && Notification.permission === 'granted' && get(ON) === '1';

  function setCount(n) {
    count.textContent = n > 99 ? '99+' : n ? String(n) : '';
    count.classList.toggle('hidden', !n);
    bell.setAttribute('aria-label', n ? `Notifications, ${n} unread` : 'Notifications');
  }

  async function poll() {
    try {
      const stored = get(LAST), seen = parseInt(stored || '0', 10) || 0;
      const r = await fetch('/api/notifications/unread?after=' + seen, { headers: { accept: 'application/json' }, cache: 'no-store' });
      if (!r.ok) return;
      const d = await r.json();
      setCount(d.unread);
      if (d.last > seen || stored === null) {
        put(LAST, String(d.last));
        if (stored !== null && canShow()) {             // the first visit only remembers where we are (no flood of old items)
          d.items.slice().reverse().forEach(it => {
            const n = new Notification('Match Analyzer', { body: it.text, tag: 'tt-' + it.id });
            n.onclick = () => { window.focus(); location.href = '/notifications/' + it.id + '/open'; n.close(); };
          });
        }
      }
    } catch (e) { /* offline or signed out: try again later */ }
  }
  poll();
  setInterval(poll, 30000);
})();
