# Running the app

## 1. Start it (this PC)

Easiest: from the `web\` folder run

```
pythonw run_app.py
```

It starts the web app and the worker with no console window, restarts either one if it stops, and keeps logs in
`web\logs`. To have it start every time you log in to Windows, open **People → This computer** and press
**Start automatically when I log in** (puts a small launcher in your Windows Startup folder; your user only, no admin rights).
The same card shows whether the app and the worker are running, and has **Stop the app**.

Manual alternative (two terminals, from `web\`):

```
python -m uvicorn app.main:app --host 127.0.0.1 --port 8765
python -m app.worker
```

Open http://127.0.0.1:8765 and choose **Continue as admin (this computer only)**. That development login
works only from this PC (any other address, or anything arriving through Tailscale Serve or a tunnel, is
refused). It is on by default only until Google sign-in is set up; after that it is off unless `TT_DEV_LOGIN=1`.

## 2. Reach it from your phone / your coach (Tailscale)

```
tailscale serve --bg 8765
```

This publishes the app inside your tailnet only, with HTTPS at `https://<this-pc>.<your-tailnet>.ts.net`
(`tailscale serve status` shows the exact address). Your coach gets in by you sharing this machine with
them from the Tailscale admin console (they install Tailscale and accept the share). Nothing is exposed to
the public internet. `tailscale serve reset` turns it off.

## 3. Google sign-in (needed for anyone other than you on this PC)

1. Google Cloud Console → create a project → **APIs & Services → OAuth consent screen**: External, app
   name "Match Analyzer", add your email as a test user (and your coach's) while the app is in testing.
2. **Credentials → Create credentials → OAuth client ID** → Web application.
   Authorised redirect URI: `https://<this-pc>.<your-tailnet>.ts.net/auth/google/callback`
3. Create `web\.env` (never shared, never committed) with:

```
TT_GOOGLE_CLIENT_ID=<client id>
TT_GOOGLE_CLIENT_SECRET=<client secret>
TT_BASE_URL=https://<this-pc>.<your-tailnet>.ts.net
TT_ADMIN_EMAIL=<your Google email>
TT_SESSION_SECRET=<a random string of at least 32 characters>
TT_DEV_LOGIN=0
```

Generate the secret with `python -c "import secrets; print(secrets.token_hex(32))"` (the app refuses to start
with a shorter one). The app only answers to `127.0.0.1`, `localhost` and the `TT_BASE_URL` host; add others
with `TT_ALLOWED_HOSTS` (and `TT_ALLOWED_ORIGINS` for form posts) if you ever use another address.

Stored API keys and ChatGPT sign-ins are encrypted with a key kept outside `data\`, in
`%USERPROFILE%\.match_analyzer\secret.key` (change with `TT_KEY_FILE`). Back it up together with `data\`:
without it the stored connections can't be read and have to be reconnected (nothing else is lost).

4. Restart the app. Sign in with Google; your email becomes admin. Invite others under **People**
   (player / coach / admin). Only invited emails can sign in; **Revoke** removes access immediately.

## 4. Connect your AI (ChatGPT plan)

On this PC, open http://127.0.0.1:8765/settings/ai (it must be 127.0.0.1, not the Tailscale address) and click
**Connect ChatGPT**. If you are signed in with Google on the Tailscale address, the AI page offers
**Get a link for this computer**: a one-time link (5 minutes) that signs you in on the PC itself. Sign in, allow plan usage, and you're back on the settings page; choose a model for each step
(e.g. a fast one for classification, a stronger one for judging and the report). Usage counts against your plan;
cap this app's weekly share at chatgpt.com → Settings → Usage. Others (coach, club) can paste an OpenAI API key
on their own AI page instead. **Disconnect** revokes the sign-in.

Once connected and a model is chosen for classify, judge and report, every new match runs the AI step
automatically after the measurements. Otherwise the match stops at *measured* with an **Analyse with AI**
button. A failed step shows its log and a **Retry** button.

**Monthly limit (optional):** on the AI page, under **Usage**, set **Monthly limit** in tokens (e.g. `500k`; empty =
no limit). Before each analysis the app estimates its tokens from your past analyses; if it would go over, the match
waits (*waiting: monthly limit*) and the match page offers **Run anyway this time** or **Change the limit**. It
carries on by itself when the limit is raised or a new month starts. Chats stop once the limit is reached.

## 5. Notifications (optional email)

The bell in the top bar shows unread notifications (report ready, a step failed, a match waiting for you or for the
monthly limit, coach feedback, a match shared with you). On **/notifications**, **Turn on browser notifications**
shows desktop/phone notifications while the app is open in a tab (browsers allow this only on
`http://127.0.0.1:8765` or the Tailscale `https://` address).

To get an email for each notification, add an SMTP account to `web\.env` and restart the app, then press **Email
me** on the notifications page (each person switches it on for themselves):

```
TT_SMTP_HOST=smtp.gmail.com
TT_SMTP_PORT=587
TT_SMTP_USER=you@gmail.com
TT_SMTP_PASSWORD=<an app password, not your normal password>
TT_SMTP_FROM=Match Analyzer <you@gmail.com>
TT_SMTP_TLS=starttls          # starttls (port 587, default) | ssl (port 465) | none
```

Emails are sent in the background; if sending fails the app carries on and logs only the error type (never the
password). Without these settings the **Email me** button is disabled and the page says what to add.

## Data

Everything is stored in `web\data\` (database, uploaded videos read-only, analysis files). Back that folder
up; delete a match there to remove it completely.
