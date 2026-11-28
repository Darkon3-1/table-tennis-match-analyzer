"""AI provider layer: OpenAI Responses API (streaming) with either a ChatGPT-plan token (Sign in with ChatGPT,
token sharing) or an API key. Requests always use store=false and stream=true (required for plan usage).

Use: text = complete(user_id, "judge", instructions, [text_part(...), image_part(path)])
"""
import base64, json, threading, time
from pathlib import Path

import httpx
from httpx import TransportError as _TransportError   # kept even when tests swap the httpx module

from . import db, secrets_store

API = "https://api.openai.com/v1"
AUTH = "https://auth.openai.com/api/accounts"
RESOURCE = "https://api.openai.com/v1"
STEPS = ("classify", "judge", "report", "chat")
DEFAULT_MODELS = {}          # filled from /v1/models when the user connects; user picks per step
_refresh_lock = threading.Lock()


class AIError(Exception):
    pass


def text_part(text):
    return {"type": "input_text", "text": text}


def image_part(path):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return {"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}"}


# ---------------------------------------------------------------- credentials
def connection(user_id):
    return db.one("SELECT * FROM ai_connections WHERE user_id = ?", user_id)


def _bearer(user_id, client=None):
    c = connection(user_id)
    if not c:
        raise AIError("no AI provider connected")
    if c["kind"] == "api_key":
        return secrets_store.dec(c["secret_enc"])
    # ChatGPT plan: refresh a few minutes before expiry; one refresh at a time (tokens rotate)
    if c["expires"] - time.time() > 300:
        return secrets_store.dec(c["access_enc"])
    with _refresh_lock, _file_lock(user_id):   # tokens rotate: one refresh at a time across web app and worker
        c = connection(user_id)
        if c["expires"] - time.time() > 300:
            return secrets_store.dec(c["access_enc"])
        http = client or httpx.Client(timeout=30)
        r = http.post(f"{AUTH}/oauth/token", data={
            "grant_type": "refresh_token", "client_id": c["client_id"],
            "refresh_token": secrets_store.dec(c["secret_enc"]), "resource": RESOURCE})
        if r.status_code != 200:
            raise AIError("ChatGPT sign-in expired: connect again on the AI settings page")
        store_plan_tokens(user_id, c["client_id"], r.json(), prev=c)
        return r.json()["access_token"]


class _file_lock:
    """Exclusive lock file per user (works across processes on Windows and elsewhere)."""
    def __init__(self, user_id):
        from . import config
        self.path = config.DATA / f"refresh_{int(user_id)}.lock"

    def __enter__(self):
        import os
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + 30
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.time() - self.path.stat().st_mtime > 60:      # stale lock from a crashed process
                    self.path.unlink(missing_ok=True); continue
                if time.time() > deadline:
                    raise AIError("another process is refreshing the ChatGPT sign-in; try again")
                time.sleep(0.2)

    def __exit__(self, *a):
        import os
        os.close(self.fd); self.path.unlink(missing_ok=True)


def store_plan_tokens(user_id, client_id, tok, prev=None):
    # a refresh response may omit an unchanged scope or (rarely) the refresh token: keep the previous ones
    scopes = tok.get("scope") or (prev["scopes"] if prev else "")
    if prev and not tok.get("refresh_token"):
        tok = dict(tok, refresh_token=secrets_store.dec(prev["secret_enc"]))
    if "chatgpt.tokens.use.direct" not in (scopes or "").split():
        raise AIError("ChatGPT did not grant plan usage for this app (scope chatgpt.tokens.use.direct missing)")
    db.run("""INSERT INTO ai_connections (user_id, kind, client_id, secret_enc, access_enc, expires, scopes, created)
              VALUES (?, 'chatgpt_plan', ?, ?, ?, ?, ?, ?)
              ON CONFLICT(user_id) DO UPDATE SET kind = 'chatgpt_plan', client_id = excluded.client_id,
                secret_enc = excluded.secret_enc, access_enc = excluded.access_enc, expires = excluded.expires,
                scopes = excluded.scopes""",
           user_id, client_id, secrets_store.enc(tok["refresh_token"]), secrets_store.enc(tok["access_token"]),
           time.time() + int(tok.get("expires_in", 3600)), scopes, time.time())


def store_api_key(user_id, key):
    db.run("""INSERT INTO ai_connections (user_id, kind, secret_enc, expires, created) VALUES (?, 'api_key', ?, 0, ?)
              ON CONFLICT(user_id) DO UPDATE SET kind = 'api_key', client_id = NULL, secret_enc = excluded.secret_enc,
                access_enc = NULL, expires = 0, scopes = NULL""", user_id, secrets_store.enc(key), time.time())


# ---------------------------------------------------------------- inference
def model_options(user_id, client=None):
    """Models the user can pick: [{"id", "name", "desc"}]. Two response shapes exist:
    - API key: {"data": [{"id": ...}]} (no metadata; all listed, sorted by id)
    - ChatGPT plan: {"models": [{"slug", "display_name", "description", "visibility", "input_modalities", ...}]};
      only models the plan lists (visibility != "hide") that take images (every analysis step sends frames),
      in the plan's own priority order."""
    http = client or httpx.Client(timeout=30)
    r = http.get(f"{API}/models", headers={"Authorization": f"Bearer {_bearer(user_id, http)}"})
    if r.status_code != 200:
        raise AIError(f"model list failed ({r.status_code})")
    j = r.json()
    if isinstance(j, dict) and isinstance(j.get("models"), list):
        ms = [m for m in j["models"] if isinstance(m, dict) and m.get("slug") and m.get("visibility") != "hide"
              and "image" in (m.get("input_modalities") or ["image"])]
        ms.sort(key=lambda m: m.get("priority") if isinstance(m.get("priority"), (int, float)) else 1e9)
        return [{"id": m["slug"], "name": m.get("display_name") or m["slug"], "desc": m.get("description") or ""} for m in ms]
    return [{"id": i, "name": i, "desc": ""} for i in sorted(m["id"] for m in (j.get("data") or []) if m.get("id"))]


# What each step needs, and which model family suits it (OpenAI tiers: Luna fast, Terra visual/balanced, Sol general,
# Astra most capable). The newest model of the family is recommended; the user can pick anything.
STEP_INFO = {
    "classify": ("Classify strokes", "Runs on many small pictures: a fast model is enough.", ("luna", "terra", "sol")),
    "judge": ("Judge against the rules", "Looks closely at your body position in each picture: needs good vision.",
              ("terra", "astra", "sol")),
    "report": ("Report and summary", "Writes the report from the findings (text only): a strong general model.",
               ("sol", "astra", "terra")),
    "chat": ("Chat about an issue", "Answers your questions with the pictures in view.", ("terra", "sol", "astra")),
}


def _version(model_id):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)", model_id)
    return float(m.group(1)) if m else 0.0


def recommend(options):
    """{step: model id}: the newest model of the step's preferred family that the account offers."""
    ids = [o["id"] for o in options]
    out = {}
    for step, (_, _, families) in STEP_INFO.items():
        for fam in families:
            cands = [i for i in ids if fam in i.lower()]
            if cands:
                out[step] = max(cands, key=_version)
                break
        else:
            if ids:
                out[step] = ids[0]
    return out


def list_models(user_id, client=None):
    return [o["id"] for o in model_options(user_id, client)]


def model_for(user_id, step):
    c = connection(user_id)
    models = json.loads(c["models"] or "{}") if c and c.get("models") else {}
    if not models.get(step):
        raise AIError(f"choose a model for '{step}' on the AI settings page")
    return models[step]


def record_usage(user_id, match_id, step, model, usage, created=None):
    """One row per AI call (the Usage section on the AI page and each match's usage read these)."""
    u = usage or {}
    db.run("""INSERT INTO ai_usage (user_id, match_id, step, model, input_tokens, cached_tokens, output_tokens,
              reasoning_tokens, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
           user_id, match_id, step, model, int(u.get("input_tokens") or 0),
           int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0), int(u.get("output_tokens") or 0),
           int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0), created or time.time())


class TransientAIError(AIError):
    """A failure worth trying again: server busy/unavailable (5xx, 429 other than the plan limit), a dropped or cut-off
    connection. Nov 2026 test: one 503 'subscription_sharing_user_unavailable' failed a whole match's AI step."""


RETRY_WAITS = (5, 20, 60)              # seconds before the 2nd, 3rd and 4th try; tests set this to (0, 0, 0)


def complete(user_id, step, instructions, parts, client=None, log=None, history=None, match_id=None):
    """One streamed Responses API call (tried again on a transient failure); returns the output text.
    Records token usage if reported. history: earlier turns [{"role": "user"|"assistant", "content": str or parts}]
    (sent in full every time: previous_response_id is not allowed with plan usage)."""
    for attempt, wait in enumerate(list(RETRY_WAITS) + [None]):
        try:
            return _complete_once(user_id, step, instructions, parts, client, log, history, match_id)
        except (TransientAIError, _TransportError) as e:
            if wait is None:
                raise AIError(f"{e} (tried {attempt + 1} times)") from e
            print(f"(AI call failed: {e}; trying again in {wait} s)", flush=True)
            time.sleep(wait)


def _complete_once(user_id, step, instructions, parts, client=None, log=None, history=None, match_id=None):
    http = client or httpx.Client(timeout=httpx.Timeout(300, connect=30))
    msgs = []
    for h in history or []:
        c = h["content"]
        if isinstance(c, str):
            c = [{"type": "output_text" if h["role"] == "assistant" else "input_text", "text": c}]
        msgs.append({"role": h["role"], "content": c})
    model = model_for(user_id, step)
    body = {"model": model, "instructions": instructions,
            "input": msgs + [{"role": "user", "content": parts}], "store": False, "stream": True}
    out, usage, completed = [], None, False
    with http.stream("POST", f"{API}/responses", json=body,
                     headers={"Authorization": f"Bearer {_bearer(user_id, http)}"}) as r:
        if r.status_code != 200:
            r.read()
            try:
                code = r.json().get("error", {}).get("code") or r.json().get("error", {}).get("type")
            except Exception:
                code = None
            if code in ("subscription_sharing_usage_limit_exceeded", "subscription_sharing_usage_unavailable"):
                raise AIError("ChatGPT plan usage limit reached for this app; it resets later")
            err = TransientAIError if r.status_code == 429 or r.status_code >= 500 else AIError
            raise err(f"AI request failed ({r.status_code}{', ' + code if code else ''})")
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            t = ev.get("type")
            if t == "response.output_text.delta":
                out.append(ev.get("delta", ""))
            elif t == "response.completed":
                completed = True
                usage = (ev.get("response") or {}).get("usage")
            elif t in ("response.failed", "error"):
                err = ev.get("error") or (ev.get("response") or {}).get("error") or {}
                kind = TransientAIError if str(err.get("code") or err.get("type") or "") in (
                    "server_error", "rate_limit_exceeded", "server_is_overloaded", "timeout") else AIError
                raise kind("AI request failed: " + json.dumps(err)[:200])
    if not completed:
        raise TransientAIError("AI response was cut off before completing")
    if log is not None:
        log.append({"step": step, "usage": usage})
    try:
        record_usage(user_id, match_id, step, model, usage)
    except Exception:
        pass                           # bookkeeping must never fail a finished AI call
    return "".join(out)
