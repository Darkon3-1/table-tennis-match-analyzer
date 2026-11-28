"""Settings from environment variables (or web/.env, KEY=VALUE lines). Nothing secret is hard-coded."""
import os, secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = ROOT / ".env"
if ENV.exists():
    for line in ENV.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# Development login: only when the server listens on localhost. Replaced by Google OAuth (authlib) later.
DEV_LOGIN_ENV = os.environ.get("TT_DEV_LOGIN")   # resolved below, once Google sign-in settings are known
ADMIN_EMAIL = os.environ.get("TT_ADMIN_EMAIL", "admin@localhost")
SESSION_SECRET = os.environ.get("TT_SESSION_SECRET") or secrets.token_hex(32)   # set in .env to keep logins
if len(SESSION_SECRET) < 32 and os.environ.get("TT_TESTING") != "1":
    raise SystemExit("TT_SESSION_SECRET must be at least 32 characters (a weak secret allows forged logins)")
MAX_UPLOAD_BYTES = int(os.environ.get("TT_MAX_UPLOAD_GB", "8")) * 1024 ** 3
CHUNK_BYTES = 8 * 1024 ** 2
PIPELINE = ROOT / "pipeline"
DATA = Path(os.environ.get("TT_DATA", str(ROOT / "data")))   # TT_DATA lets tests use a scratch folder

# Google sign-in (create an OAuth client in Google Cloud Console; redirect URI = BASE_URL + /auth/google/callback)
GOOGLE_CLIENT_ID = os.environ.get("TT_GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.environ.get("TT_GOOGLE_CLIENT_SECRET", "")
BASE_URL = os.environ.get("TT_BASE_URL", "http://127.0.0.1:8765").rstrip("/")
GOOGLE_ENABLED = bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET)
# the dev login (this computer only) is off by default once Google sign-in is configured
DEV_LOGIN = (DEV_LOGIN_ENV or ("0" if GOOGLE_ENABLED else "1")) == "1"
PORT = int(os.environ.get("TT_PORT", "8765"))
# Stop-gap until Google sign-in is set up: these Tailscale accounts (comma-separated logins) may sign in as the admin
# through `tailscale serve`, which tells the app who is connecting. Empty = off.
TAILSCALE_ADMIN_LOGINS = {x.strip().lower() for x in os.environ.get("TT_TAILSCALE_ADMIN_LOGINS", "").split(",") if x.strip()}
from urllib.parse import urlparse as _up
# Host headers the app answers to (DNS-rebinding protection); TT_ALLOWED_HOSTS adds more (comma-separated)
ALLOWED_HOSTS = sorted({"127.0.0.1", "localhost", _up(BASE_URL).hostname or "127.0.0.1"} |
                       {h.strip() for h in os.environ.get("TT_ALLOWED_HOSTS", "").split(",") if h.strip()})
# origins allowed to send state-changing requests (CSRF protection)
ALLOWED_ORIGINS = sorted({f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}", BASE_URL.rstrip("/")} |
                         {o.strip().rstrip("/") for o in os.environ.get("TT_ALLOWED_ORIGINS", "").split(",") if o.strip()})
# encryption key for stored tokens/keys: kept OUTSIDE data/ so a copied backup of data/ can't be decrypted
KEY_FILE = Path(os.environ.get("TT_KEY_FILE", str(Path.home() / ".match_analyzer" / "secret.key")))
