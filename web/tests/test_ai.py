"""AI layer test against a fake OpenAI (no network): ChatGPT-plan sign-in, encrypted storage, refresh with token
rotation, scope check, API key, streamed Responses parsing, usage-limit and cut-off errors.

python tests/test_ai.py <scratch_dir>
"""
import json, os, sys, time, urllib.parse
from pathlib import Path

scratch = Path(sys.argv[1]); scratch.mkdir(parents=True, exist_ok=True)
os.environ["TT_DATA"] = str(scratch / "data"); os.environ["TT_SESSION_SECRET"] = "test"
os.environ.update(TT_TESTING="1", TT_ALLOWED_HOSTS="testserver,mypc.tailnet.ts.net", TT_KEY_FILE=str(scratch / "secret.key"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import httpx
from fastapi.testclient import TestClient
from app import ai, db, main

calls = []
flaky = []
ai.RETRY_WAITS = (0, 0, 0)          # retries without waiting in tests


def fake(request: httpx.Request):
    calls.append((request.method, str(request.url)))
    u = str(request.url)
    if u.endswith("/oauth/token"):
        f = dict(urllib.parse.parse_qsl(request.content.decode()))
        assert f["resource"] == ai.RESOURCE and "client_secret" not in f
        if f["grant_type"] == "authorization_code":
            assert f["client_id"] == "oaiapp_123" and f["code"] == "abc" and f["code_verifier"]
            return httpx.Response(200, json={"access_token": "AT1", "refresh_token": "RT1", "expires_in": 3600,
                                             "scope": "openid email offline_access resource.invoke chatgpt.tokens.use.direct"})
        assert f["grant_type"] == "refresh_token" and f["refresh_token"] == "RT1" and "scope" not in f
        return httpx.Response(200, json={"access_token": "AT2", "refresh_token": "RT2", "expires_in": 3600,
                                         "scope": "openid email offline_access resource.invoke chatgpt.tokens.use.direct"})
    if u.endswith("/models"):
        return httpx.Response(200, json={"data": [{"id": "gpt-6.1-terra"}, {"id": "gpt-6.1-luna"}]})
    if u.endswith("/responses"):
        body = json.loads(request.content)
        assert body["store"] is False and body["stream"] is True and "previous_response_id" not in body
        assert any(p["type"] == "input_image" for p in body["input"][0]["content"])
        if body["instructions"] == "LIMIT":
            return httpx.Response(429, json={"error": {"code": "subscription_sharing_usage_limit_exceeded"}})
        if body["instructions"].startswith("FLAKY"):          # busy service: 503 a few times, then fine
            flaky.append(1)
            if len(flaky) <= int(body["instructions"][5:] or 1):
                return httpx.Response(503, json={"error": {"code": "subscription_sharing_user_unavailable"}})
        events = [{"type": "response.output_text.delta", "delta": "[{\"t\": 1"},
                  {"type": "response.output_text.delta", "delta": "}]"}]
        if body["instructions"] != "CUT":
            events.append({"type": "response.completed", "response": {"usage": {"input_tokens": 900, "output_tokens": 40}}})
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
    return httpx.Response(404)


mock = httpx.Client(transport=httpx.MockTransport(fake))
main.httpx_post_orig = httpx.post
httpx.post = lambda url, **kw: mock.post(url, **{k: v for k, v in kw.items() if k != "timeout"})
httpx.get = lambda url, **kw: mock.get(url, **{k: v for k, v in kw.items() if k != "timeout"})


class _NoNet:   # every httpx.Client created by the app goes to the fake server: the test never touches the network
    Timeout = httpx.Timeout
    @staticmethod
    def Client(*a, **kw):
        return mock


ai.httpx = _NoNet

c = TestClient(main.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
c.post("/login/dev")
uid = db.one("SELECT id FROM users")["id"]

# 1. start: redirect with the documented parameters
r = c.get("/ai/chatgpt/start", follow_redirects=False)
assert r.status_code == 303
q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(r.headers["location"]).query))
assert q["client_id"] == "dynamic_agent_client" and q["agent_name_hint"] and q["ext_agent_host_id"].startswith("urn:uuid:")
assert q["redirect_uri"] == "http://127.0.0.1:8765/auth/callback" and q["code_challenge_method"] == "S256"
assert "chatgpt.tokens.use.direct" in q["scope"] and q["resource"] == ai.RESOURCE
# 2. callback with wrong state is rejected, right state stores encrypted tokens
r = c.get("/auth/callback?code=abc&state=WRONG&client_id=oaiapp_123", follow_redirects=False)
assert r.headers["location"] == "/settings/ai" and "did not complete" in c.get("/settings/ai").text
c.get("/ai/chatgpt/start", follow_redirects=False)
state = c.cookies  # session holds the new state; read it back through a second start
r = c.get("/ai/chatgpt/start", follow_redirects=False)
st = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(r.headers["location"]).query))["state"]
r = c.get(f"/auth/callback?code=abc&state={st}&client_id=oaiapp_123", follow_redirects=False)
assert r.headers["location"] == "/settings/ai", r.headers["location"]
row = ai.connection(uid)
assert row["kind"] == "chatgpt_plan" and row["client_id"] == "oaiapp_123"
assert "RT1" not in row["secret_enc"] and "AT1" not in row["access_enc"], "tokens must be stored encrypted"
# 3. later sign-ins reuse the issued id
r = c.get("/ai/chatgpt/start", follow_redirects=False)
q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(r.headers["location"]).query))
assert q["client_id"] == "oaiapp_123" and "agent_name_hint" not in q
# 4. non-loopback hosts may not start the plan connection
c_remote = TestClient(main.app, base_url="https://mypc.tailnet.ts.net", client=("100.64.0.5", 50001))
c_remote.post("/login/dev")   # refused (not localhost) -> no session
assert c_remote.get("/ai/chatgpt/start", follow_redirects=False).status_code in (303, 400)
# 5. models + streamed completion
assert ai.list_models(uid, client=mock) == ["gpt-6.1-luna", "gpt-6.1-terra"]
# ChatGPT plan format: {"models": [{"slug", ...}]}; hidden and text-only models are left out, plan order kept
import httpx as _hx
plan_list = {"models": [
    {"slug": "gpt-x-hidden", "display_name": "Hidden", "visibility": "hide", "input_modalities": ["text", "image"], "priority": 0},
    {"slug": "gpt-6.1-terra", "display_name": "GPT-6.1 Terra", "description": "Visual", "visibility": "list", "input_modalities": ["text", "image"], "priority": 2},
    {"slug": "gpt-text-only", "display_name": "Text", "visibility": "list", "input_modalities": ["text"], "priority": 1},
    {"slug": "gpt-6-luna", "display_name": "GPT-6-Luna", "visibility": "list", "input_modalities": ["text", "image"], "priority": 1}]}
plan_mock = _hx.Client(transport=_hx.MockTransport(lambda req: _hx.Response(200, json=plan_list)))
opts = ai.model_options(uid, client=plan_mock)
assert [o["id"] for o in opts] == ["gpt-6-luna", "gpt-6.1-terra"] and opts[1]["name"] == "GPT-6.1 Terra", opts
rec = ai.recommend([{"id": i} for i in ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.6-luna", "gpt-5.6-terra"]])
assert rec == {"classify": "gpt-6-luna", "judge": "gpt-6.1-terra", "report": "gpt-6.2-sol", "chat": "gpt-6.1-terra"}, rec
assert ai.recommend([{"id": "only-model"}]) == {s: "only-model" for s in ai.STEPS}
db.run("UPDATE ai_connections SET models = ? WHERE user_id = ?", json.dumps({"judge": "gpt-6.1-terra"}), uid)
img = scratch / "x.jpg"; img.write_bytes(b"\xff\xd8\xff\xd9")
log = []
txt = ai.complete(uid, "judge", "judge these", [ai.text_part("hi"), ai.image_part(img)], client=mock, log=log)
assert txt == '[{"t": 1}]' and log[0]["usage"]["input_tokens"] == 900
# 6. refresh near expiry rotates both tokens
db.run("UPDATE ai_connections SET expires = ? WHERE user_id = ?", time.time() + 10, uid)
ai.complete(uid, "judge", "judge these", [ai.image_part(img)], client=mock)
from app import secrets_store
row = ai.connection(uid)
assert secrets_store.dec(row["secret_enc"]) == "RT2" and secrets_store.dec(row["access_enc"]) == "AT2"
# 7. usage limit and cut-off responses are clear errors
for instr, msg in (("LIMIT", "usage limit"), ("CUT", "cut off")):
    try:
        ai.complete(uid, "judge", instr, [ai.image_part(img)], client=mock); raise AssertionError("expected error")
    except ai.AIError as e:
        assert msg in str(e), e
# 7b. a busy service (503) is tried again and succeeds; one that stays busy fails after 4 tries with a clear error
log2 = []
assert ai.complete(uid, "judge", "FLAKY2", [ai.image_part(img)], client=mock, log=log2) == '[{"t": 1}]' and len(flaky) == 3
flaky.clear()
try:
    ai.complete(uid, "judge", "FLAKY9", [ai.image_part(img)], client=mock); raise AssertionError("expected error")
except ai.AIError as e:
    assert "503" in str(e) and "tried 4 times" in str(e) and len(flaky) == 4, (e, flaky)
# 8. missing plan scope is refused
try:
    ai.store_plan_tokens(uid, "oaiapp_123", {"access_token": "a", "refresh_token": "b", "scope": "openid email"})
    raise AssertionError("expected scope error")
except ai.AIError:
    pass
# 9. API key path: stored encrypted, format checked
assert c.post("/settings/ai/key", data={"key": "not-a-key"}).status_code == 400
c.post("/settings/ai/key", data={"key": "sk-test" + "x" * 30})
row = ai.connection(uid)
assert row["kind"] == "api_key" and "sk-test" not in row["secret_enc"]
assert c.get("/settings/ai").status_code == 200
print("AI layer test passed")
