"""Eliciting a prior through other LLM backends: the forms an `ask` function may return, the retry rules, and the
client for services with the OpenAI chat-completions format (tested against a local stand-in server; no outside
service is called)."""
import json
import random
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import kafs
from kafs import prior

NAMES = ["age", "albumin", "bilirubin", "creatinine", "glucose", "lactate", "platelets", "sodium", "urea", "wbc"]
KW = dict(kind="tabular", task="classification", domain="patients", group1="cases", group0="controls")
PROMPT = "Features: " + ", ".join(NAMES)


def _score(name):
    return 5 + 7 * NAMES.index(name)                      # 10 distinct scores, the same in every repeat


def _reply(prompt, drop=0):
    """What a well-behaved LLM returns: one JSON object over the names listed in the prompt (in their order);
    `drop` leaves out that many names."""
    listed = prompt.split("Features: ")[1].split(", ")
    assert sorted(listed) == sorted(NAMES)
    return json.dumps({n: _score(n) for n in listed[drop:]})


def _order(key, k):
    order = list(NAMES)
    random.Random(f"g15|{key}|{k}").shuffle(order)
    return order


EXPECTED = {n: float(_score(n)) for n in NAMES}


# ---------------------------------------------------------------- what `ask` may return

def test_ask_returns_the_reply_text():
    rec = kafs.elicit(NAMES, key="t", ask=lambda system, prompt: _reply(prompt), **KW)
    assert rec["mean"] == EXPECTED and rec["model_ids"] == [] and rec["missing_per_rep"] == [0, 0, 0]
    assert kafs.prior_vector(rec, NAMES).tolist() == [EXPECTED[n] for n in NAMES]


def test_ask_text_inside_prose_and_code_fences():
    def ask(system, prompt):
        return "Here are the scores:\n```json\n" + _reply(prompt) + "\n```\nDone."
    assert kafs.elicit(NAMES, key="t", ask=ask, **KW)["mean"] == EXPECTED


def test_ask_text_after_a_reasoning_block():
    def ask(system, prompt):
        return "<think>weigh {age} against {urea} ...</think>\n" + _reply(prompt)
    assert kafs.elicit(NAMES, key="t", ask=ask, **KW)["mean"] == EXPECTED


def test_ask_returns_text_and_model_name():
    rec = kafs.elicit(NAMES, key="t", ask=lambda system, prompt: (_reply(prompt), "model-a"), **KW)
    assert rec["mean"] == EXPECTED and rec["model_ids"] == ["model-a"]


def test_ask_returns_cli_output():
    def ask(system, prompt):
        return json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": _reply(prompt),
                           "modelUsage": {"model-b": {}}})
    rec = kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert rec["mean"] == EXPECTED and rec["model_ids"] == ["model-b"]


def test_plain_text_and_cli_output_are_read_by_the_same_rule():
    text = '{"AGE": 10, "albumin": 20.5, "glucose": 101, "lactate": "high", "other": 3}'
    want = {"age": 10.0, "albumin": 20.5}                 # case-insensitive names; out-of-range and non-numbers dropped
    assert prior.parse_reply(text, NAMES) == want
    assert prior.parse_cli(json.dumps({"subtype": "success", "result": text}), NAMES)[0] == want
    assert prior.parse_answer(text, NAMES) == (want, [])
    assert prior.parse_answer((text, "m"), NAMES) == (want, ["m"])


def test_features_named_like_the_cli_fields_are_not_mistaken_for_cli_output():
    names = ["type", "subtype", "is_error", "result", "modelUsage"]
    text = json.dumps({n: 10 * (i + 1) for i, n in enumerate(names)})
    assert prior.parse_answer(text, names) == ({n: 10.0 * (i + 1) for i, n in enumerate(names)}, [])
    # a score written as text is dropped, as in parse_cli; the reply is still read as a plain reply
    assert prior.parse_answer('{"subtype": "85", "type": 20}', names) == ({"type": 20.0}, [])


def test_cli_error_output_and_wrong_types_are_refused():
    with pytest.raises(ValueError):
        prior.parse_answer(json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True}), NAMES)
    with pytest.raises(TypeError):
        prior.parse_answer({"age": 10}, NAMES)
    with pytest.raises(TypeError):
        prior.parse_answer(("a", "b", "c"), NAMES)


# ---------------------------------------------------------------- the retry rules of elicit

def test_default_backend_is_read_as_cli_output_only(monkeypatch):
    calls = []

    def fake_cli(system, prompt):
        calls.append(prompt)
        return _reply(prompt)                             # plain text: not what the CLI prints
    monkeypatch.setattr(prior, "claude_cli", fake_cli)
    with pytest.raises(RuntimeError, match="fewer than 2 valid replies"):
        kafs.elicit(NAMES, key="t", **KW)
    assert len(calls) == 9                                # 3 repeats x 3 tries, as before


def test_a_failed_call_is_retried():
    calls = []

    def ask(system, prompt):
        calls.append(prompt)
        if len(calls) in (1, 2):
            raise ConnectionError("temporary")
        return _reply(prompt)
    rec = kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert rec["mean"] == EXPECTED and len(calls) == 5 and rec["missing_per_rep"] == [0, 0, 0]
    assert calls[0] == calls[1] == calls[2] == prior.build_prompt(_order("t", 0), **KW)[1]


def test_the_most_complete_incomplete_reply_is_not_enough():
    def ask(system, prompt):                              # every reply misses 3 of the 10 names (more than 2%)
        return _reply(prompt, drop=3)
    with pytest.raises(RuntimeError, match="fewer than 2 valid replies .*a reply scored 7 of the 10 names"):
        kafs.elicit(NAMES, key="t", ask=ask, **KW)


def test_failure_message_names_the_last_problem_and_stays_short():
    def ask(system, prompt):
        raise ConnectionError("no route to the service " + "x" * 5000)
    with pytest.raises(RuntimeError, match="fewer than 2 valid replies .*ConnectionError: no route") as err:
        kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert len(str(err.value)) < 400


# ---------------------------------------------------------------- openai_api against a local stand-in server

class _Handler(BaseHTTPRequestHandler):
    """Answers by the "model" of the request: a normal reply, or one of the faults below."""

    def do_POST(self):  # noqa: N802  (the name the base class calls)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers.get("Authorization")
        self.server.seen.append({"method": "POST", "path": self.path, "auth": auth,
                                 "ctype": self.headers.get("Content-Type"), "body": body})
        mode, code, head, raw = body.get("model"), 200, {}, None
        message = {"role": "assistant", "content": _reply(body["messages"][1]["content"])}
        out = {"model": "served-model", "choices": [{"message": message, "finish_reason": "stop"}]}
        if auth == "Bearer wrong":
            out, code = {"error": {"message": "invalid key"}}, 401
        elif mode == "echo":
            out, code = {"error": {"message": f"bad credentials: {auth}"}}, 403
        elif mode == "echo-long":                         # the key lies across the 300th character of the body
            out, code = {"error": {"message": "x" * 250 + str(auth) + "y" * 100}}, 403
        elif mode == "echo-escaped":                      # "/" written as "\/", as some JSON encoders do
            raw, code = ('{"error": "' + str(auth).replace("/", "\\/") + '"}').encode(), 403
        elif mode == "echo-quoted":
            out, code = {"error": urllib.parse.quote(str(auth), safe="")}, 403
        elif mode == "echo-finish":
            message["content"] = None
            out["choices"][0]["finish_reason"] = auth
        elif mode == "echo-model":
            out["model"] = auth
        elif mode == "redirect":
            code, head, out = 302, {"Location": self.server.other + "/v1/chat/completions"}, {}
        elif mode == "null":
            message["content"] = None
        elif mode == "parts":
            message["content"] = [{"type": "text", "text": message["content"]}, {"type": "other", "x": 1}]
        elif mode == "length":
            out["choices"][0]["finish_reason"] = "length"
        elif mode == "empty":
            out["choices"] = []
        elif mode == "html":
            raw = b"<html>gateway</html>"
        data = raw if raw is not None else json.dumps(out).encode()
        self.send_response(code)
        for k, v in head.items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self.server.seen.append({"method": "GET", "path": self.path, "auth": self.headers.get("Authorization")})
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


def _serve():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    srv.seen, srv.other = [], ""
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def server(monkeypatch):
    for v in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY",
              "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    (srv, th, root), (srv2, th2, root2) = _serve(), _serve()
    srv.other, srv.second = root2, srv2
    yield srv, root + "/v1"
    for s, t in ((srv, th), (srv2, th2)):
        s.shutdown()
        s.server_close()
        t.join(timeout=5)


def test_openai_api_request_and_reply(server):
    srv, base = server
    ask = kafs.openai_api("my-model", base_url=base + "/", api_key="secret", timeout=20, temperature=0)
    rec = kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert rec["mean"] == EXPECTED and rec["model_ids"] == ["served-model"]
    assert "secret" not in json.dumps(rec)
    assert len(srv.seen) == 3                             # one call per repeat, no retry
    for k, call in enumerate(srv.seen):
        assert call["path"] == "/v1/chat/completions" and call["auth"] == "Bearer secret"
        assert call["ctype"] == "application/json"
        b = call["body"]
        assert b["model"] == "my-model" and b["temperature"] == 0 and set(b) == {"model", "messages", "temperature"}
        system, prompt = prior.build_prompt(_order("t", k), **KW)
        assert b["messages"] == [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def test_openai_api_key_and_url_from_the_environment(server, monkeypatch):
    srv, base = server
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    text, model = kafs.openai_api("m")("sys", PROMPT)
    assert json.loads(text) == {n: _score(n) for n in NAMES} and model == "served-model"
    assert srv.seen[-1]["auth"] == "Bearer from-env" and srv.seen[-1]["path"] == "/v1/chat/completions"
    monkeypatch.delenv("OPENAI_API_KEY")
    kafs.openai_api("m")("sys", PROMPT)
    assert srv.seen[-1]["auth"] is None                   # no key: no Authorization header


def test_openai_api_url_forms(server):
    srv, base = server
    kafs.openai_api("m", base_url=base + "/chat/completions/", timeout=20)("sys", PROMPT)
    assert srv.seen[-1]["path"] == "/v1/chat/completions"
    for bad in ("api.example.com/v1", "file:///etc/hosts", "ftp://example.com/v1"):
        with pytest.raises(ValueError, match="http"):
            kafs.openai_api("m", base_url=bad)


def test_openai_api_http_error_is_reported(server):
    srv, base = server
    ask = kafs.openai_api("m", base_url=base, api_key="wrong", timeout=20)
    with pytest.raises(RuntimeError, match="HTTP 401 .*invalid key"):
        ask("sys", PROMPT)
    with pytest.raises(RuntimeError, match="fewer than 2 valid replies .*HTTP 401"):
        kafs.elicit(NAMES, key="t", ask=ask, **KW)


def test_openai_api_never_shows_the_key(server):
    srv, base = server
    key = "sk-SECRETKEY123"
    # a key read from a file often ends with a line break: it is stripped, not sent on and not shown
    text, _ = kafs.openai_api("m", base_url=base, api_key=key + "\r\n", timeout=20)("sys", PROMPT)
    assert srv.seen[-1]["auth"] == "Bearer " + key and key not in text
    # a key that cannot be a header value is refused without being shown
    for bad in (key + "\nX-Other: 1", key + "\x00", "ключ"):
        with pytest.raises(ValueError) as err:
            kafs.openai_api("m", base_url=base, api_key=bad)
        assert "SECRETKEY123" not in str(err.value) and "ключ" not in str(err.value)
    with pytest.raises(TypeError) as err:                 # bytes would be sent as the text "b'...'"
        kafs.openai_api("m", base_url=base, api_key=key.encode())
    assert "SECRETKEY123" not in str(err.value)
    # a service that repeats the key in its error text
    ask = kafs.openai_api("echo", base_url=base, api_key=key, timeout=20)
    with pytest.raises(RuntimeError, match="HTTP 403") as err:
        ask("sys", PROMPT)
    assert "SECRETKEY123" not in str(err.value) and "***" in str(err.value)
    with pytest.raises(RuntimeError, match="fewer than 2 valid replies") as err:
        kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert "SECRETKEY123" not in str(err.value)


def test_openai_api_hides_the_key_in_every_field_a_service_controls(server):
    srv, base = server
    key = "sk-AB/CD+SECRETKEY123-0123456789abcdefghijklmnopqrstuvwxyz"
    parts = ("SECRETKEY123", key[:12], key[-12:], "sk-AB\\/CD", "sk-AB%2FCD")

    def clean(text):
        return not any(p in text for p in parts)
    for mode in ("echo", "echo-long", "echo-escaped", "echo-quoted", "echo-finish"):
        ask = kafs.openai_api(mode, base_url=base, api_key=key, timeout=20)
        with pytest.raises(RuntimeError) as err:
            ask("sys", PROMPT)
        assert clean(str(err.value)) and "***" in str(err.value), mode
        assert srv.seen[-1]["auth"] == "Bearer " + key     # the service did receive the key
        with pytest.raises(RuntimeError, match="fewer than 2 valid replies") as err:
            kafs.elicit(NAMES, key="t", ask=ask, **KW)
        assert clean(str(err.value)), mode
    # a service that puts the key into the model name: it must not reach the prior record
    ask = kafs.openai_api("echo-model", base_url=base, api_key=key, timeout=20)
    rec = kafs.elicit(NAMES, key="t", ask=ask, **KW)
    assert rec["model_ids"] == ["Bearer ***"] and clean(json.dumps(rec))
    # nothing that is printed when the function is inspected shows the key
    assert all(clean(repr(c.cell_contents)) for c in ask.__closure__)


def test_openai_api_does_not_follow_redirects(server):
    srv, base = server
    ask = kafs.openai_api("redirect", base_url=base, api_key="secret", timeout=20)
    with pytest.raises(RuntimeError, match="HTTP 302"):
        ask("sys", PROMPT)
    assert len(srv.seen) == 1 and srv.second.seen == []   # the second address never saw the request or the key


def test_openai_api_unusual_answers(server):
    srv, base = server
    text, _ = kafs.openai_api("parts", base_url=base, timeout=20)("sys", PROMPT)       # content given in parts
    assert json.loads(text) == {n: _score(n) for n in NAMES}
    for mode, msg in (("null", "has no text"), ("length", "cut off"), ("empty", "unexpected answer"),
                      ("html", "unexpected answer .*gateway")):
        with pytest.raises(RuntimeError, match=msg):
            kafs.openai_api(mode, base_url=base, timeout=20)("sys", PROMPT)
