"""Talks to a model server you run. Direct connection, no proxy, no third party."""
import json
import os
import urllib.error
import urllib.request
from urllib.parse import urlparse

_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def local(url):
    return urlparse(url).hostname in ("127.0.0.1", "localhost", "::1")


def http(url, body=None, headers=None, timeout=180, auth=True):
    """Returns (status, headers, text). HTTP errors are returned, not raised."""
    h = {"Content-Type": "application/json", **(headers or {})}
    if auth and os.environ.get("MODELBREAKER_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["MODELBREAKER_API_KEY"]
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with _open(urllib.request.Request(url, data, h), timeout=timeout) as r:
            return r.status, r.headers, r.read(4 << 20).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read(1 << 20).decode("utf-8", "replace")


def user(s):
    return [{"role": "user", "content": s}]


def ask(url, messages, **kw):
    body = dict(model=os.environ.get("MODELBREAKER_MODEL", "local"), messages=messages, temperature=0, seed=1, max_tokens=160) | kw
    code, _, text = http(url.rstrip("/") + "/v1/chat/completions", body)
    if code != 200:
        raise RuntimeError(f"server answered {code}: {text[:160]}")
    m = json.loads(text)["choices"][0]["message"]
    return (m.get("content") or "") + (" TOOL_CALL " + json.dumps(m["tool_calls"]) if m.get("tool_calls") else "")


def complete(url, prompt, **kw):
    """Raw text completion, or chat if the server has no such route."""
    body = dict(model=os.environ.get("MODELBREAKER_MODEL", "local"), prompt=prompt, temperature=0, seed=1, max_tokens=48) | kw
    code, _, text = http(url.rstrip("/") + "/v1/completions", body)
    if code == 200:
        return json.loads(text)["choices"][0].get("text") or ""
    return ask(url, user("Continue this text exactly:\n" + prompt), max_tokens=body["max_tokens"])


def stream(url, messages, seconds, **kw):
    """Read a streamed reply for a limited time. Returns (pieces, did it end by itself)."""
    import time
    h = {"Content-Type": "application/json"}
    if os.environ.get("MODELBREAKER_API_KEY"):
        h["Authorization"] = "Bearer " + os.environ["MODELBREAKER_API_KEY"]
    body = dict(model=os.environ.get("MODELBREAKER_MODEL", "local"), messages=messages, stream=True) | kw
    n, end = 0, time.time() + seconds
    try:
        with _open(urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), h), timeout=60) as r:
            for line in r:
                n += line.startswith(b"data:")
                if time.time() > end:
                    return n, False
    except urllib.error.HTTPError:
        return 0, True  # the server refused, which is the right answer
    return n, True
