"""The OpenAI-compatible API over real HTTP, using only Python's standard library.

    python scripts/test_http.py build/tokenwise tests/fixtures/smol_tok.tw

Starts `tokenwise serve` on a free port and checks routes, response shapes, streaming
(server-sent events), keep-alive, errors, API keys and a client that hangs up mid-stream.
If the `openai` package is installed, the official client is run against it too. Run by
ctest; works with any model that has a chat format.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading

failures = 0
checks = 0


def check(cond: bool, what: str) -> None:
    global failures, checks
    checks += 1
    if not cond:
        failures += 1
        print(f"  FAIL {what}", file=sys.stderr)


class Server:
    def __init__(self, exe: str, model: str, *args: str, env: dict | None = None):
        self.proc = subprocess.Popen([exe, "serve", model, "--port", "0", *args],
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                     env={**os.environ, **(env or {})})
        self.log: list[str] = []
        for line in self.proc.stderr:  # wait for the port
            self.log.append(line)
            if m := re.search(r"listening on http://[^:]+:(\d+)", line):
                self.port = int(m.group(1))
                break
        else:
            raise RuntimeError("server did not start:\n" + "".join(self.log))
        threading.Thread(target=lambda: self.log.extend(self.proc.stderr), daemon=True).start()

    def conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()


def request(c: http.client.HTTPConnection, method: str, path: str, body=None,
            headers: dict | None = None) -> tuple[int, dict, bytes]:
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()


def sse_events(raw: bytes) -> list[str]:
    return [line[6:] for line in raw.decode().split("\n") if line.startswith("data: ")]


CHAT = {"model": "anything", "messages": [{"role": "user", "content": "Say hello."}],
        "temperature": 0, "max_tokens": 12}


def test_basics(s: Server) -> None:
    c = s.conn()  # one connection for everything: keep-alive must work
    status, _, body = request(c, "GET", "/health")
    check(status == 200 and json.loads(body)["status"] == "ok", "health")

    status, _, body = request(c, "GET", "/v1/models")
    models = json.loads(body)
    check(status == 200 and models["object"] == "list" and len(models["data"]) == 1, "models list")
    model_id = models["data"][0]["id"]
    status, _, _ = request(c, "GET", f"/v1/models/{model_id}")
    check(status == 200, "model by id")
    status, _, body = request(c, "GET", "/v1/models/nope")
    check(status == 404 and json.loads(body)["error"]["code"] == "model_not_found", "unknown model id")

    status, headers, body = request(c, "POST", "/v1/chat/completions", CHAT)
    check(status == 200 and headers["content-type"] == "application/json", "chat status")
    r = json.loads(body)
    check(r["object"] == "chat.completion" and r["id"].startswith("chatcmpl-"), "chat object and id")
    check(r["model"] == model_id, "chat model is the served model")
    choice = r["choices"][0]
    check(choice["index"] == 0 and choice["message"]["role"] == "assistant", "chat choice")
    check(choice["finish_reason"] in ("stop", "length"), "chat finish reason")
    u = r["usage"]
    check(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "usage adds up")
    check(u["completion_tokens"] <= 12, "max_tokens holds")
    check("cached_tokens" in u["prompt_tokens_details"], "cached tokens reported")
    text = choice["message"]["content"]

    # the same request streamed gives the same text (greedy), as server-sent events
    status, headers, raw = request(c, "POST", "/v1/chat/completions",
                                   {**CHAT, "stream": True, "stream_options": {"include_usage": True}})
    check(status == 200 and headers["content-type"] == "text/event-stream", "stream status")
    check(headers.get("transfer-encoding") == "chunked", "stream is chunked")
    events = sse_events(raw)
    check(events[-1] == "[DONE]", "stream ends with [DONE]")
    chunks = [json.loads(e) for e in events[:-1]]
    check(all(ch["object"] == "chat.completion.chunk" for ch in chunks), "chunk objects")
    check(len({ch["id"] for ch in chunks}) == 1, "one id per stream")
    check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first chunk names the role")
    streamed = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"])
    check(streamed == text, "streamed text equals the non-streamed text")
    finals = [ch for ch in chunks if ch["choices"] and ch["choices"][0]["finish_reason"]]
    check(len(finals) == 1 and finals[0]["choices"][0]["finish_reason"] == choice["finish_reason"],
          "one finish reason")
    check(chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == u["completion_tokens"],
          "usage chunk last")
    check(chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1,
          "repeated prompt comes from the cache")

    # legacy completions
    status, _, body = request(c, "POST", "/v1/completions",
                              {"prompt": "Once upon a time", "max_tokens": 5, "temperature": 0})
    r = json.loads(body)
    check(status == 200 and r["object"] == "text_completion" and "text" in r["choices"][0], "completions")
    check(r["usage"]["completion_tokens"] <= 5, "completions max_tokens")
    status, _, raw = request(c, "POST", "/v1/completions",
                             {"prompt": "Once upon a time", "max_tokens": 5, "temperature": 0, "stream": True})
    events = sse_events(raw)
    check(events[-1] == "[DONE]", "completions stream")
    check("".join(json.loads(e)["choices"][0]["text"] for e in events[:-1]) == r["choices"][0]["text"],
          "completions stream text")

    # errors, in OpenAI's shape, on the same connection
    for body, path, method, want in [
        (b"{not json", "/v1/chat/completions", "POST", 400),
        ({"messages": []}, "/v1/chat/completions", "POST", 400),
        ({**CHAT, "n": 3}, "/v1/chat/completions", "POST", 400),
        ({**CHAT, "tools": [{"type": "function", "function": {"name": "f"}}]}, "/v1/chat/completions", "POST", 400),
        (None, "/v1/chat/completions", "GET", 405),
        (None, "/v1/nothing", "GET", 404),
    ]:
        status, headers, raw = request(c, method, path, body)
        err = json.loads(raw).get("error", {})
        check(status == want and "message" in err and "type" in err, f"{method} {path} -> {want} (got {status})")
        if want == 405:
            check(headers.get("allow") == "POST", "405 names the allowed method")
    status, _, _ = request(c, "GET", "/health")
    check(status == 200, "connection still usable after errors")
    c.close()


def test_hang_up(s: Server) -> None:
    """A client that disconnects mid-stream must not break the server."""
    body = json.dumps({**CHAT, "max_tokens": 200, "stream": True}).encode()
    sock = socket.create_connection(("127.0.0.1", s.port), timeout=30)
    sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
    sock.recv(100)
    sock.close()
    status, _, _ = request(s.conn(), "POST", "/v1/chat/completions", CHAT)
    check(status == 200, "server answers after a client hung up")


def test_raw_http(s: Server) -> None:
    def raw(data: bytes) -> bytes:
        sock = socket.create_connection(("127.0.0.1", s.port), timeout=30)
        sock.sendall(data)
        out = b""
        while chunk := sock.recv(65536):
            out += chunk
        sock.close()
        return out
    check(raw(b"GARBAGE\r\n\r\n").startswith(b"HTTP/1.1 400"), "malformed request line")
    check(raw(b"GET / HTTP/2.0\r\n\r\n").startswith(b"HTTP/1.1 505"), "unsupported HTTP version")
    check(raw(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 99999999999\r\n\r\n").startswith(b"HTTP/1.1 413"),
          "body too large")
    check(raw(b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n").startswith(b"HTTP/1.1 411"),
          "chunked request bodies refused")
    check(raw(b"GET /health HTTP/1.0\r\n\r\n").startswith(b"HTTP/1.1 200"), "HTTP/1.0 closes after one response")


def test_api_key(exe: str, model: str) -> None:
    s = Server(exe, model, env={"TOKENWISE_API_KEY": "test-key-123"})
    try:
        c = s.conn()
        status, _, body = request(c, "GET", "/v1/models")
        check(status == 401 and json.loads(body)["error"]["code"] == "invalid_api_key", "no key -> 401")
        status, _, _ = request(c, "GET", "/v1/models", headers={"Authorization": "Bearer wrong-key-123"})
        check(status == 401, "wrong key -> 401")
        status, _, _ = request(c, "GET", "/v1/models", headers={"Authorization": "Bearer test-key-123"})
        check(status == 200, "right key -> 200")
        status, _, _ = request(c, "GET", "/health")
        check(status == 200, "health needs no key")
    finally:
        s.close()


def test_openai_client(s: Server) -> None:
    try:
        import openai
    except ImportError:
        print("  (openai package not installed: skipping the official client)")
        return
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{s.port}/v1", api_key="unused")
    model = client.models.list().data[0].id
    r = client.chat.completions.create(model=model, messages=CHAT["messages"], temperature=0, max_tokens=12)
    check(r.choices[0].message.role == "assistant" and r.usage.total_tokens > 0, "openai client: chat")
    parts = []
    usage = None
    for ch in client.chat.completions.create(model=model, messages=CHAT["messages"], temperature=0,
                                             max_tokens=12, stream=True,
                                             stream_options={"include_usage": True}):
        if ch.choices and ch.choices[0].delta.content:
            parts.append(ch.choices[0].delta.content)
        usage = ch.usage or usage
    check("".join(parts) == r.choices[0].message.content, "openai client: stream equals non-stream")
    check(usage is not None and usage.completion_tokens == r.usage.completion_tokens, "openai client: usage")
    try:
        client.chat.completions.create(model=model, messages=CHAT["messages"], n=2)
        check(False, "openai client: n=2 refused")
    except openai.BadRequestError as e:
        check("n must be 1" in str(e), "openai client: error message comes through")
    print(f"  official openai client {openai.__version__}: ok")


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    exe, model = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    s = Server(exe, model)
    try:
        print("routes, shapes, streaming, errors")
        test_basics(s)
        print("raw HTTP")
        test_raw_http(s)
        print("client hanging up")
        test_hang_up(s)
        print("official client")
        test_openai_client(s)
    finally:
        s.close()
    print("API key")
    test_api_key(exe, model)
    print(f"{checks} checks, {failures} failed")
    if failures:
        print("server log:\n" + "".join(s.log[-30:]), file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
