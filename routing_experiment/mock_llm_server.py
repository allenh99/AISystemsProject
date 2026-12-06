"""Offline OpenAI-compatible mock for end-to-end Pi harness tests.

It never contacts a real provider. Every request is appended to a JSONL log so
tests can check which model received which prompt (agent turn, compaction
summary, or probe questions). Responses are deterministic:

* compaction / summary prompts -> a "summary" made of every user line seen
* CompactBench question prompts -> {"Q1": "A", ...} (valid shape, not correct)
* anything else -> "READY"

Usage: python3 -m routing_experiment.mock_llm_server PORT LOG_PATH
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


MOCK_COST_PER_REQUEST = 0.0001  # inline cost, as OpenRouter reports it (lets a gateway account for spend)


def classify(messages: list[dict[str, Any]]) -> str:
    joined = "\n".join(_text(m.get("content")) for m in messages)
    last = _text(messages[-1].get("content")) if messages else ""
    if re.search(r"Reply with ONLY a JSON object mapping each question id", last):
        return "probe"
    if re.search(r"summar|checkpoint|ledger|context checkpoint", joined, re.I) and (
        "<conversation>" in joined or "[User]:" in joined
    ):
        return "summary"
    return "agent"


def reply_for(kind: str, messages: list[dict[str, Any]]) -> str:
    last = _text(messages[-1].get("content")) if messages else ""
    if kind == "probe":
        ids = sorted(set(re.findall(r"^(Q\d+) \(", last, re.M)), key=lambda q: int(q[1:]))
        return json.dumps({qid: "A" for qid in ids})
    if kind == "summary":
        users = re.findall(r"^\[User\]: (.*)$", "\n".join(_text(m.get("content")) for m in messages), re.M)
        return "## Goal\nMock summary\n\n## Critical Context\n" + "\n".join(f"- {u[:200]}" for u in users[:50])
    return "READY"


class Handler(BaseHTTPRequestHandler):
    log_path: Path
    lock = threading.Lock()

    def log_message(self, *_: Any) -> None:  # silence default stderr logging
        pass

    def do_GET(self) -> None:
        body = json.dumps({"data": [{"id": "mock-a"}, {"id": "mock-b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length) or b"{}")
        messages = request.get("messages") or []
        kind = classify(messages)
        text = reply_for(kind, messages)
        prompt_chars = sum(len(_text(m.get("content"))) for m in messages)
        prompt_tokens = max(1, prompt_chars // 4)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(1, len(text) // 4),
            "total_tokens": prompt_tokens + max(1, len(text) // 4),
            "prompt_tokens_details": {"cached_tokens": 0},
            "cost": MOCK_COST_PER_REQUEST,
        }
        with self.lock, self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "t": time.time(), "model": request.get("model"), "kind": kind,
                "provider": ((request.get("provider") or {}).get("only") or [None])[0],
                "prompt_chars": prompt_chars, "n_messages": len(messages),
                "last_user": _text(messages[-1].get("content"))[:300] if messages else "",
            }) + "\n")
        created = int(time.time())
        if request.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "mock-gen", "object": "chat.completion.chunk", "created": created, "model": request.get("model")}
            chunks = [
                {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**base, "choices": [], "usage": usage},
            ]
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        body = json.dumps({
            "id": "mock-gen", "object": "chat.completion", "created": created, "model": request.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(port: int, log_path: Path) -> ThreadingHTTPServer:
    Handler.log_path = log_path
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    srv = serve(int(sys.argv[1]), Path(sys.argv[2]))
    print(f"mock listening on 127.0.0.1:{srv.server_address[1]}", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()
