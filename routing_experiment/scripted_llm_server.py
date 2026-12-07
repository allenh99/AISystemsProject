"""Offline OpenAI-compatible server that plays a fixed script of tool calls.

Used to drive Pi end to end without any provider. The script is a list of
steps; the step for a request is chosen by how many assistant messages the
request already contains, so the server is stateless. A step is either
{"tool": name, "args": {...}} (one tool call) or {"text": "..."} (final answer).
Past the end of the script it answers "DONE". Every request is logged as JSONL,
including the tool results Pi sent back, so tests can check where tools ran.

A compaction (summarization) request, recognised by Pi's summarizer system prompt,
is answered with a short text summary and does not consume a script step. With
stateful=True the step is the number of agent requests served so far instead,
so a run continues through the script after a compaction shrinks the history.
"""

from __future__ import annotations

import json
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


def step_for(messages: list[dict[str, Any]], script: list[dict[str, Any]]) -> dict[str, Any]:
    n = sum(1 for m in messages if m.get("role") == "assistant")
    return script[n] if n < len(script) else {"text": "DONE"}


def chunks_for(step: dict[str, Any], n: int, model: str | None) -> tuple[list[dict[str, Any]], str]:
    base = {"id": f"scripted-{n}", "object": "chat.completion.chunk", "created": int(time.time()), "model": model}
    if "tool" in step:
        call = {"index": 0, "id": f"call_{n}", "type": "function",
                "function": {"name": step["tool"], "arguments": json.dumps(step.get("args", {}))}}
        delta = {"role": "assistant", "content": None, "tool_calls": [call]}
        return [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}], json.dumps(step)
    text = step.get("text", "DONE")
    return [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}], text


def is_compaction(messages: list[dict[str, Any]]) -> bool:
    """Pi's summarization request: its own system prompt (Pi 1.6), or the older <conversation> wrapper."""
    return any((m.get("role") == "system" and "context summarization assistant" in _text(m.get("content")))
               or (m.get("role") == "user" and "<conversation>" in _text(m.get("content"))) for m in messages)


def make_handler(script: list[dict[str, Any]], log_path: Path, stateful: bool = False):
    lock = threading.Lock()
    served = [0]  # agent requests served (stateful mode)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = json.dumps({"data": [{"id": "scripted"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            messages = request.get("messages") or []
            compaction = is_compaction(messages)
            if compaction:
                n, step = -1, {"text": "Summary: the agent ran the scripted steps so far."}
            elif stateful:
                with lock:
                    n = served[0]
                    served[0] += 1
                step = script[n] if n < len(script) else {"text": "DONE"}
            else:
                n = sum(1 for m in messages if m.get("role") == "assistant")
                step = step_for(messages, script)
            chunks, text = chunks_for(step, n, request.get("model"))
            prompt_tokens = max(1, sum(len(_text(m.get("content"))) for m in messages) // 4)
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": max(1, len(text) // 4),
                     "total_tokens": prompt_tokens + max(1, len(text) // 4),
                     "prompt_tokens_details": {"cached_tokens": 0},
                     "cost": COST_PER_REQUEST}  # inline cost, as OpenRouter reports it
            with lock, log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "step": n, "sent": step, "compaction": compaction,
                    "provider": ((request.get("provider") or {}).get("only") or [None])[0],
                    "prompt_tokens": prompt_tokens,
                    "last_user_tail": next((_text(m.get("content")) for m in reversed(messages)
                                            if m.get("role") == "user"), "")[-300:],
                    "tool_results": [_text(m.get("content")) for m in messages if m.get("role") == "tool"],
                    "tools_offered": sorted(t.get("function", {}).get("name", "") for t in request.get("tools") or []),
                    "system": next((_text(m.get("content")) for m in messages if m.get("role") == "system"), "")[-400:],
                }) + "\n")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in [*chunks, {**chunks[0], "choices": [], "usage": usage}]:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


COST_PER_REQUEST = 0.004


def serve(script: list[dict[str, Any]], log_path: Path, port: int = 0, stateful: bool = False) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(script, log_path, stateful))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
