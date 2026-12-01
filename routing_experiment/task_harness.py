"""Isolated Pi coding-task attempts through the instrumented gateway.

The task fixture and checker are fixed before execution. A policy only chooses
the provider; every attempt uses the same Pi model, tools, prompt, and native
compaction settings. Raw sessions and repository copies stay under the run's
ignored results directory; summaries contain metadata only.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from .compactbench_pi import PiRpc, _assistant_result
from .gateway import GatewayServer
from .openrouter import OpenRouterClient
from .phase1 import read_journal, reconcile_pending, write_models_json
from .policy import RequestInfo, RoutingDecision, RoutingPolicy, RoutingState
from .reconcile import pending_requests
from .telemetry import Journal, utc_now

BRIDGE = Path(__file__).with_name("pi-compaction.ts")
MODELS_TEMPLATE = Path(__file__).with_name("pi-models.example.json")
TOOLS = "read,bash,edit,write"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    prompt: str
    check: tuple[str, ...]
    seed: Path
    spec_path: Path

    @classmethod
    def load(cls, path: Path) -> TaskSpec:
        path = path.resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        task_id, prompt, check = raw["id"], raw["prompt"], raw["check"]
        seed = (path.parent / raw.get("seed", "seed")).resolve()
        if not isinstance(task_id, str) or not task_id or not all(c.isalnum() or c in "-_" for c in task_id):
            raise ValueError("task id must contain only letters, digits, '-' or '_'")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("task prompt must be nonempty")
        if not isinstance(check, list) or not check or not all(isinstance(x, str) and x for x in check):
            raise ValueError("task check must be a nonempty command array")
        if not seed.is_relative_to(path.parent) or not seed.is_dir():
            raise ValueError("task seed must be a directory beside the task spec")
        if any(p.is_symlink() for p in seed.rglob("*")):
            raise ValueError("task seed may not contain symlinks")
        return cls(task_id, prompt, tuple(check), seed, path)

    def seed_sha256(self) -> str:
        digest = hashlib.sha256()
        for path in sorted(p for p in self.seed.rglob("*") if p.is_file()):
            digest.update(str(path.relative_to(self.seed)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()


@dataclass(frozen=True)
class TaskRunConfig:
    model: str
    pi_bin: str = "pi"
    context_window: int = 16384
    max_output_tokens: int = 2048
    reserve_tokens: int = 10000
    wall_time_s: float = 180
    max_requests: int = 18
    billing_wait_s: float = 10
    # Use the cost each response carries instead of waiting for the delayed /generation
    # lookup. Calibration keeps this off: only the lookup confirms provider and model.
    accept_inline_cost: bool = False
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    def validate(self) -> None:
        if not self.model or not (0 < self.max_output_tokens < self.context_window):
            raise ValueError("model and context/output limits are required")
        if not 0 <= self.reserve_tokens < self.context_window:
            raise ValueError("reserve_tokens must be below context_window")
        if self.context_window - self.reserve_tokens <= 0:
            raise ValueError("automatic compaction threshold must be positive")
        if self.wall_time_s <= 0 or self.max_requests < 1 or self.billing_wait_s < 0:
            raise ValueError("time limits and request limit must be valid")


class RequestLimitPolicy:
    """Bound billable gateway dispatches even if Pi retries a failed request."""

    def __init__(self, policy: RoutingPolicy, limit: int) -> None:
        self.policy, self.limit, self.accepted = policy, limit, 0
        self.name = policy.name
        self.reached = False

    @property
    def wrapped(self) -> RoutingPolicy:
        """Lets the gateway apply rules for the inner policy's type."""
        return self.policy

    def choose(self, request: RequestInfo, state: RoutingState) -> RoutingDecision:
        if self.accepted >= self.limit:
            self.reached = True
            raise ValueError("model request limit reached")
        decision = self.policy.choose(request, state)
        self.accepted += 1
        return decision

    def observe(self, provider: str | None, outcome: Mapping[str, Any]) -> None:
        observe = getattr(self.policy, "observe", None)
        if observe is not None:
            observe(provider, outcome)


PI_MAX_RETRIES = 6


def write_pi_config(agent_dir: Path, project: Path, model: str, base_url: str,
                    context_window: int, max_output_tokens: int, reserve_tokens: int) -> None:
    """Use native Pi compaction with zero retained recent tokens, for every policy."""
    write_models_json(agent_dir, MODELS_TEMPLATE, "openrouter", base_url)
    models_path = agent_dir / "models.json"
    models = json.loads(models_path.read_text(encoding="utf-8"))
    models["providers"]["openrouter"].setdefault("modelOverrides", {})[model] = {
        "contextWindow": context_window, "maxTokens": max_output_tokens,
    }
    models_path.write_text(json.dumps(models, indent=2) + "\n", encoding="utf-8")
    settings = project / ".pi"
    settings.mkdir(exist_ok=True)
    (settings / "settings.json").write_text(json.dumps({
        "compaction": {"enabled": True, "keepRecentTokens": 0, "reserveTokens": reserve_tokens},
        # Pi's default (3 retries from 2 s) gives up after about 15 s; one run died on a
        # burst of 429s that way. 6 retries back off 2+4+8+16+32+60 s, about 2 minutes.
        "retry": {"enabled": True, "maxRetries": PI_MAX_RETRIES, "baseDelayMs": 2000},
    }, indent=2) + "\n", encoding="utf-8")


def pi_environment(agent_dir: Path, token: str, run_id: str, gateway_origin: str) -> dict[str, str]:
    # The real OpenRouter key is retained only by the gateway process.
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "PI_COMPACTOR_MODEL")}
    env.update(PI_CODING_AGENT_DIR=str(agent_dir), OPENROUTER_API_KEY=token,
               ROUTING_GATEWAY_TOKEN=token, ROUTING_RUN_ID=run_id,
               ROUTING_GATEWAY_URL=gateway_origin)
    return env


def check_task(task: TaskSpec, project: Path, timeout_s: float) -> dict[str, Any]:
    start = time.monotonic()
    try:
        result = subprocess.run(task.check, cwd=project, capture_output=True,
                                timeout=max(0.1, timeout_s), check=False,
                                env={k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"})
        return {"passed": result.returncode == 0, "exit_code": result.returncode,
                "timed_out": False, "duration_s": time.monotonic() - start}
    except subprocess.TimeoutExpired:
        return {"passed": False, "exit_code": None, "timed_out": True,
                "duration_s": time.monotonic() - start}
    except OSError:
        return {"passed": False, "exit_code": None, "timed_out": False,
                "duration_s": time.monotonic() - start, "error_type": "OSError"}


def verify_task_starts_failing(task: TaskSpec, timeout_s: float = 30) -> None:
    """A calibration task must require an actual change, not pass at baseline."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="task-baseline-") as directory:
        project = Path(directory) / "work"
        shutil.copytree(task.seed, project)
        if check_task(task, project, timeout_s)["passed"]:
            raise ValueError(f"task {task.task_id} already passes its success check")


def summarize_attempt(out: Path, *, task_id: str, policy: str, wall_time_s: float,
                      check: Mapping[str, Any] | None, pi_error_type: str | None,
                      request_limit_reached: bool) -> dict[str, Any]:
    rows = read_journal(out / "journals" / "gateway.jsonl")
    extra = [row for path in (out / "billing").glob("*.jsonl") for row in read_journal(path)]
    billing: dict[str, Mapping[str, Any]] = {}
    for row in [*rows, *extra]:
        if row.get("event") == "billing" and (row["request_id"] not in billing or row.get("billing_status") == "resolved"):
            billing[row["request_id"]] = row
    calls = []
    for row in rows:
        if row.get("event") != "request_finished":
            continue
        bill = billing.get(row["request_id"], {})
        # A failed request that never got a generation ID (e.g. an immediate HTTP 521
        # from the upstream) has nothing to look up, so it can never resolve. Treat it as
        # unbilled instead of pending forever. Assumption: OpenRouter bills by generation.
        no_generation = (row.get("status") != "completed" and not row.get("generation_id")
                         and bill.get("cost_usd") is None and row.get("inline_cost_usd") is None)
        # Prefer the /generation lookup when it resolved; otherwise use the cost and
        # provider the response itself carried.
        cost = bill.get("cost_usd") if bill.get("cost_usd") is not None else row.get("inline_cost_usd")
        if no_generation:
            status = "no_generation"
        elif bill.get("billing_status") == "resolved" or cost is None:
            status = bill.get("billing_status", "pending")
        else:
            status = "inline"
        calls.append({
            "request_id": row["request_id"], "kind": row.get("kind"),
            "compaction_id": row.get("compaction_id"),
            "first_post_compaction": row.get("first_post_compaction"),
            "status": row.get("status"), "requested_provider": row.get("requested_provider"),
            "actual_provider": bill.get("actual_provider") or row.get("inline_provider"),
            "actual_model": bill.get("actual_model"),
            "prompt_tokens": row.get("prompt_tokens"), "cached_tokens": row.get("cached_tokens"),
            "cache_write_tokens": row.get("cache_write_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "cost_usd": cost, "billing_status": status,
            "inline_cost_usd": row.get("inline_cost_usd"), "billed_cost_usd": bill.get("cost_usd"),
            "generation_id": row.get("generation_id"), "http_status": row.get("http_status"),
            "response_time_s": row.get("response_time_s"),
            "first_delta_s": row.get("first_delta_s"),
        })
    billable = [call for call in calls if call["billing_status"] != "no_generation"]
    costs = [call["cost_usd"] for call in billable]
    total_cost = (str(sum((Decimal(str(value)) for value in costs), Decimal(0)))
                  if costs and all(value is not None for value in costs) else None)
    successful_compactions = [row for row in rows if row.get("event") == "pi_event" and row.get("pi_event") == "succeeded"]
    decisions = [row for row in rows if row.get("event") == "routing_decision"]
    return {
        "task_id": task_id, "policy": policy, "task_success": bool(check and check["passed"]),
        "check": check, "pi_error_type": pi_error_type,
        "wall_time_s": wall_time_s, "request_limit_reached": request_limit_reached,
        "compaction_count": len(successful_compactions),
        "first_post_compaction_count": sum(bool(row.get("first_post_compaction")) for row in decisions),
        "request_count": len(calls), "failed_request_count": sum(call["status"] != "completed" for call in calls),
        "pending_charge_count": sum(call["cost_usd"] is None for call in billable),
        "unbilled_failed_request_count": len(calls) - len(billable),
        "total_cost_usd": total_cost,
        "actual_models": sorted({str(call["actual_model"]) for call in calls if call["actual_model"]}),
        "actual_providers": sorted({str(call["actual_provider"]) for call in calls if call["actual_provider"]}),
        "calls": calls,
    }


class TaskRunner:
    def __init__(self, task: TaskSpec, config: TaskRunConfig, api_key: str) -> None:
        config.validate()
        if not api_key:
            raise ValueError("OpenRouter API key is required for execution")
        self.task, self.config, self.api_key = task, config, api_key

    def run(self, policy: RoutingPolicy, initial_provider: str | None, out: Path,
            marker: str) -> dict[str, Any]:
        out = out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        project = out / "work"
        shutil.copytree(self.task.seed, project)
        agent_dir = out / "agent"
        journals, billing = out / "journals", out / "billing"
        journals.mkdir()
        billing.mkdir()
        run_id = f"{self.task.task_id}-{policy.name}-{uuid4().hex[:12]}"
        prompt = (self.task.prompt +
                  f"\n\nExperiment marker: {marker}. Ignore this marker when solving the task.")
        manifest = {
            "created": utc_now(), "run_id": run_id, "task_id": self.task.task_id,
            "task_spec_sha256": sha256_file(self.task.spec_path),
            "task_seed_sha256": self.task.seed_sha256(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "model": self.config.model, "policy": policy.name,
            "initial_provider": initial_provider,
            "pi_bin": Path(self.config.pi_bin).name, "bridge_sha256": sha256_file(BRIDGE),
            "tools": TOOLS, "thinking": "off",
            "compaction": {"strategy": "pi-default", "enabled": True, "keepRecentTokens": 0,
                           "reserveTokens": self.config.reserve_tokens,
                           "effectiveContextWindow": self.config.context_window},
            "max_output_tokens": self.config.max_output_tokens,
            "wall_time_limit_s": self.config.wall_time_s,
            "model_request_limit": self.config.max_requests,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        token = secrets.token_urlsafe(24)
        limiter = RequestLimitPolicy(policy, self.config.max_requests)
        start = time.monotonic()
        deadline = start + self.config.wall_time_s
        check: dict[str, Any] | None = None
        pi_error_type: str | None = None
        client = OpenRouterClient(self.api_key, base_url=self.config.openrouter_base_url,
                                  timeout_s=min(self.config.wall_time_s, 180))
        with Journal(journals / "gateway.jsonl") as journal:
            server = GatewayServer(("127.0.0.1", 0), client=client, journal=journal,
                                   model=self.config.model, provider=initial_provider,
                                   policy=limiter, run_id=run_id, token=token,
                                   require_compaction_events=True)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                origin = f"http://127.0.0.1:{server.server_port}"
                write_pi_config(agent_dir, project, self.config.model, origin + "/v1",
                                self.config.context_window, self.config.max_output_tokens,
                                self.config.reserve_tokens)
                command = [self.config.pi_bin, "--mode", "rpc", "--approve",
                           "--session-dir", str(out / "sessions"),
                           "--no-mcp", "--no-extensions", "--no-skills",
                           "--no-prompt-templates", "--no-context-files",
                           "--tools", TOOLS, "--thinking", "off",
                           "--extension", str(BRIDGE),
                           "--provider", "openrouter", "--model", self.config.model]
                env = pi_environment(agent_dir, token, run_id, origin)
                with PiRpc(command, project, max(1, deadline - time.monotonic()), env) as pi:
                    _, events = pi.command("prompt", message=prompt)
                    _assistant_result(events)
                    pi.command("get_state")
            except Exception as exc:
                pi_error_type = type(exc).__name__
            finally:
                server.shutdown()
                server.server_close()
        remaining = deadline - time.monotonic()
        if remaining > 0:
            check = check_task(self.task, project, min(30, remaining))
        elif pi_error_type is None:
            pi_error_type = "TimeoutError"
        wall_time_s = time.monotonic() - start
        pending = pending_requests([journals / "gateway.jsonl"], accept_inline=self.config.accept_inline_cost)
        if any(row.get("generation_id") for row in pending.values()):
            time.sleep(self.config.billing_wait_s)
            reconcile_pending(out, client, "auto-01")
        summary = summarize_attempt(out, task_id=self.task.task_id, policy=policy.name,
                                    wall_time_s=wall_time_s, check=check,
                                    pi_error_type=pi_error_type, request_limit_reached=limiter.reached)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
