"""Run Pi on one SWE-bench instance with its tools sandboxed in Docker.

Steps: pull the instance image if needed -> start a hardened container ->
audit it for leaks -> run Pi on the host with pi_docker_tools.ts (no host
tools) -> export the agent's diff -> remove the container -> optionally grade
the diff with the official SWE-bench harness (run from its own venv).

Standard-library only. Errors are recorded as fixed codes; no free-form
exception text reaches summary.json.

Example (offline, scripted model): see test_swebench_runner.py.
Example (billable: in-process gateway pinned to one OpenRouter endpoint, with a
per-run dollar cap; the OpenRouter key stays in this process, Pi gets a one-run
local token):
  python3 -m routing_experiment.swebench_runner \
      --manifest routing_experiment/swebench_manifests/django__django-13212.json \
      --output-dir ../swebench-runs/profile-01/django__django-13212 \
      --model deepseek/deepseek-v4.1-flash-1017 --gateway-provider morph/fp8 \
      --max-usd 0.12 --env-file ../.env \
      --grade --swebench-python ../.venv-swebench/bin/python
With the compaction-aware router instead of a pinned endpoint, replace
--gateway-provider with --router-config routing_experiment/router_configs/morph-deepinfra-32k.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator, Mapping

from routing_experiment.compactbench_pi import PiRpc
from routing_experiment.docker_backend import Sandbox, SandboxConfig, SandboxError, audit_repo

HERE = Path(__file__).resolve().parent
EXTENSION = HERE / "pi_docker_tools.ts"
BRIDGE = HERE / "pi-compaction.ts"
STRATEGY_DIR = HERE / "pi_strategies"
# Compaction strategies for the ablation: name -> Pi extension (None: Pi's built-in summarizer).
STRATEGIES: dict[str, str | None] = {
    "pi-default": None,
    "truncate-task": "truncate-task.ts",
    "ledger-code": "ledger-code.ts",
    "ledger": "ledger.ts",
    "full-replace": "full-replace.ts",
    "extractive": "extractive.ts",
}
TEST_PATH = re.compile(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")

PROMPT = """You are working in a checkout of the {repo} repository at /testbed.
Resolve the issue below by editing the repository's source files. Do not modify or add test files.
You may run commands (python, git, grep, and the project's tests) with the bash tool; the project's
Python environment is already active. There is no network access. The repository history ends
at this checkout and does not contain the fix, so do not search git history for it; read the code,
reproduce the issue, and fix it. When you are done, stop.

<issue>
{problem_statement}
</issue>
"""


@dataclass(frozen=True)
class RunConfig:
    manifest: Path
    output_dir: Path
    provider: str
    model: str
    base_url: str
    api_key_env: str
    pi_bin: str = "pi"
    timeout_s: float = 3600
    context_window: int = 32768
    reserve_tokens: int = 4500
    # Pi gives compaction summaries no separate limit: they use this model maxTokens.
    # Summaries grow each round (summary of a summary), and one hit 4096 and ended
    # a run, so leave room. The 32k window is artificial (the model's real window
    # is far larger), so a large output limit cannot overflow the endpoint.
    max_output_tokens: int = 8192
    grade: bool = False
    swebench_python: str | None = None
    grade_timeout_s: float = 1800
    # Gateway mode: route through an in-process gateway, either pinned to one
    # endpoint (gateway_provider) or driven by the compaction-aware router.
    gateway_provider: str | None = None
    router_config: Path | None = None
    max_usd: Decimal | None = None
    request_bound_usd: Decimal = Decimal("0.01")
    max_requests: int = 1000  # generous: the per-run dollar cap is the real guard
    # Bound compaction summaries (they otherwise grow each round until they hit
    # max_output_tokens); 0 leaves Pi's summary prompt unchanged.
    summary_max_words: int = 1500
    openrouter_base_url: str = "https://openrouter.ai/api/v1"  # tests point this at a mock
    pi_max_retries: int = 6
    compaction_strategy: str = "pi-default"
    keep_recent_tokens: int = 0
    # A strategy extension that keeps failing aborts the run after this many failed compactions in a row.
    strategy_max_failed_compactions: int = 3


def strategy_extension(name: str) -> Path | None:
    if name not in STRATEGIES:
        raise ValueError(f"unknown compaction strategy {name!r}")
    file = STRATEGIES[name]
    return STRATEGY_DIR / file if file else None


def strategy_fingerprint(name: str) -> dict:
    """Name plus a hash of the extension and its shared helper, so results record the exact code."""
    ext = strategy_extension(name)
    if ext is None:
        return {"name": name, "extension": None, "sha256": None}
    digest = hashlib.sha256(ext.read_bytes() + (STRATEGY_DIR / "_common.ts").read_bytes()).hexdigest()
    return {"name": name, "extension": ext.name, "sha256": digest}


class JournalCostCap:
    """Refuse a dispatch once journaled spend plus one request's bound would pass max_usd.

    Spend is read from the run's own gateway journal before every dispatch: each
    finished request counts its inline cost (or the bound if it has none but
    was billed), and each started request without a finish counts the bound.
    """

    def __init__(self, policy: Any, journal: Path, max_usd: Decimal, bound: Decimal,
                 spent_fn: Any = None) -> None:
        if not max_usd.is_finite() or max_usd <= 0 or bound < 0:
            raise ValueError("max_usd must be positive and bound nonnegative")
        self.policy, self.journal, self.max_usd, self.bound = policy, journal, max_usd, bound
        # spent_fn: a shared total across several gateways (e.g. one per Pi process), read before every dispatch.
        self.spent_fn = spent_fn
        self.name = policy.name
        self.reached = False
        self._lock = threading.Lock()

    @property
    def wrapped(self) -> Any:
        return self.policy

    def spent(self) -> Decimal:
        return self.spent_fn() if self.spent_fn else journal_spend(self.journal, self.bound)

    def choose(self, request: Any, state: Any) -> Any:
        with self._lock:
            if self.spent() + self.bound > self.max_usd:
                self.reached = True
                raise ValueError("run cost limit reached")
            return self.policy.choose(request, state)

    def observe(self, provider: str | None, outcome: Mapping[str, Any]) -> None:
        observe = getattr(self.policy, "observe", None)
        if observe is not None:
            observe(provider, outcome)


def summary_instruction(max_words: int) -> str | None:
    if max_words <= 0:
        return None
    return (f"Keep the entire summary under {max_words} words. Be concise: keep the goal, the current state, "
            "key decisions, exact file paths and the next steps, and drop details that are no longer needed.")


def journal_spend(journal: Path, bound: Decimal) -> Decimal:
    if not journal.exists():
        return Decimal(0)
    started, finished, total = set(), set(), Decimal(0)
    for line in journal.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = row.get("request_id")
        if row.get("event") == "routing_decision" and rid:
            started.add(rid)
        elif row.get("event") == "request_finished" and rid:
            finished.add(rid)
            cost = row.get("inline_cost_usd")
            if cost is not None:
                try:
                    total += Decimal(str(cost))
                    continue
                except ArithmeticError:
                    pass
            if row.get("status") == "completed" or row.get("generation_id"):
                total += bound
    return total + bound * len(started - finished)


def changed_paths(diff: str) -> list[str]:
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/", diff, re.M)))


def write_agent_dir(agent_dir: Path, cfg: RunConfig) -> None:
    """Point the named provider at base_url, with the window Pi compacts against."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    provider = {
        "baseUrl": cfg.base_url, "api": "openai-completions", "apiKey": f"${cfg.api_key_env}", "authHeader": True,
        "compat": {"maxTokensField": "max_tokens", "supportsUsageInStreaming": True},
        "models": [{"id": cfg.model, "contextWindow": cfg.context_window, "maxTokens": cfg.max_output_tokens,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
    }
    (agent_dir / "models.json").write_text(json.dumps({"providers": {cfg.provider: provider}}, indent=2))


def write_settings(host_cwd: Path, cfg: RunConfig) -> None:
    (host_cwd / ".pi").mkdir(parents=True, exist_ok=True)
    (host_cwd / ".pi" / "settings.json").write_text(json.dumps({
        "compaction": {"enabled": True, "reserveTokens": cfg.reserve_tokens, "keepRecentTokens": cfg.keep_recent_tokens},
        # Same retry policy as the task harness: rides out bursts of 429s (~2 minutes).
        "retry": {"enabled": cfg.pi_max_retries > 0, "maxRetries": cfg.pi_max_retries, "baseDelayMs": 2000}}))


def pi_command(cfg: RunConfig, session_dir: Path | None = None) -> list[str]:
    # --no-builtin-tools: the only tools are the four Docker-routed ones.
    # In gateway mode the compaction bridge reports Pi's compactions to the gateway.
    session = ["--session-dir", str(session_dir)] if session_dir else ["--no-session"]
    # Order matters: the bridge must load before a strategy extension, so its
    # session_before_compact handler has opened the compaction (and can hand the
    # strategy its routing headers) before the strategy makes its summary call.
    bridge = ["--extension", str(BRIDGE)] if cfg.gateway_provider or cfg.router_config else []
    ext = strategy_extension(cfg.compaction_strategy)
    strategy = ["--extension", str(ext)] if ext else []
    return [cfg.pi_bin, "--mode", "rpc", *session, "--approve", "--no-builtin-tools", "--no-mcp",
            "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files",
            "--thinking", "off", "--extension", str(EXTENSION), *bridge, *strategy,
            "--provider", cfg.provider, "--model", cfg.model]


def pi_env(cfg: RunConfig, agent_dir: Path, container: str, manifest: dict,
           gateway: Mapping[str, str] | None = None) -> dict[str, str]:
    """A minimal environment: nothing from the host except PATH/HOME and the endpoint key.

    With a gateway, Pi gets only the one-run local token (never the OpenRouter key).
    """
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
    env.update(PI_CODING_AGENT_DIR=str(agent_dir), PI_OFFLINE="1", PI_SKIP_VERSION_CHECK="1", PI_TELEMETRY="0",
               PI_DOCKER_CONTAINER=container, PI_DOCKER_WORKDIR=manifest.get("workdir", "/testbed"),
               PI_DOCKER_PRELUDE=manifest.get("prelude", ""),
               # Strategy extensions: same summary output limit as Pi's built-in summarizer.
               PI_SUMMARY_MAX_TOKENS=str(cfg.max_output_tokens),
               PI_STRATEGY_MAX_FAILED_COMPACTIONS=str(cfg.strategy_max_failed_compactions))
    if gateway:
        env.update(ROUTING_GATEWAY_TOKEN=gateway["token"], ROUTING_RUN_ID=gateway["run_id"],
                   ROUTING_GATEWAY_URL=gateway["origin"])
        env[cfg.api_key_env] = gateway["token"]
    elif cfg.api_key_env in os.environ:
        env[cfg.api_key_env] = os.environ[cfg.api_key_env]
    return env


@contextmanager
def gateway_session(cfg: RunConfig, out: Path, run_id: str, api_key: str,
                    shared_spent: Any = None) -> Iterator[dict[str, Any]]:
    """An in-process gateway (pinned endpoint or router), with request and dollar limits."""
    from routing_experiment.gateway import GatewayServer
    from routing_experiment.openrouter import OpenRouterClient
    from routing_experiment.policy import FixedPolicy, load_router_policy
    from routing_experiment.task_harness import RequestLimitPolicy
    from routing_experiment.telemetry import Journal

    journals = out / "journals"
    journals.mkdir(parents=True, exist_ok=True)
    (out / "billing").mkdir(exist_ok=True)
    journal_path = journals / "gateway.jsonl"
    if cfg.router_config:
        inner: Any = load_router_policy(cfg.router_config, cfg.model)
        if inner.router.threshold != cfg.context_window - cfg.reserve_tokens:
            raise ValueError("router config threshold_tokens must equal context_window - reserve_tokens")
        provider = inner.start
    else:
        inner, provider = FixedPolicy(cfg.gateway_provider), cfg.gateway_provider
    policy: Any = RequestLimitPolicy(inner, cfg.max_requests)
    cap = (JournalCostCap(policy, journal_path, cfg.max_usd, cfg.request_bound_usd, shared_spent)
           if cfg.max_usd else None)
    client = OpenRouterClient(api_key, base_url=cfg.openrouter_base_url, timeout_s=180)
    token = secrets.token_urlsafe(24)
    with Journal(journal_path) as journal:
        server = GatewayServer(("127.0.0.1", 0), client=client, journal=journal, model=cfg.model,
                               provider=provider, policy=cap or policy, run_id=run_id,
                               token=token, require_compaction_events=True,
                               summary_instruction=summary_instruction(cfg.summary_max_words))
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        state = {"token": token, "run_id": run_id, "origin": origin, "client": client,
                 "limits": lambda: {"request_limit_reached": policy.reached,
                                    "cost_limit_reached": bool(cap and cap.reached)}}
        try:
            yield state
        finally:
            server.shutdown()
            server.server_close()


def billing_summary(out: Path, client: Any, limits: Mapping[str, bool], wait_s: float = 5) -> dict:
    """Reconcile pending charges, then reuse the task harness's per-call accounting."""
    from routing_experiment.phase1 import reconcile_pending
    from routing_experiment.reconcile import pending_requests
    from routing_experiment.task_harness import summarize_attempt

    pending = pending_requests([out / "journals" / "gateway.jsonl"], accept_inline=True)
    if any(row.get("generation_id") for row in pending.values()):
        time.sleep(wait_s)
        reconcile_pending(out, client, "auto-01")
    s = summarize_attempt(out, task_id="", policy="fixed", wall_time_s=0, check=None, pi_error_type=None,
                          request_limit_reached=limits["request_limit_reached"])
    keep = ("compaction_count", "request_count", "failed_request_count", "pending_charge_count",
            "total_cost_usd", "actual_models", "actual_providers")
    # Timings stay in, so profiling runs feed the offline simulator directly.
    calls = [{k: c.get(k) for k in ("kind", "status", "requested_provider", "actual_provider", "prompt_tokens",
                                     "cached_tokens", "completion_tokens", "cost_usd", "first_post_compaction",
                                     "response_time_s", "first_delta_s")} for c in s["calls"]]
    return {**{k: s[k] for k in keep}, **limits, "routing": routing_summary(out / "journals" / "gateway.jsonl"),
            "calls": calls}


def routing_summary(journal: Path) -> dict:
    """Counts of the gateway's routing decisions (agent switches vs compaction calls sent elsewhere)."""
    from collections import Counter
    rows = [json.loads(line) for line in journal.read_text().splitlines() if line.strip()] if journal.exists() else []
    decisions = [r for r in rows if r.get("event") == "routing_decision"]
    comp = [r for r in decisions if r.get("kind") == "compaction"]
    return {"policy": decisions[0].get("policy") if decisions else None,
            "agent_switches": sum(bool(r.get("switched")) for r in decisions),
            "compaction_calls": len(comp),
            "compaction_calls_routed_away": sum(bool(r.get("compaction_routed_away")) for r in comp),
            "reasons": dict(Counter(r.get("reason") for r in decisions)),
            "requests_by_provider": dict(Counter(r.get("requested_provider") for r in decisions))}


def ensure_image(image: str, platform: str = "linux/amd64", runner=subprocess.run) -> None:
    if runner(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return
    if runner(["docker", "pull", "-q", "--platform", platform, image], capture_output=True, timeout=1800).returncode:
        raise SandboxError("image_pull_failed")


def usage_from_events(events: list[dict]) -> dict:
    turns = [e["message"] for e in events if e.get("type") == "message_end"
             and isinstance(e.get("message"), dict) and e["message"].get("role") == "assistant"]
    tools = [e for e in events if e.get("type") == "tool_execution_end"]
    compactions = [e for e in events if e.get("type") in ("compaction_end", "auto_compaction_end")]
    return {"assistant_turns": len(turns), "tool_calls": len(tools), "compactions": len(compactions),
            "compactions_succeeded": sum(1 for e in compactions if e.get("result")),
            "compactions_failed": sum(1 for e in compactions if not e.get("result")),
            "stop_reason": turns[-1].get("stopReason") if turns else None}


def grade(cfg: RunConfig, iid: str, dataset: str, patch: str, out: Path) -> dict:
    """Grade with the official harness; return resolved plus per-group counts."""
    out = out.absolute()
    out.mkdir(parents=True, exist_ok=True)
    # absolute(), not resolve(): the venv's python is a symlink that must stay in the venv.
    python = str(Path(cfg.swebench_python).absolute())
    preds = out / "predictions.jsonl"
    preds.write_text(json.dumps({"instance_id": iid, "model_name_or_path": "pi-docker", "model_patch": patch}) + "\n")
    run_id = f"pi-{iid}-{int(time.time())}"
    try:
        proc = subprocess.run([python, "-m", "swebench.harness.run_evaluation",
                               "-d", dataset, "-i", iid, "-p", str(preds), "--run_id", run_id,
                               "--max_workers", "1", "--report_dir", str(out)],
                              cwd=out, capture_output=True, timeout=cfg.grade_timeout_s)
    except subprocess.TimeoutExpired:
        return {"graded": False, "error": "grade_timeout"}
    (out / "grade.log").write_bytes(proc.stdout[-20000:] + proc.stderr[-20000:])
    report = out / "logs" / "run_evaluation" / run_id / "pi-docker" / iid / "report.json"
    if not report.exists():
        return {"graded": False, "error": "grade_no_report"}
    data = json.loads(report.read_text()).get(iid, {})
    status = data.get("tests_status", {})
    count = lambda group, key: len(status.get(group, {}).get(key, []))
    return {"graded": True, "resolved": bool(data.get("resolved")),
            "fail_to_pass": {"passed": count("FAIL_TO_PASS", "success"), "failed": count("FAIL_TO_PASS", "failure")},
            "pass_to_pass": {"passed": count("PASS_TO_PASS", "success"), "failed": count("PASS_TO_PASS", "failure")}}


def run(cfg: RunConfig, api_key: str | None = None) -> dict:
    manifest = json.loads(cfg.manifest.read_text())
    iid = manifest["instance_id"]
    out = cfg.output_dir.absolute()
    out.mkdir(parents=True, exist_ok=True)
    host_cwd, agent_dir = out / "host-cwd", out / "agent"
    host_cwd.mkdir(exist_ok=True)
    summary: dict = {"instance_id": iid, "config": {k: str(v) for k, v in asdict(cfg).items()}, "error": None}
    start = time.monotonic()
    patch = stashed = ""
    gateway: dict[str, Any] | None = None
    summary["compaction_strategy"] = strategy_fingerprint(cfg.compaction_strategy)
    if cfg.router_config:
        summary["router_config_sha256"] = hashlib.sha256(Path(cfg.router_config).read_bytes()).hexdigest()
    with (gateway_session(cfg, out, f"{iid}-{secrets.token_hex(6)}", api_key or "")
          if cfg.gateway_provider or cfg.router_config else _null()) as gateway:
        if gateway:
            from dataclasses import replace
            cfg = replace(cfg, base_url=gateway["origin"] + "/v1", api_key_env="ROUTING_GATEWAY_TOKEN")
        write_agent_dir(agent_dir, cfg)
        write_settings(host_cwd, cfg)
        try:
            ensure_image(manifest["image"])
            with Sandbox(SandboxConfig(image=manifest["image"], workdir=manifest.get("workdir", "/testbed"),
                                       labels={"routing_experiment.instance": iid})) as sandbox:
                summary["audit"] = audit_repo(sandbox, manifest["base_commit"])
                if not summary["audit"]["head_matches"] or summary["audit"]["later_commits"]:
                    raise SandboxError("audit_failed")
                events: list[dict] = []
                try:
                    session_dir = out / "sessions" if gateway else None
                    with PiRpc(pi_command(cfg, session_dir), host_cwd, cfg.timeout_s,
                               pi_env(cfg, agent_dir, sandbox.name, manifest, gateway)) as pi:
                        _, events = pi.command("prompt", message=PROMPT.format(**manifest))
                except TimeoutError:
                    summary["error"] = "agent_timeout"
                except RuntimeError:
                    summary["error"] = "agent_failed"
                summary["agent"] = usage_from_events(events)
                if summary["error"] is None and summary["agent"]["stop_reason"] == "length":
                    # e.g. a compaction summary hit max_output_tokens and Pi stopped.
                    summary["error"] = "agent_output_truncated"
                elif summary["error"] is None and summary["agent"]["stop_reason"] == "error":
                    # Pi gave up on a request (e.g. an upstream 402/5xx after its retries).
                    summary["error"] = "agent_error"
                elif summary["error"] is None and summary["agent"]["stop_reason"] == "aborted":
                    # e.g. a strategy extension aborted after repeated failed compactions.
                    summary["error"] = "agent_aborted"
                if not sandbox.running():
                    raise SandboxError("container_died")
                patch = sandbox.export_diff()
                stashed = sandbox.export_stash()
        except SandboxError as exc:
            summary["error"] = exc.code
    if gateway:
        summary["billing"] = billing_summary(out, gateway["client"], gateway["limits"]())
        if summary["error"] in (None, "agent_error"):  # a cut-off run must not look like a finished one
            if summary["billing"].get("cost_limit_reached"):
                summary["error"] = "cost_limit_reached"
            elif summary["billing"].get("request_limit_reached"):
                summary["error"] = "request_limit_reached"
    summary["agent_wall_s"] = round(time.monotonic() - start, 1)
    (out / "model.patch").write_text(patch)
    paths = changed_paths(patch)
    summary["patch"] = {"bytes": len(patch.encode()), "files": paths,
                        "test_files_touched": [p for p in paths if TEST_PATH.search(p)]}
    if stashed:
        (out / "stashed.patch").write_text(stashed)
    summary["stashed_patch_bytes"] = len(stashed.encode())
    gradable = summary["error"] in (None, "agent_timeout", "agent_output_truncated", "agent_aborted",
                                    "cost_limit_reached", "request_limit_reached")
    if cfg.grade and patch and gradable:
        summary["grade"] = grade(cfg, iid, manifest["dataset"], patch, out)
    elif cfg.grade and stashed and not patch and gradable:
        # Diagnostic only: the official result is the empty working-tree diff.
        summary["grade_stashed"] = grade(cfg, iid, manifest["dataset"], stashed, out / "stashed-grade")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


@contextmanager
def _null() -> Iterator[None]:
    yield None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--provider", default="openrouter", help="Pi provider name in models.json")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", help="external localhost endpoint (mock); omit with --gateway-provider")
    ap.add_argument("--api-key-env", default="ROUTING_GATEWAY_TOKEN", help="env var holding the endpoint key")
    ap.add_argument("--gateway-provider", help="BILLABLE: in-process gateway pinned to this OpenRouter endpoint")
    ap.add_argument("--router-config", type=Path,
                    help="BILLABLE: in-process gateway driven by this compaction-aware router config")
    ap.add_argument("--max-usd", type=Decimal, help="per-run dollar cap (required with --gateway-provider)")
    ap.add_argument("--max-requests", type=int, default=1000)
    ap.add_argument("--env-file", type=Path, help="local .env containing OPENROUTER_API_KEY")
    ap.add_argument("--pi-bin", default="pi")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--context-window", type=int, default=32768)
    ap.add_argument("--reserve-tokens", type=int, default=4500)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--summary-max-words", type=int, default=1500,
                    help="gateway mode: ask compaction summaries to stay under this many words (0: off)")
    ap.add_argument("--compaction-strategy", choices=list(STRATEGIES), default="pi-default",
                    help="compaction strategy (Pi extension in pi_strategies/; pi-default = built-in)")
    ap.add_argument("--keep-recent-tokens", type=int, default=0)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--swebench-python")
    args = ap.parse_args(argv)
    if args.grade and not args.swebench_python:
        ap.error("--grade needs --swebench-python")
    key = None
    if args.gateway_provider and args.router_config:
        ap.error("--gateway-provider and --router-config are exclusive")
    if args.gateway_provider or args.router_config:
        if args.base_url:
            ap.error("--base-url and gateway mode are exclusive")
        if args.max_usd is None or args.max_usd <= 0:
            ap.error("gateway mode needs a positive --max-usd")
        from routing_experiment.calibration import load_key
        key = load_key(args.env_file)
        if not key:
            ap.error("set OPENROUTER_API_KEY or provide --env-file")
    elif not args.base_url or not re.match(r"^http://127\.0\.0\.1:\d+/", args.base_url):
        ap.error("give --gateway-provider or --router-config, or a localhost --base-url (a mock)")
    cfg = RunConfig(args.manifest, args.output_dir, args.provider, args.model, args.base_url or "",
                    args.api_key_env, args.pi_bin, args.timeout, args.context_window, args.reserve_tokens,
                    max_output_tokens=args.max_output_tokens, grade=args.grade,
                    swebench_python=args.swebench_python,
                    gateway_provider=args.gateway_provider, router_config=args.router_config,
                    max_usd=args.max_usd, max_requests=args.max_requests,
                    summary_max_words=args.summary_max_words,
                    compaction_strategy=args.compaction_strategy, keep_recent_tokens=args.keep_recent_tokens)
    summary = run(cfg, key)
    brief = {k: summary.get(k) for k in ("instance_id", "error", "agent", "patch", "grade")}
    if "billing" in summary:
        brief["billing"] = {k: v for k, v in summary["billing"].items() if k != "calls"}
    print(json.dumps(brief, indent=2))
    return 0 if summary["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
