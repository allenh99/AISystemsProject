"""Phase 1 paired continuations: provider switching cost before vs after Pi compaction.

For each repeat, one Pi session is warmed on provider A through a pinned gateway.
The session file is copied before compaction, then compacted once on A and copied
again. From each checkpoint, the same continuation prompt is sent once to A and
once to B, each through a fresh gateway pinned to that provider:

    pre_stay_A     warm A, no compaction, continue on A
    pre_switch_B   warm A, no compaction, continue on B
    post_stay_A    same compacted state, continue on A
    post_switch_B  same compacted state, continue on B

The summary is generated once per repeat, so both post arms share it exactly.
Before warming, each repeat primes A and B with a tiny separate Pi session so
Pi's shared system prompt is equally warm on both providers; otherwise the very
first request B ever sees would also pay for that shared prefix and inflate
whichever switch arm happens to run first.
Every model request goes through routing_experiment.gateway, so the per-arm
journals hold the gateway's usual metadata-only rows and resolved billing.

Without --execute this prints the plan and a list-price estimate only.
"""

from __future__ import annotations

import argparse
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
from typing import Any, Iterator, Mapping, Sequence
from uuid import uuid4

from .compactbench_pi import PiRpc, _assistant_result
from .compaction_matrix import ModelRef, pi_command, write_settings
from .gateway import GatewayServer
from .openrouter import OpenRouterClient
from .policy import FixedPolicy, RequestPrices, load_request_prices
from .reconcile import pending_requests
from .telemetry import Journal, billing_fields, utc_now

ARMS = ("pre_stay_A", "pre_switch_B", "post_stay_A", "post_switch_B")
MARKER_CHARS = 12  # fixed length so markers never change prompt length between repeats
DEFAULT_TEMPLATE = Path(__file__).with_name("pi-models.example.json")
PRIME_PROMPT = "Reply with exactly READY."
CONTINUATION = (
    "Continue the task. In one short sentence, state the value assigned to "
    "LIMIT_00042 in the repository data above. Do not use tools."
)


@dataclass(frozen=True)
class Config:
    model: str  # exact OpenRouter model ID, also what Pi sends
    provider_a: str
    provider_b: str
    repeats: int = 3
    warm_turns: int = 4
    chunk_chars: int = 24000
    keep_recent_tokens: int = 2000
    prime: bool = True
    continuation: str = CONTINUATION
    pi_provider: str = "openrouter"
    pi_bin: str = "pi"
    pi_models_template: Path = DEFAULT_TEMPLATE
    timeout_s: float = 300
    billing_wait_s: float = 10
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    def validate(self) -> None:
        if self.provider_a == self.provider_b:
            raise ValueError("provider A and B must differ")
        if min(self.repeats, self.warm_turns, self.chunk_chars) < 1 or self.keep_recent_tokens < 0:
            raise ValueError("repeats, warm turns, and chunk size must be positive")


def new_marker() -> str:
    return uuid4().hex[:MARKER_CHARS]


def warm_prompt(marker: str, turn: int, chunk_chars: int) -> str:
    """Synthetic repository data with the run-unique marker in every turn.

    The post-compaction prompt is summary + kept recent messages. A marker only in
    the first turn can be summarized away, letting a later repeat's kept messages
    match an earlier repeat's cached prefix on the switch target.
    """
    header = (f"Experiment {marker}. You are reviewing a synthetic repository. Read each part "
              "and reply with exactly READY.\n" if turn == 0 else
              f"Experiment {marker}, part {turn + 1} of the same repository. Reply with exactly READY.\n")
    lines, i = [], turn * (chunk_chars // 60 + 1)
    while sum(map(len, lines)) < chunk_chars:
        lines.append(f"module_{i:05d}.py: LIMIT_{i:05d} = {i * 17}; test_{i:05d} checks that limit.\n")
        i += 1
    return header + "".join(lines)[:chunk_chars]


def arm_order(repeat: int) -> list[str]:
    """Alternate which provider is hit first within each pair; pre arms precede compaction."""
    pre = ["pre_stay_A", "pre_switch_B"]
    post = ["post_stay_A", "post_switch_B"]
    if repeat % 2:
        pre.reverse()
        post.reverse()
    return pre + ["compact"] + post


def write_models_json(agent_dir: Path, template: Path, pi_provider: str, base_url: str) -> None:
    config = json.loads(template.read_text(encoding="utf-8"))
    providers = config.get("providers") or {}
    if pi_provider not in providers:
        raise ValueError(f"{template} has no provider {pi_provider!r}")
    providers[pi_provider]["baseUrl"] = base_url
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "models.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


class Gateway:
    """In-process pinned gateway with its own journal; one per Pi process."""

    def __init__(self, cfg: Config, provider: str, run_id: str, journal_path: Path,
                 token: str, api_key: str) -> None:
        self.journal = Journal(journal_path)
        self.server = GatewayServer(
            ("127.0.0.1", 0), client=OpenRouterClient(api_key, base_url=cfg.openrouter_base_url,
                                                      timeout_s=cfg.timeout_s),
            journal=self.journal, model=cfg.model, provider=provider,
            policy=FixedPolicy(provider), run_id=run_id, token=token)
        self.journal.write("gateway_started", run_id=run_id, model=cfg.model, requested_provider=provider,
                           policy="fixed", port=self.server.server_port, harness="phase1")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def lines(self) -> int:
        with self.journal.lock, Path(self.journal.stream.name).open(encoding="utf-8") as stream:
            return sum(1 for _ in stream)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()  # waits for pending billing lookups
        self.journal.close()


class Harness:
    def __init__(self, cfg: Config, out: Path, api_key: str) -> None:
        cfg.validate()
        out = out.resolve()
        self.cfg, self.out, self.api_key = cfg, out, api_key
        self.token = secrets.token_urlsafe(24)
        self.journals = out / "journals"
        self.snapshots = out / "sessions"  # synthetic prompts only; kept for audit
        self.work = out / "work"
        for path in (self.journals, self.snapshots, self.work):
            path.mkdir(parents=True)
        write_settings(self.work, cfg.keep_recent_tokens)  # auto-compaction off, fixed keep budget

    def pi_env(self, agent_dir: Path) -> dict[str, str]:
        # Pi must reach OpenRouter only through the gateway; never hand it the real key.
        env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "PI_COMPACTOR_MODEL")}
        env.update(PI_CODING_AGENT_DIR=str(agent_dir), ROUTING_GATEWAY_TOKEN=self.token)
        if self.cfg.pi_provider == "openrouter":
            # Pi checks the built-in provider's key before applying models.json.
            # The gateway token satisfies that check without exposing the real key.
            env["OPENROUTER_API_KEY"] = self.token
        return env

    def pi(self, gateway: Gateway, name: str, session_args: Sequence[str]) -> PiRpc:
        agent_dir = self.work / "agents" / name
        write_models_json(agent_dir, self.cfg.pi_models_template, self.cfg.pi_provider, gateway.base_url)
        command = pi_command(self.cfg.pi_bin, ModelRef(self.cfg.pi_provider, self.cfg.model), session_args, None)
        return PiRpc(command, self.work, self.cfg.timeout_s, self.pi_env(agent_dir))

    def gateway(self, provider: str, run_id: str) -> Gateway:
        return Gateway(self.cfg, provider, run_id, self.journals / f"{run_id}.jsonl", self.token, self.api_key)

    def continue_from(self, snapshot: Path, arm: str, repeat_id: str) -> dict[str, Any]:
        provider = self.cfg.provider_b if arm.endswith("_B") else self.cfg.provider_a
        run_id = f"{repeat_id}-{arm}"
        copy = self.snapshots / f"{run_id}.jsonl"
        shutil.copy2(snapshot, copy)
        gateway = self.gateway(provider, run_id)
        try:
            with self.pi(gateway, run_id, ["--session", str(copy)]) as pi:
                _, events = pi.command("prompt", message=self.cfg.continuation)
                _assistant_result(events)
        finally:
            gateway.close()
        return {"arm": arm, "run_id": run_id, "requested_provider": provider}

    def run_repeat(self, index: int) -> dict[str, Any]:
        cfg = self.cfg
        marker = new_marker()
        repeat_id = f"r{index:02d}-{marker}"
        order = arm_order(index)
        warm_id = f"{repeat_id}-warm"
        gateway = self.gateway(cfg.provider_a, warm_id)
        arms: list[dict[str, Any]] = []
        primes = [self.prime(provider, f"{repeat_id}-prime_{label}")
                  for label, provider in (("A", cfg.provider_a), ("B", cfg.provider_b))] if cfg.prime else []
        try:
            with self.pi(gateway, warm_id, ["--session-dir", str(self.work / "sessions" / repeat_id)]) as pi:
                for turn in range(cfg.warm_turns):
                    _, events = pi.command("prompt", message=warm_prompt(marker, turn, cfg.chunk_chars))
                    _assistant_result(events)
                pre = self._snapshot(pi, f"{repeat_id}-pre")
                for step in order:
                    if step == "compact":
                        before = gateway.lines()
                        response, _ = pi.command("compact")
                        data = response.get("data") or {}
                        if not isinstance(data.get("summary"), str):
                            raise RuntimeError("compaction returned no summary")
                        compaction = {"journal_lines": [before, gateway.lines()],
                                      "tokens_before": data.get("tokensBefore"),
                                      "estimated_tokens_after": data.get("estimatedTokensAfter"),
                                      "summary_chars": len(data["summary"])}
                        post = self._snapshot(pi, f"{repeat_id}-post")
                    elif step.startswith("pre_"):
                        arms.append(self.continue_from(pre, step, repeat_id))
                    else:
                        arms.append(self.continue_from(post, step, repeat_id))
        finally:
            gateway.close()
        return {"repeat": index, "repeat_id": repeat_id, "marker": marker, "order": order,
                "prime_run_ids": primes, "warm_run_id": warm_id, "compaction": compaction, "arms": arms}

    def prime(self, provider: str, run_id: str) -> str:
        """Fresh, marker-free session: warms only the prefix every Pi request shares."""
        gateway = self.gateway(provider, run_id)
        try:
            with self.pi(gateway, run_id, ["--session-dir", str(self.work / "sessions" / run_id)]) as pi:
                _, events = pi.command("prompt", message=PRIME_PROMPT)
                _assistant_result(events)
        finally:
            gateway.close()
        return run_id

    def _snapshot(self, pi: PiRpc, name: str) -> Path:
        state, _ = pi.command("get_state")
        session_file = (state.get("data") or {}).get("sessionFile")
        if not session_file or not Path(session_file).is_file():
            raise RuntimeError("Pi did not persist a session file; cannot fork the checkpoint")
        target = self.snapshots / f"{name}.jsonl"
        shutil.copy2(session_file, target)
        return target


# ---------------------------------------------------------------------------
# Journal analysis (no prompts; joins gateway rows by request_id)
# ---------------------------------------------------------------------------

def read_journal(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def requests(rows: Sequence[Mapping[str, Any]], start: int = 0, stop: int | None = None,
             extra_billing: Sequence[Mapping[str, Any]] = ()) -> list[dict[str, Any]]:
    """One record per finished request, merged with its billing row (resolved rows win)."""
    billing: dict[str, Mapping[str, Any]] = {}
    for r in [*rows, *extra_billing]:
        if r.get("event") == "billing" and (r["request_id"] not in billing or r.get("billing_status") == "resolved"):
            billing[r["request_id"]] = r
    result = []
    for row in rows[start:stop]:
        if row.get("event") != "request_finished":
            continue
        bill = billing.get(row["request_id"], {})
        dispatch, first = row.get("dispatch_s"), row.get("first_delta_s")
        result.append({
            "request_id": row["request_id"], "status": row.get("status"),
            "requested_provider": row.get("requested_provider"),
            "actual_provider": bill.get("actual_provider"), "actual_model": bill.get("actual_model"),
            "prompt_tokens": row.get("prompt_tokens"), "cached_tokens": row.get("cached_tokens"),
            "cache_write_tokens": row.get("cache_write_tokens"),
            "completion_tokens": row.get("completion_tokens"),
            "cost_usd": bill.get("cost_usd"), "billing_status": bill.get("billing_status", "pending"),
            "upstream_to_first_delta_s": first - dispatch if first is not None and dispatch is not None else None,
            "response_time_s": row.get("response_time_s"),
        })
    return result


def _dec(value: Any) -> Decimal | None:
    return Decimal(str(value)) if value is not None else None


def _diff(a: Any, b: Any) -> str | None:
    """b - a, or None when either side is unknown. Unknown is never zero."""
    x, y = _dec(a), _dec(b)
    return str(y - x) if x is not None and y is not None else None


def _uncached(row: Mapping[str, Any]) -> int | None:
    if row.get("prompt_tokens") is None or row.get("cached_tokens") is None:
        return None
    return row["prompt_tokens"] - row["cached_tokens"]


def summarize_repeat(record: Mapping[str, Any], journals: Path,
                     extra_billing: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    problems: list[str] = []
    warm_rows = read_journal(journals / f"{record['warm_run_id']}.jsonl")
    lo, hi = record["compaction"]["journal_lines"]
    compaction_requests = requests(warm_rows, lo, hi, extra_billing)
    warm_requests = requests(warm_rows, 0, lo, extra_billing)
    arms: dict[str, dict[str, Any]] = {}
    for arm in record["arms"]:
        found = requests(read_journal(journals / f"{arm['run_id']}.jsonl"), extra_billing=extra_billing)
        if len(found) != 1:
            problems.append(f"{arm['arm']}: expected 1 request, found {len(found)}")
        row = found[0] if found else {}
        if row and row["status"] != "completed":
            problems.append(f"{arm['arm']}: request status {row['status']}")
        if row and row["actual_provider"] is None:
            problems.append(f"{arm['arm']}: actual provider unresolved")
        arms[arm["arm"]] = {**row, "uncached_tokens": _uncached(row) if row else None}

    def penalty(stage: str) -> dict[str, Any]:
        stay, switch = arms.get(f"{stage}_stay_A", {}), arms.get(f"{stage}_switch_B", {})
        return {"cost_usd": _diff(stay.get("cost_usd"), switch.get("cost_usd")),
                "uncached_tokens": _diff(stay.get("uncached_tokens"), switch.get("uncached_tokens")),
                "cached_tokens": _diff(stay.get("cached_tokens"), switch.get("cached_tokens"))}

    pre, post = penalty("pre"), penalty("post")
    stay_pre, stay_post = arms.get("pre_stay_A", {}), arms.get("post_stay_A", {})
    post_fraction = (stay_post["cached_tokens"] / stay_post["prompt_tokens"]
                     if stay_post.get("cached_tokens") is not None and stay_post.get("prompt_tokens") else None)
    prime_requests = [r for rid in record.get("prime_run_ids", [])
                      for r in requests(read_journal(journals / f"{rid}.jsonl"), extra_billing=extra_billing)]
    return {
        "repeat": record["repeat"], "repeat_id": record["repeat_id"], "order": record["order"],
        "prime": {"requests": len(prime_requests), "cost_usd": _sum(r["cost_usd"] for r in prime_requests)},
        "warm": {"requests": len(warm_requests),
                 "last_cached_tokens": warm_requests[-1]["cached_tokens"] if warm_requests else None,
                 "cost_usd": _sum(r["cost_usd"] for r in warm_requests)},
        "compaction": {**{k: v for k, v in record["compaction"].items() if k != "journal_lines"},
                       "requests": len(compaction_requests),
                       "cost_usd": _sum(r["cost_usd"] for r in compaction_requests)},
        "arms": arms,
        "switch_penalty": {"pre": pre, "post": post,
                           "post_minus_pre_cost_usd": _diff(pre["cost_usd"], post["cost_usd"])},
        "h1": {"post_stay_cached_fraction": post_fraction,
               "pre_stay_cached_tokens": stay_pre.get("cached_tokens"),
               "post_stay_cached_tokens": stay_post.get("cached_tokens")},
        "problems": problems,
    }


def _sum(values: Iterator[Any] | Sequence[Any]) -> str | None:
    items = list(values)
    if not items or any(v is None for v in items):
        return None  # one unresolved charge makes the total unknown
    return str(sum(Decimal(str(v)) for v in items))


def aggregate(repeats: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pairs = [(r["switch_penalty"]["pre"]["cost_usd"], r["switch_penalty"]["post"]["cost_usd"]) for r in repeats]
    complete = [(Decimal(a), Decimal(b)) for a, b in pairs if a is not None and b is not None]
    smaller = sum(1 for a, b in complete if b < a)
    return {"repeats": len(repeats), "repeats_with_both_penalties": len(complete),
            "post_penalty_smaller_count": smaller,
            "median_pre_penalty_usd": _median([a for a, _ in complete]),
            "median_post_penalty_usd": _median([b for _, b in complete]),
            "repeats_with_problems": sum(1 for r in repeats if r["problems"]),
            "total_cost_usd": _sum(c for r in repeats for c in _repeat_costs(r))}


def _repeat_costs(r: Mapping[str, Any]) -> list[Any]:
    prime = [r["prime"]["cost_usd"]] if r["prime"]["requests"] else []
    return [*prime, r["warm"]["cost_usd"], r["compaction"]["cost_usd"], *(a.get("cost_usd") for a in r["arms"].values())]


def _median(values: list[Decimal]) -> str | None:
    if not values:
        return None
    s, n = sorted(values), len(values)
    return str(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


# ---------------------------------------------------------------------------
# Dry-run estimate
# ---------------------------------------------------------------------------

PI_SYSTEM_TOKENS = 600  # Pi's prompt with --no-tools, measured offline (~2.4k chars)


def estimate(cfg: Config, prices: Mapping[str, RequestPrices] | None,
             summary_tokens: int = 900, reply_tokens: int = 40) -> dict[str, Any]:
    """List-price upper bound: no cache discount, chars/4 tokens, 2 summary calls per compaction."""
    chunk = cfg.chunk_chars // 4 + 30
    warm_inputs = [PI_SYSTEM_TOKENS + chunk * (t + 1) + reply_tokens * t for t in range(cfg.warm_turns)]
    pre_context = warm_inputs[-1] + reply_tokens + 60
    post_context = PI_SYSTEM_TOKENS + summary_tokens + min(cfg.keep_recent_tokens, pre_context) + 60
    calls = {"A": [(i, reply_tokens) for i in warm_inputs] + [(pre_context, summary_tokens)] * 2 +
                  [(pre_context, reply_tokens), (post_context, reply_tokens)],
             "B": [(pre_context, reply_tokens), (post_context, reply_tokens)]}
    if cfg.prime:
        for side in calls.values():
            side.append((PI_SYSTEM_TOKENS + 10, reply_tokens))
    per_repeat = {"requests": sum(map(len, calls.values())),
                  "input_tokens": sum(i for c in calls.values() for i, _ in c),
                  "output_tokens": sum(o for c in calls.values() for _, o in c)}
    cost = None
    if prices is not None:
        def price(slug: str, items: list[tuple[int, int]]) -> Decimal:
            p = prices[slug]
            return sum((i * p.input + o * p.output + p.request for i, o in items), Decimal(0))
        cost = str((price(cfg.provider_a, calls["A"]) + price(cfg.provider_b, calls["B"])) * cfg.repeats)
    return {"per_repeat": per_repeat, "repeats": cfg.repeats,
            "requests": per_repeat["requests"] * cfg.repeats,
            "input_tokens": per_repeat["input_tokens"] * cfg.repeats,
            "list_price_upper_bound_usd": cost,
            "assumptions": "chars/4 tokens, no cache discount, built-in compaction makes up to 2 summary calls"}


def billing_rows(out: Path) -> list[dict[str, Any]]:
    """Billing journals written by reconcile.py (or the automatic pass) under OUT/billing."""
    return [row for path in sorted((out / "billing").glob("*.jsonl")) for row in read_journal(path)]


def reconcile_pending(out: Path, client: OpenRouterClient, name: str) -> int:
    """Read-only metadata lookups for still-pending charges; never replays a generation."""
    pending = pending_requests(sorted((out / "journals").glob("*.jsonl")) + sorted((out / "billing").glob("*.jsonl")))
    if not pending:
        return 0
    with Journal(out / "billing" / f"{name}.jsonl") as journal:
        for row in pending.values():
            gid = row.get("generation_id")
            try:
                metadata = client.generation_metadata(gid) if gid else {}
            except Exception:  # e.g. RemoteDisconnected escapes OpenRouterClient; stay pending
                metadata = {}
            journal.write("billing", **row, **billing_fields(metadata))
    return len(pending)


def summarize_dir(out: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in (out / "repeats.jsonl").read_text(encoding="utf-8").splitlines() if line]
    extra = billing_rows(out)
    summaries = [summarize_repeat(r, out / "journals", extra) for r in records if "error" not in r]
    return {"aggregate": aggregate(summaries), "repeats": summaries,
            "failed_repeats": [r for r in records if "error" in r]}


def _pi_version(pi_bin: str) -> str | None:
    try:
        return subprocess.run([pi_bin, "--version"], capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


REPO_ROOT = Path(__file__).resolve().parent.parent


def portable_path(path: str | Path) -> str:
    """Repo-relative path, or just the file name; manifests are shared, home paths are not."""
    p = Path(path)
    if not p.is_absolute():
        return str(p)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return p.name


def build_manifest(cfg: Config) -> dict[str, Any]:
    config = {k: v for k, v in cfg.__dict__.items() if k != "continuation"}
    config["pi_bin"] = portable_path(cfg.pi_bin)
    config["pi_models_template"] = portable_path(cfg.pi_models_template)
    return {"created": utc_now(), "harness_commit": _git_commit(), "pi_version": _pi_version(cfg.pi_bin),
            "config": config,
            "pi_models_template_sha256": hashlib.sha256(Path(cfg.pi_models_template).read_bytes()).hexdigest(),
            "continuation_prompt": cfg.continuation,
            "compaction_settings": {"enabled": False, "keepRecentTokens": cfg.keep_recent_tokens,
                                    "trigger": "manual RPC compact"},
            "arms": list(ARMS), "estimate": estimate(cfg, None)}


def run(cfg: Config, out: Path, api_key: str) -> dict[str, Any]:
    if out.exists():
        raise FileExistsError(f"{out} exists; use a fresh output directory")
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(build_manifest(cfg), indent=2), encoding="utf-8")
    harness = Harness(cfg, out, api_key)
    (out / "billing").mkdir()
    with (out / "repeats.jsonl").open("x", encoding="utf-8") as log:
        for index in range(cfg.repeats):
            try:
                record = harness.run_repeat(index)
            except Exception as exc:  # keep earlier repeats; report the failure
                record = {"repeat": index, "error": f"{type(exc).__name__}: {exc}"}
            log.write(json.dumps(record) + "\n")
            log.flush()
    client = OpenRouterClient(api_key, base_url=cfg.openrouter_base_url, timeout_s=cfg.timeout_s)
    if pending_requests(sorted(harness.journals.glob("*.jsonl"))):
        time.sleep(cfg.billing_wait_s)  # generation metadata often lags the response
        reconcile_pending(out, client, "auto-01")
    summary = summarize_dir(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="Exact OpenRouter model ID served by both providers")
    parser.add_argument("--provider-a", help="Exact endpoint tag for the warm provider")
    parser.add_argument("--provider-b", help="Exact endpoint tag for the switch target")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warm-turns", type=int, default=4)
    parser.add_argument("--chunk-chars", type=int, default=24000, help="Characters of synthetic data per warm turn")
    parser.add_argument("--keep-recent-tokens", type=int, default=2000)
    parser.add_argument("--no-prime", action="store_true",
                        help="Skip warming the shared Pi system prompt on both providers")
    parser.add_argument("--pricing-manifest", type=Path, help="Feasibility manifest.json for the estimate")
    parser.add_argument("--pi-bin", default="pi")
    parser.add_argument("--pi-provider", default="openrouter", help="Provider name in the Pi models template")
    parser.add_argument("--pi-models-template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--timeout-seconds", type=float, default=300)
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase1-01"))
    parser.add_argument("--billing-wait-seconds", type=float, default=10)
    parser.add_argument("--execute", action="store_true", help="Make billable requests")
    parser.add_argument("--summarize", type=Path, metavar="DIR",
                        help="Recompute DIR/summary-reconciled.json, including DIR/billing/*.jsonl; no requests")
    args = parser.parse_args(argv)
    if args.summarize:
        summary = summarize_dir(args.summarize)
        (args.summarize / "summary-reconciled.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary["aggregate"], indent=2))
        return
    if not (args.model and args.provider_a and args.provider_b):
        parser.error("--model, --provider-a, and --provider-b are required unless --summarize is used")
    cfg = Config(model=args.model, provider_a=args.provider_a, provider_b=args.provider_b,
                 repeats=args.repeats, warm_turns=args.warm_turns, chunk_chars=args.chunk_chars,
                 keep_recent_tokens=args.keep_recent_tokens, prime=not args.no_prime, pi_provider=args.pi_provider,
                 pi_bin=args.pi_bin, pi_models_template=args.pi_models_template,
                 timeout_s=args.timeout_seconds, billing_wait_s=args.billing_wait_seconds)
    try:
        cfg.validate()
        prices = load_request_prices(args.pricing_manifest, cfg.model) if args.pricing_manifest else None
        if prices is not None and not {cfg.provider_a, cfg.provider_b} <= prices.keys():
            raise ValueError("pricing manifest does not contain both providers")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(estimate(cfg, prices), indent=2))
    if not args.execute:
        print("Dry run only. Add --execute to make billable requests.")
        return
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        parser.error("set OPENROUTER_API_KEY")
    summary = run(cfg, args.output_dir, key)
    print(json.dumps(summary["aggregate"], indent=2))
    if summary["failed_repeats"] or summary["aggregate"]["repeats_with_problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
