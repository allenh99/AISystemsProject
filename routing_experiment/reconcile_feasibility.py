"""Resolve a feasibility run's pending charges and write summary-reconciled.json.

Read-only: it only looks up billing metadata for generations the probes
already made (no new model requests). OpenRouter's /generation lookup lags a
few minutes, so it retries every 30 s until every charge resolves or
--max-wait passes. compare.py and calibration.py need the reconciled report.

  python3 -m routing_experiment.reconcile_feasibility results/feasibility-11 --env-file .env
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .calibration import load_key
from .feasibility import summarize
from .openrouter import OpenRouterClient
from .telemetry import billing_fields


def reconcile(folder: Path, client: OpenRouterClient, max_wait_s: float, poll_s: float = 30,
              log=print) -> dict[str, Any]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    original = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (folder / "probe-results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    finished = {r["request_id"]: dict(r) for r in rows if r["event"] == "request_finished"}
    resolved = {r["request_id"]: r for r in rows if r["event"] == "billing" and r.get("cost_usd") is not None}
    deadline = time.monotonic() + max_wait_s
    while True:
        for rid in [rid for rid, r in finished.items() if rid not in resolved and r.get("generation_id")]:
            try:
                fields = billing_fields(client.generation_metadata(finished[rid]["generation_id"]))
            except Exception:  # lookups 404 until billing lands; keep trying
                fields = {}
            if fields.get("cost_usd") is not None:
                resolved[rid] = {"request_id": rid, **fields}
        log(f"resolved {len(resolved)}/{len(finished)}")
        if all(rid in resolved for rid in finished) or time.monotonic() > deadline:
            break
        time.sleep(poll_s)
    (folder / "billing").mkdir(exist_ok=True)
    with (folder / "billing" / "manual-01.jsonl").open("w", encoding="utf-8") as out:
        for row in resolved.values():
            out.write(json.dumps({"event": "billing", **row}) + "\n")
    summary: dict[str, Any] = {"executed": True, "reconciled_from": "probe-results.jsonl + read-only generation lookups",
                               "endpoints": {}}
    models = set()
    for endpoint in manifest["endpoints"]:
        tag, merged = endpoint["tag"], []
        for rid, r in finished.items():
            if r.get("requested_provider") != tag:
                continue
            b = resolved.get(rid, {})
            merged.append({**r, "actual_provider": b.get("actual_provider"), "actual_model": b.get("actual_model"),
                           "cost_usd": b.get("cost_usd")})
            if b.get("actual_model"):
                models.add(b["actual_model"])
        tool = original["endpoints"][tag]["tool_round_trip"]
        result = summarize(merged, endpoint, None if tool == "unknown" else tool == "pass")
        result["compatibility"] = original["endpoints"][tag].get("compatibility")
        result["error_type"] = original["endpoints"][tag].get("error_type")
        summary["endpoints"][tag] = result
    summary["actual_models"] = sorted(models)
    summary["same_actual_model_across_endpoints"] = len(models) == 1 and all(
        e["billing"] == "pass" for e in summary["endpoints"].values())
    summary["ready_for_cache_study"] = summary["same_actual_model_across_endpoints"] and all(
        all(e[k] == "pass" for k in ("tool_round_trip", "provider_identity", "cache_reads", "billing"))
        for e in summary["endpoints"].values())
    (folder / "summary-reconciled.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--max-wait", type=float, default=900, help="Seconds to keep retrying pending lookups")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args()
    key = load_key(args.env_file)
    if not key:
        parser.error("set OPENROUTER_API_KEY or provide --env-file")
    summary = reconcile(args.folder, OpenRouterClient(key), args.max_wait)
    print(json.dumps({t: {k: e[k] for k in ("tool_round_trip", "provider_identity", "model_identity", "cache_reads",
                                            "billing", "total_cost_usd")} for t, e in summary["endpoints"].items()}, indent=1))
    print("actual models:", summary["actual_models"], "| same:", summary["same_actual_model_across_endpoints"],
          "| ready:", summary["ready_for_cache_study"])


if __name__ == "__main__":
    main()
