"""Export SWE-bench instance manifests for the Docker agent runner.

Run with the separate swebench venv (the run harness itself stays stdlib):

  ../.venv-swebench/bin/python -m routing_experiment.swebench_prep \
      --ids-file ../swebench-runs/starter15.txt --output routing_experiment/swebench_manifests

Each manifest holds what the agent may see (problem statement) and what the
runner needs (image, base commit, test lists). The gold patch and test patch are
deliberately left out, so nothing in a manifest can leak the fix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FIELDS = ("instance_id", "repo", "version", "base_commit", "problem_statement", "difficulty")


def manifest(instance: dict, image: str, dataset: str) -> dict:
    out = {k: instance.get(k) for k in FIELDS}
    out.update({
        "schema": "swebench_manifest/v1",
        "dataset": dataset,
        "image": image,
        "workdir": "/testbed",
        "prelude": "source /opt/miniconda3/bin/activate && conda activate testbed",
        "FAIL_TO_PASS": _list(instance.get("FAIL_TO_PASS")),
        "PASS_TO_PASS": _list(instance.get("PASS_TO_PASS")),
    })
    return out


def _list(value) -> list[str]:
    return json.loads(value) if isinstance(value, str) else list(value or [])


def main(argv: list[str] | None = None) -> int:
    from swebench.harness.utils import load_swebench_dataset  # type: ignore

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="SWE-bench/SWE-bench_Verified")
    ap.add_argument("--ids-file", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    ids = [line.strip() for line in args.ids_file.read_text().splitlines() if line.strip()]
    rows = {r["instance_id"]: r for r in load_swebench_dataset(args.dataset, "test", ids)}
    missing = sorted(set(ids) - set(rows))
    if missing:
        raise SystemExit(f"not in dataset: {', '.join(missing)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for iid in ids:
        (args.output / f"{iid}.json").write_text(json.dumps(manifest(rows[iid], rows[iid]["image"], args.dataset), indent=2) + "\n")
    print(f"wrote {len(ids)} manifests to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
