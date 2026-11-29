# CompactBench v0.3 public cases (medium, seed 42)

Generated on 2026-11-20 with the Apache-2.0 [CompactBench](https://github.com/compactbench/compactbench)
package, version **0.3.0** (license copied to [`LICENSE`](LICENSE)). These come
from the public generator, not the hidden ranked set.

```sh
for f in buried_constraint conditional_scope decision_override entity_confusion \
         numeric_precision provenance_authority reference_resolution task_continuity; do
  compactbench generate -f $f --seed 42 --difficulty medium -o ${f}_medium_s42.json
done
```

Each case has 4 cycles (an opening segment of about 5k tokens, then 3 drift
segments of about 1.8k tokens) and 2 to 11 probes per cycle. Probes are
single-choice, select-all, or exact-value questions, scored mechanically by
CompactBench's `score_probe`. No LLM judge is involved.

The v0.3 format (`cycles[].turns/probes`) is **not** the v0.2 format in
`../compactbench_cases/` (`transcript` / `evaluation_items`). `compactbench_pi.py`
reads only v0.2; `compaction_matrix.py` reads only v0.3.

To make harder or longer cases, use `--difficulty hard` (~16k-token opening,
4 drift cycles) or `elite` (~32k). Use `-f mixed` for every family in one
conversation. Rerun the dry-run estimate before executing.
