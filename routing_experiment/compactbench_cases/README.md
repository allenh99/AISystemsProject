# Public CompactBench pilot cases

These two generated JSON cases are copied from the Apache-2.0 licensed
[CompactBench repository](https://github.com/compactbench/compactbench),
version 0.2.0, commit `b2bb0e2254010e7842801b9101e56fd9a6542615`:

- `tests/fixtures/cases/buried_constraint_starter_v1_seed42_medium.json`
- `tests/fixtures/cases/decision_override_starter_v1_seed42_medium.json`

The upstream license text is included as [`LICENSE`](LICENSE).

They are a tiny public practice subset, not the hidden ranked benchmark. The
runner sends only `transcript.turns[*].role/content` to Pi; tags, ground truth,
and expected answers remain local for scoring.

To try a different public case, generate JSON with CompactBench 0.2.0:

```sh
compactbench generate --template entity_confusion_starter_v1 \
  --seed 43 --difficulty medium --output /tmp/my-compactbench-cases/entity.json
```

Pass the directory to `python3 -m routing_experiment.compactbench_pi --cases-dir`.
This generator is an optional external tool; the two bundled cases require no
extra Python package.
