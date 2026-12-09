# Compaction-Aware Provider Switching

This repository holds a cost-first experiment skeleton for comparing language models or two providers serving the same model. The study and its results are written up in the final report, which is submitted separately.

Read the [system overview](docs/system-overview.md) for the architecture, request flow, compaction handling, policies, and how the code supports the experiment.

Start with the [routing experiment README](routing_experiment/README.md) for the CLI, code entry points, and current limits. The Python package uses only the standard library. It includes request replay, endpoint feasibility probes, and a streaming local gateway for Pi with compaction-event synchronization, routing baselines, and asynchronous billing logs. A small TypeScript Pi extension reports compaction; a separate CompactBench pilot drives manual compaction. The adaptive compaction-aware policy is explicitly a stay-on-current-provider placeholder. Coding-task grading remains future work.

See [provider checks and gateway setup](routing_experiment/README.md#provider-feasibility-check) for the new commands and an isolated Pi configuration.

Run the offline checks:

```sh
python3 -m unittest discover -s routing_experiment -t . -v
python3 -m routing_experiment \
  --scenarios routing_experiment/example_scenarios.json \
  --model-a AUTHOR/MODEL_A --model-b AUTHOR/MODEL_B \
  --output /tmp/routing-results.json
```
