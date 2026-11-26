# Compaction-Aware Provider Switching

This repository holds a cost-first experiment skeleton for comparing language models or two providers serving the same model. It is based on the [experiment plan](compaction-aware-routing-experiment-plan.md).

Start with the [routing experiment README](routing_experiment/README.md) for the CLI, code entry points, and current limits. The package uses Python's standard library. It includes request replay, endpoint feasibility probes, and a streaming local gateway for Pi with provider pinning and asynchronous billing logs. A separate CompactBench pilot drives manual Pi compaction. Automatic compaction-aware switching and coding-task grading are not connected yet.

See [provider checks and gateway setup](routing_experiment/README.md#provider-feasibility-check) for the new commands and an isolated Pi configuration.

Run the offline checks:

```sh
python3 -m unittest discover -s routing_experiment -t . -v
python3 -m routing_experiment \
  --scenarios routing_experiment/example_scenarios.json \
  --model-a AUTHOR/MODEL_A --model-b AUTHOR/MODEL_B \
  --output /tmp/routing-results.json
```
