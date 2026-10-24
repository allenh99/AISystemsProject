# Compaction-Aware Provider Switching

This repository holds a cost-first experiment skeleton for comparing language models or two providers serving the same model. It is based on the [experiment plan](compaction-aware-routing-experiment-plan.md).

Start with the [routing experiment README](routing_experiment/README.md) for the CLI, code entry points, and current limits. The package uses Python's standard library. It can replay supplied request snapshots through OpenRouter and calculate baseline cost, cache reuse, and A/B differences. It does not yet drive Pi or trigger a live compaction.

Run the offline checks:

```sh
python3 -m unittest routing_experiment.test_experiment -v
python3 -m routing_experiment \
  --scenarios routing_experiment/example_scenarios.json \
  --model-a AUTHOR/MODEL_A --model-b AUTHOR/MODEL_B \
  --output /tmp/routing-results.json
```
