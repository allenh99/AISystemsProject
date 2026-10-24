"""Experiment model, baseline calculation, and two-candidate comparison.

The runner replays explicit request snapshots. It does not claim to run Pi,
compact a live session, or grade a repository-level coding task. A Pi harness
can implement the same Transport protocol later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from statistics import mean
from typing import Any, Callable, Mapping, Protocol, Sequence
from uuid import uuid4


@dataclass(frozen=True)
class Candidate:
    """One model, optionally pinned to one OpenRouter provider endpoint."""

    label: str
    model_id: str
    provider_slug: str | None = None

    def __post_init__(self) -> None:
        if not self.label.strip() or not self.model_id.strip():
            raise ValueError("candidate label and model_id must be nonempty")
        if self.provider_slug is not None and not self.provider_slug.strip():
            raise ValueError("provider_slug must be nonempty when supplied")


@dataclass(frozen=True)
class RequestStep:
    """A complete request snapshot; phase is an analysis label, not a mutation."""

    phase: str
    messages: tuple[Mapping[str, Any], ...]
    kind: str = "agent"
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.phase or not self.kind or not self.messages:
            raise ValueError("each step needs a phase, kind, and messages")
        if not isinstance(self.messages[0].get("content"), str):
            raise ValueError("the first message must have text content for run isolation")


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    steps: tuple[RequestStep, ...]

    def __post_init__(self) -> None:
        if not self.scenario_id.strip() or not self.steps:
            raise ValueError("scenario_id and steps must be nonempty")


@dataclass(frozen=True)
class Generation:
    """One provider request. None means a field was not reported."""

    generation_id: str | None
    actual_model: str | None
    actual_provider: str | None
    cost_usd: Decimal | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None
    cache_write_tokens: int | None
    response_time_s: float
    ttft_s: float | None = None
    response_text: str = field(default="", repr=False)


class Transport(Protocol):
    def generate(
        self,
        candidate: Candidate,
        messages: Sequence[Mapping[str, Any]],
        session_id: str,
        options: Mapping[str, Any],
    ) -> Generation: ...


@dataclass(frozen=True)
class ObservedStep:
    phase: str
    kind: str
    generation: Generation


@dataclass(frozen=True)
class Run:
    run_id: str
    pair_id: str
    scenario_id: str
    candidate: Candidate
    repeat: int
    steps: tuple[ObservedStep, ...]
    task_success: bool | None = None

    @property
    def cost_usd(self) -> Decimal | None:
        costs = [step.generation.cost_usd for step in self.steps]
        return sum(costs, Decimal("0")) if all(x is not None for x in costs) else None

    @property
    def response_time_s(self) -> float:
        return sum(step.generation.response_time_s for step in self.steps)


@dataclass(frozen=True)
class Baseline:
    candidate: Candidate
    run_count: int
    mean_cost_usd: Decimal | None
    mean_response_time_s: float
    success_count: int
    success_unknown_count: int
    cache_read_fraction: float | None


@dataclass(frozen=True)
class CacheBoundary:
    """Observed cache-read volume around a labeled compaction boundary.

    This cannot prove that the same cache entry survived; it only compares
    provider-reported reads on adjacent requests.
    """

    pre_cached_tokens: int | None
    post_cached_tokens: int | None
    post_prompt_tokens: int | None
    post_cache_fraction: float | None
    relative_cached_volume: float | None


def calculate_cache_boundary(run: Run) -> CacheBoundary:
    """Use the last pre-compaction and first post-compaction agent request."""

    before = [s.generation for s in run.steps if s.phase == "pre_compaction" and s.kind == "agent"]
    after = [s.generation for s in run.steps if s.phase == "post_compaction" and s.kind == "agent"]
    if not before or not after:
        raise ValueError("run needs pre_compaction and post_compaction agent requests")
    pre = before[-1]
    post = after[0]
    fraction = None
    if post.cached_tokens is not None and post.prompt_tokens:
        fraction = post.cached_tokens / post.prompt_tokens
    relative = None
    if pre.cached_tokens and post.cached_tokens is not None:
        relative = post.cached_tokens / pre.cached_tokens
    return CacheBoundary(
        pre.cached_tokens, post.cached_tokens, post.prompt_tokens, fraction, relative
    )


def calculate_baseline(runs: Sequence[Run]) -> Baseline:
    """Summarize repeated runs of one candidate, including compaction calls.

    Cost and cache metrics stay unknown if *any* required provider field is
    missing. A zero value is never substituted for missing billing metadata.
    """

    if not runs:
        raise ValueError("baseline requires at least one run")
    candidate = runs[0].candidate
    if any(run.candidate != candidate for run in runs):
        raise ValueError("baseline runs must use the same candidate")
    costs = [run.cost_usd for run in runs]
    mean_cost = sum(costs, Decimal("0")) / len(costs) if all(x is not None for x in costs) else None
    generations = [step.generation for run in runs for step in run.steps]
    cache_fraction = None
    if all(g.cached_tokens is not None and g.prompt_tokens is not None for g in generations):
        prompt_total = sum(g.prompt_tokens for g in generations)
        cache_fraction = sum(g.cached_tokens for g in generations) / prompt_total if prompt_total else None
    return Baseline(
        candidate=candidate,
        run_count=len(runs),
        mean_cost_usd=mean_cost,
        mean_response_time_s=mean(run.response_time_s for run in runs),
        success_count=sum(run.task_success is True for run in runs),
        success_unknown_count=sum(run.task_success is None for run in runs),
        cache_read_fraction=cache_fraction,
    )


@dataclass(frozen=True)
class Comparison:
    left: Baseline
    right: Baseline
    cost_difference_usd: Decimal | None  # right - left; negative favors right
    cost_change_percent: Decimal | None  # relative to left
    response_time_difference_s: float  # right - left
    runs: tuple[Run, ...]


def _isolated_messages(
    messages: Sequence[Mapping[str, Any]], marker: str
) -> list[dict[str, Any]]:
    copied = [dict(message) for message in messages]
    copied[0]["content"] = f"Experiment run {marker}.\n" + copied[0]["content"]
    return copied


class ExperimentRunner:
    def __init__(
        self,
        transport: Transport,
        scorer: Callable[[Scenario, Sequence[str]], bool | None] | None = None,
        on_step: Callable[[str, Scenario, Candidate, int, ObservedStep], None] | None = None,
    ) -> None:
        self.transport = transport
        self.scorer = scorer
        self.on_step = on_step

    def _run_once(
        self, candidate: Candidate, scenario: Scenario, repeat: int, marker: str
    ) -> Run:
        session_id = f"{marker}:{candidate.label}"
        observed: list[ObservedStep] = []
        answers: list[str] = []
        for step in scenario.steps:
            result = self.transport.generate(
                candidate,
                _isolated_messages(step.messages, marker),
                session_id,
                step.options,
            )
            item = ObservedStep(step.phase, step.kind, result)
            observed.append(item)
            if self.on_step:
                self.on_step(session_id, scenario, candidate, repeat, item)
            answers.append(result.response_text)
        success = self.scorer(scenario, answers) if self.scorer else None
        return Run(session_id, marker, scenario.scenario_id, candidate, repeat, tuple(observed), success)

    def run_baseline(
        self, candidate: Candidate, scenarios: Sequence[Scenario], repeats: int = 1
    ) -> tuple[Run, ...]:
        """Run one candidate; call calculate_baseline separately for its metric."""

        if not scenarios or repeats < 1:
            raise ValueError("provide scenarios and repeats >= 1")
        return tuple(
            self._run_once(candidate, scenario, repeat, uuid4().hex)
            for scenario in scenarios
            for repeat in range(repeats)
        )

    def compare_two_models(
        self,
        left: Candidate,
        right: Candidate,
        scenarios: Sequence[Scenario],
        repeats: int = 1,
    ) -> Comparison:
        """Interleave two candidates on the same scenarios and run markers.

        Candidates may name different models or the same model at different
        provider endpoints. Model comparisons do not isolate routing effects.
        """

        if left.label == right.label:
            raise ValueError("candidate labels must differ")
        if left.model_id == right.model_id and left.provider_slug == right.provider_slug:
            raise ValueError("candidates must differ by model or provider")
        if not scenarios or repeats < 1:
            raise ValueError("provide scenarios and repeats >= 1")
        runs: list[Run] = []
        for scenario in scenarios:
            for repeat in range(repeats):
                marker = uuid4().hex
                order = (left, right) if repeat % 2 == 0 else (right, left)
                runs.extend(self._run_once(c, scenario, repeat, marker) for c in order)
        left_baseline = calculate_baseline([r for r in runs if r.candidate == left])
        right_baseline = calculate_baseline([r for r in runs if r.candidate == right])
        cost_difference = None
        cost_change = None
        if left_baseline.mean_cost_usd is not None and right_baseline.mean_cost_usd is not None:
            cost_difference = right_baseline.mean_cost_usd - left_baseline.mean_cost_usd
            if left_baseline.mean_cost_usd != 0:
                cost_change = cost_difference / left_baseline.mean_cost_usd * 100
        return Comparison(
            left_baseline,
            right_baseline,
            cost_difference,
            cost_change,
            right_baseline.mean_response_time_s - left_baseline.mean_response_time_s,
            tuple(runs),
        )
