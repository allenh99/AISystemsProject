"""Build exercism_long: all 24 Exercism exercises already in task_cases, with hidden tests.

Offline and deterministic; it reads only sibling task cases (same Exercism commit).

- The 12 exercism_hidden exercises are copied as they are (stub, docs, examples,
  hidden tests, reference solution).
- The 12 exercises from exercism_parsing, exercism_structures and exercism_games
  had their full test files visible. Here the full file becomes the hidden test,
  and the visible examples are made with exercism_hidden's documented rule: the
  first k test methods in file order, helpers kept (ast.unparse), where
  k = round(20% of the tests), at least 1, at most 5, and 0 when the exercise
  has only 2 tests. `--check-rule` confirms this rule reproduces
  exercism_hidden's own example files byte for byte.

Usage (from the repo root):
  python3 routing_experiment/task_cases/exercism_long/build.py --check-rule
  python3 routing_experiment/task_cases/exercism_long/build.py --write
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE.parent
HIDDEN_TASK = CASES / "exercism_hidden"
VISIBLE_TASKS = ("exercism_parsing", "exercism_structures", "exercism_games")
OUTPUTS = ("seed", "hidden", "solution", "task.json", "SOURCE.json", "EXERCISM_LICENSE")


def test_names(tree: ast.Module) -> list[str]:
    return [node.name for cls in tree.body if isinstance(cls, ast.ClassDef)
            for node in cls.body if isinstance(node, ast.FunctionDef) and node.name.startswith("test")]


def example_count(total: int) -> int:
    return 0 if total == 2 else max(1, min(5, round(total * 0.2)))


def make_examples(source: str) -> tuple[str | None, int, int]:
    """Return (examples file text or None, examples kept, total tests)."""
    tree = ast.parse(source)
    names = test_names(tree)
    k = example_count(len(names))
    if k == 0:
        return None, 0, len(names)
    keep = set(names[:k])
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            cls.body = [n for n in cls.body
                        if not (isinstance(n, ast.FunctionDef) and n.name.startswith("test") and n.name not in keep)]
            if not cls.body:
                cls.body = [ast.Pass()]
    return ast.unparse(tree), k, len(names)


def check_rule() -> None:
    mismatches = []
    for hidden in sorted((HIDDEN_TASK / "hidden").glob("*_test.py")):
        module = hidden.name[: -len("_test.py")]
        text, _, _ = make_examples(hidden.read_text(encoding="utf-8"))
        existing = HIDDEN_TASK / "seed" / f"{module}_examples_test.py"
        want = existing.read_text(encoding="utf-8") if existing.exists() else None
        if (text is None) != (want is None) or (text is not None and text.strip() != want.strip()):
            mismatches.append(module)
    if mismatches:
        sys.exit(f"rule does not reproduce exercism_hidden examples for: {', '.join(mismatches)}")
    print("rule reproduces all exercism_hidden example files")


def exercise_list(task: Path) -> list[str]:
    return json.loads((task / "SOURCE.json").read_text(encoding="utf-8"))["exercises"]


def build() -> None:
    for name in OUTPUTS:
        if (HERE / name).exists():
            sys.exit(f"{HERE / name} exists; remove the generated files first")
    seed, hidden, solution = HERE / "seed", HERE / "hidden", HERE / "solution"
    for d in (seed / "docs", hidden, solution):
        d.mkdir(parents=True)
    (hidden / "__init__.py").write_text("", encoding="utf-8")
    hidden_source = json.loads((HIDDEN_TASK / "SOURCE.json").read_text(encoding="utf-8"))
    counts: dict[str, dict[str, int]] = {}
    order: list[tuple[str, str]] = []  # (exercise slug, origin task)

    for ex in hidden_source["exercises"]:
        module = ex.replace("-", "_")
        for rel in (f"{module}.py", f"docs/{module}.md", f"{module}_examples_test.py"):
            src = HIDDEN_TASK / "seed" / rel
            if src.exists():
                shutil.copy2(src, seed / rel)
        shutil.copy2(HIDDEN_TASK / "hidden" / f"{module}_test.py", hidden / f"{module}_test.py")
        shutil.copy2(HIDDEN_TASK / "solution" / f"{module}.py", solution / f"{module}.py")
        counts[ex] = dict(hidden_source["hidden_tests"][ex])
        order.append((ex, "exercism_hidden"))

    commits = {hidden_source["commit"]}
    for task_name in VISIBLE_TASKS:
        task = CASES / task_name
        commits.add(json.loads((task / "SOURCE.json").read_text(encoding="utf-8"))["commit"])
        for ex in exercise_list(task):
            module = ex.replace("-", "_")
            shutil.copy2(task / "seed" / f"{module}.py", seed / f"{module}.py")
            shutil.copy2(task / "seed" / "docs" / f"{module}.md", seed / "docs" / f"{module}.md")
            full = task / "seed" / f"{module}_test.py"
            shutil.copy2(full, hidden / f"{module}_test.py")
            text, k, total = make_examples(full.read_text(encoding="utf-8"))
            if text is not None:
                (seed / f"{module}_examples_test.py").write_text(text + "\n", encoding="utf-8")
            shutil.copy2(task / "solution" / f"{module}.py", solution / f"{module}.py")
            counts[ex] = {"hidden": total, "visible_examples": k}
            order.append((ex, task_name))
    if len(commits) != 1:
        sys.exit("source tasks come from different Exercism commits")

    lines = ["# Tasks", "",
             "Solve these exercises in order. Each one has instructions in docs/ and a stub module to implement.",
             "Most have a small file of example tests named <module>_examples_test.py. A larger hidden test suite",
             "grades the result, so follow each instruction exactly, including edge cases and exception messages.", ""]
    for i, (ex, _) in enumerate(order, 1):
        module, k = ex.replace("-", "_"), counts[ex]["visible_examples"]
        if k:
            lines.append(f"{i}. {ex}: read docs/{module}.md, then {module}_examples_test.py "
                         f"({k} example test{'s' if k != 1 else ''}), then implement {module}.py")
        else:
            lines.append(f"{i}. {ex}: read docs/{module}.md, then implement {module}.py "
                         "(no example tests; the stub shows the API)")
    (seed / "TASKS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    spec = json.loads((HIDDEN_TASK / "task.json").read_text(encoding="utf-8"))
    spec["id"] = "exercism_long"
    (HERE / "task.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(HIDDEN_TASK / "EXERCISM_LICENSE", HERE / "EXERCISM_LICENSE")
    source = {
        "source": hidden_source["source"], "license": hidden_source["license"], "commit": commits.pop(),
        "exercises": [ex for ex, _ in order],
        "origin": {ex: task for ex, task in order},
        "selection": ("All 24 Exercism exercises already in task_cases: the 12 of exercism_hidden (in its order), "
                      "then exercism_parsing, exercism_structures and exercism_games (4 each, in their order). "
                      "Built by build.py; the second 12 get hidden tests by exercism_hidden's rule."),
        "hidden_tests": counts,
        "hidden_tests_total": sum(c["hidden"] for c in counts.values()),
        "layout": hidden_source["layout"],
        "modifications": hidden_source.get("modifications", []),
        "scoring": f"check = all hidden tests pass; score = hidden tests passed per file (task.json score_tests), "
                   f"{sum(c['hidden'] for c in counts.values())} in total",
    }
    (HERE / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(order)} exercises, {source['hidden_tests_total']} hidden tests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-rule", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not (args.check_rule or args.write):
        parser.error("choose --check-rule and/or --write")
    if args.check_rule:
        check_rule()
    if args.write:
        build()
