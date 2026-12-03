# SWE-bench in Docker: sandboxing plan

Status (2026-12-02): first milestone built and tested offline; no billable
runs yet. Branch `swebench-docker`, cut from `main`. Built:
`routing_experiment/pi_docker_tools.ts` (read/bash/edit/write via `docker
exec`, fails closed), `docker_backend.py` (hardened container, diff export,
leak audit), `swebench_prep.py` (manifests, no gold or test patch),
`swebench_runner.py` (container -> Pi -> diff -> official grading),
`scripted_llm_server.py` (offline tool-calling model), and tests including a
Docker integration test. 15 Verified instances (`swebench_manifests/`) pass the
gold check and the leak audit under amd64 emulation on the M6 Mac. Not yet
wired into the gateway, `compare.py` or `pipeline.py` (those are on
`routing-baselines`). The design notes below are the original draft.

## Goals

1. **Longer runs with many compactions.** Exercism runs are about 20 requests
   and about 3 compactions in an artificial 16k window. SWE-bench issues should
   give more compaction boundaries and a less artificial setting.
2. **Hidden-test quality.** Score FAIL_TO_PASS and PASS_TO_PASS, so a policy's
   cost can be weighed against whether the issue was resolved.
3. **A real sandbox.** Today Pi's `bash` tool runs on the host with
   `cwd=out/work` (`TaskRunner.run`). The agent could read hidden tests or
   anything else on the machine; the harness only counts such attempts after the
   fact (`outside_access_mentions`).

Constraints carried over: the harness stays standard-library Python; the real
OpenRouter key never leaves the gateway process; free-form exception text is
never journaled; runs stay within the existing caps ($0.30, 50 requests,
15 minutes).

## Where Pi and the tools run

Pi 1.6.0's own `docs/containerization.md` describes two patterns: run the
whole Pi process in a container, or keep Pi on the host and route its tools into
an isolated environment.

### Recommended: Pi on the host, tools in the container ("tool routing")

A new Pi extension (`routing_experiment/pi_docker_tools.ts`) re-registers
`read`, `bash`, `edit` and `write`. It uses Pi's exported factories
(`createReadTool`, `createBashTool`, `createEditTool`, `createWriteTool` with
custom `*Operations`; all confirmed in the installed 1.6.0 `dist/index.d.ts`),
and each operation becomes `docker exec <container> ...`. The model is the same
as Pi's `examples/extensions/ssh.ts`, with `docker exec` in place of `ssh`. The
harness loads it next to the existing bridge (`--extension BRIDGE --extension
pi_docker_tools.ts`; the run already passes `--no-extensions --no-skills
--no-mcp`, so no other tools exist).

Why this one for SWE-bench:

- **Stock SWE-bench images, no changes.** Each instance image ships the repo at
  `base_commit` plus its conda environment, but no Node. Option (a) would need
  Node and Pi installed into every instance image.
- **The container runs with `--network none`.** Only the host Pi process talks
  to the gateway. The gateway stays on `127.0.0.1`, so the bridge's
  localhost-only check (`pi-compaction.ts:10`) and token handling are unchanged.
  No relay or network allowlist to build and audit.
- **The key stays out of the container.** `docker exec` does not pass host
  environment variables unless asked to, and the container never sees the
  gateway token either.

What has to be right:

- **No host fallback anywhere.** All four tools must route, including `read`.
  If an override fails to load, the run must abort rather than fall back to host
  tools. A startup self-check can enforce this (for example, `bash` running
  `cat /etc/hostname` must return the container ID).
- Keep the built-in tools' truncation, timeout and cancellation behaviour (bash
  timeouts must kill the process inside the container).
- Translate host paths to container paths (`/testbed` in SWE-bench images).
- Harden the container: run as a non-root user where the image allows it, add
  `--cap-drop ALL --security-opt no-new-privileges`, and set memory and PID
  limits. Mount no host directories; copy patches in and out with `docker cp`
  or `git diff` over `docker exec`.

### Alternative: whole Pi process in the container (Codex's recommendation)

This is the straightforward pattern from Pi's docs, and it keeps `PiRpc` over
`docker run -i`. It needs Node and Pi in each instance image. It also needs
network access back to the host gateway, which today conflicts with the
bridge's `127.0.0.1` check. Isolating it properly means an internal Docker
network plus a single-purpose relay to the gateway, and Docker Desktop would
have to be tested to show that nothing else gets through. It is a fallback if
tool routing turns out to be fragile in Pi 1.6.0.

## SWE-bench integration

- **Instances:** 3 to 5 hand-picked Python instances from SWE-bench Verified
  with short, reliable test runs and modest images. Freeze the IDs before any
  policy comparison, and report this as a selected-instance pilot, not a
  benchmark score.
- **Images on arm64:** this host is an Apple Silicon Mac mini (16 GB RAM,
  about 113 GB free). Try the official x86_64 instance images under
  `linux/amd64` emulation first, one at a time, and measure how long gold-patch
  grading takes. Build native arm64 images only if emulation is too slow; then
  pin recipes and digests, and recheck that the gold patch passes and the base
  commit fails.
- **Leakage audit (unverified, to check):** Codex says some prebuilt images
  keep the reference fix reachable in git history. Check each chosen image (git
  objects, refs, stray files) before an agent sees it.
- **Grading:** after Pi stops, export the agent's diff from the agent
  container, including new files. Apply it to a fresh instance container at
  `base_commit`, apply the withheld test patch, and run that repo's test
  command with `--network none`. Count FAIL_TO_PASS and PASS_TO_PASS
  separately; "resolved" means both pass in full. Crashes, timeouts and missing
  results count as failures.
- **Dependencies:** `swebench` and `datasets` are needed only in a separate,
  optional prep step (a venv, like `compactbench`). That step exports a small
  JSON manifest per instance: image, base commit, test patch, test command,
  FAIL_TO_PASS and PASS_TO_PASS. The run harness reads only those JSON files
  and calls the `docker` CLI through `subprocess`, so it stays standard-library
  Python.

### Fit with the existing task interface

`TaskSpec.load` currently expects a `seed/` directory and a `check` command.
Add a `backend` field (default `"local"`, so current tasks are unchanged) and,
for `"swebench"`, an instance manifest. `check_task` sends SWE-bench tasks to a
grader that returns the usual `passed` / `exit_code` / `timed_out` fields plus
the two group counts. `score_tests()` works by test file, so it doesn't fit
here. `compare.py` then needs those counts in its rows; `tests_unchanged`
becomes "test files untouched in the agent's diff".

## First milestone (offline, no billable requests)

1. `routing_experiment/docker_backend.py`: start a container (`--network none`,
   hardening flags, labels for cleanup), `exec`, copy, export the diff, stop and
   remove the container. Only the `docker` CLI through `subprocess`.
2. `routing_experiment/pi_docker_tools.ts`: the tool-routing extension plus the
   startup self-check.
3. `routing_experiment/swebench_backend.py`: load the manifest, grade a patch,
   normalize the report.
4. Tests:
   - Unit tests with Docker mocked: command construction, no host env passed
     in, cleanup when something fails, timeouts, and errors recorded as fixed
     codes only.
   - An integration test that runs only when Docker is available (skipped
     otherwise, like the current `skipped=3`): a tiny local image and repo, a
     scripted fake agent applies a patch, and a known-good patch passes grading
     while empty or bad patches fail.
   - A Pi smoke test against `mock_llm_server.py`: the model calls `bash`, and
     the command must run in the container, not on the host.

## Risks and open questions

- **Base branch.** The milestone's backend modules can stand alone, but wiring
  them into `TaskRunner`, `compare.py` and `pipeline.plan` needs code that is
  only on `routing-baselines`. Either rebase this branch onto
  `routing-baselines` before integrating, or keep the modules independent until
  that branch reaches `main`.
- **Time cap.** Under emulation, SWE-bench test runs may be slow. `TaskRunner`
  starts grading after the agent's time limit runs out, so decide whether the
  15-minute cap covers grading. Make the harness kill the container itself,
  not just the `docker` client process.
- **Context window.** Start at 16k so results compare with Exercism, then try
  32k and above. A longer task does not guarantee more compactions.
- **Disk.** SWE-bench environment images are large. Pull or build the chosen
  instances ahead of time and record their sizes before committing to the
  instance list.
- **Exception text already on `routing-baselines`:**
  - `compare.py:228` stores `f"{type(exc).__name__}: {exc}"` in a summary row.
    That conflicts with the rule against free-form exception text; fix it when
    integrating.
  - `gateway.py:246,264` journal `reason=str(exc)` for the gateway's own
    `SynchronizationError`. That is lower risk if every message is fixed, but
    worth confirming.
