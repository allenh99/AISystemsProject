"""Docker sandbox for agent runs: start, exec, export a diff, clean up.

Standard-library only; talks to the `docker` CLI through subprocess. The
container gets no network, no Linux capabilities, no privilege escalation, and
memory/PID limits. No host directory is mounted. Host environment variables
are never passed in (no -e flags are ever built).

Errors are raised as SandboxError with a fixed code; free-form docker output is
never put in the error, so callers can journal the code safely.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass, field
from typing import Sequence

LABEL = "routing_experiment.sandbox"


class SandboxError(RuntimeError):
    """Raised with a fixed code only (no docker output)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SandboxConfig:
    image: str
    workdir: str = "/testbed"
    platform: str | None = "linux/amd64"
    memory: str = "4g"
    pids_limit: int = 512
    network: str = "none"
    docker_bin: str = "docker"
    labels: dict[str, str] = field(default_factory=dict)


def run_args(cfg: SandboxConfig, name: str) -> list[str]:
    """The `docker run` command for a hardened, idle sandbox container."""
    # --init: a real PID 1 reaps processes killed on timeout.
    args = [cfg.docker_bin, "run", "-d", "--init", "--name", name, "--label", f"{LABEL}=1",
            "--network", cfg.network, "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(cfg.pids_limit), "--memory", cfg.memory, "-w", cfg.workdir]
    for key, value in sorted(cfg.labels.items()):
        args += ["--label", f"{key}={value}"]
    if cfg.platform:
        args += ["--platform", cfg.platform]
    return args + [cfg.image, "sleep", "infinity"]


class Sandbox:
    """One container. Use as a context manager so it is always removed."""

    def __init__(self, cfg: SandboxConfig, name: str | None = None, runner=subprocess.run) -> None:
        self.cfg = cfg
        self.name = name or f"pi-sandbox-{uuid.uuid4().hex[:12]}"
        self._run = runner
        self.started = False

    def _docker(self, args: Sequence[str], *, timeout: float, code: str, input: bytes | None = None,
                check: bool = True) -> subprocess.CompletedProcess:
        try:
            proc = self._run([self.cfg.docker_bin, *args], input=input, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise SandboxError(f"{code}_timeout") from exc
        except OSError as exc:
            raise SandboxError("docker_unavailable") from exc
        if check and proc.returncode != 0:
            raise SandboxError(code)
        return proc

    def start(self, timeout: float = 120) -> None:
        cmd = run_args(self.cfg, self.name)
        self._docker(cmd[1:], timeout=timeout, code="start_failed")
        self.started = True

    def exec(self, script: str, *, timeout: float = 600, input: bytes | None = None,
             check: bool = False) -> subprocess.CompletedProcess:
        """Run `sh -c script` in the container (no env passed through)."""
        args = ["exec", *(["-i"] if input is not None else []), "-w", self.cfg.workdir, self.name, "sh", "-c", script]
        return self._docker(args, timeout=timeout, code="exec_failed", input=input, check=check)

    def running(self) -> bool:
        proc = self._docker(["inspect", "-f", "{{.State.Running}}", self.name], timeout=30,
                            code="inspect_failed", check=False)
        return proc.returncode == 0 and proc.stdout.decode().strip() == "true"

    def export_diff(self, timeout: float = 120) -> str:
        """The agent's changes against HEAD, including new (untracked) files.

        `git add -N` marks untracked files as intent-to-add so they appear in the
        diff without staging content; the index is otherwise left alone.
        """
        script = ("git add -N -A . >/dev/null 2>&1 && "
                  "git -c core.fileMode=false diff --binary --no-color --no-ext-diff HEAD")
        proc = self.exec(script, timeout=timeout)
        if proc.returncode != 0:
            raise SandboxError("diff_failed")
        return proc.stdout.decode("utf-8", "replace")

    def export_stash(self, timeout: float = 120) -> str:
        """The newest stash entry as a patch against its base, or "" if none.

        Agents sometimes `git stash` to compare against the baseline and run out
        of budget before popping, which would otherwise lose their fix.
        """
        script = ("git rev-parse -q --verify refs/stash >/dev/null || exit 0; "
                  "git -c core.fileMode=false stash show -p --binary --no-color --no-ext-diff stash@{0}")
        proc = self.exec(script, timeout=timeout)
        if proc.returncode != 0:
            raise SandboxError("stash_export_failed")
        return proc.stdout.decode("utf-8", "replace")

    def remove(self) -> None:
        self._docker(["rm", "-f", self.name], timeout=60, code="remove_failed", check=False)
        self.started = False

    def __enter__(self) -> Sandbox:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()


def audit_repo(sandbox: Sandbox, base_commit: str) -> dict[str, object]:
    """Check the image for leaks: HEAD must be base_commit, clean tree, no later commits.

    Returns counts only. `later_commits` counts commits reachable from any ref
    that are not ancestors of HEAD; a nonzero value means history past the base
    commit (possibly the fix) is present in the image.
    """
    def out(script: str) -> str:
        proc = sandbox.exec(script, timeout=120)
        return proc.stdout.decode().strip() if proc.returncode == 0 else ""

    head = out("git rev-parse HEAD")
    # SWE-bench images add one "SWE-bench" commit on top of base_commit (some
    # only change file modes). Accept it only if every path has the same blob
    # (content hash) in both trees: modes may differ, content may not.
    parent = out("git rev-parse HEAD^ 2>/dev/null")
    same = out(f"git ls-tree -r {base_commit} | cut -d' ' -f3- > /tmp/.audit_base && "
               "git ls-tree -r HEAD | cut -d' ' -f3- > /tmp/.audit_head && "
               "cmp -s /tmp/.audit_base /tmp/.audit_head && echo same; rm -f /tmp/.audit_base /tmp/.audit_head")
    same_tree = same == "same"
    later = out("git rev-list --all --not HEAD | wc -l")
    dirty = out("git status --porcelain | wc -l")
    stashes = out("git stash list | wc -l")
    return {
        "head_matches": head == base_commit or (parent == base_commit and same_tree),
        "later_commits": int(later) if later.isdigit() else None,
        "dirty_paths": int(dirty) if dirty.isdigit() else None,
        "stashes": int(stashes) if stashes.isdigit() else None,
    }


def leftover_containers(docker_bin: str = "docker", runner=subprocess.run) -> list[str]:
    """Names of sandbox containers still present (for cleanup after a crash)."""
    proc = runner([docker_bin, "ps", "-a", "--filter", f"label={LABEL}=1", "--format", "{{.Names}}"],
                  capture_output=True, timeout=30)
    return [n for n in proc.stdout.decode().split() if n] if proc.returncode == 0 else []
