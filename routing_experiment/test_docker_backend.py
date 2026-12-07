import subprocess
import unittest

from routing_experiment.docker_backend import (LABEL, Sandbox, SandboxConfig, SandboxError, audit_repo,
                                               leftover_containers, run_args)


class FakeRunner:
    """Records docker calls; returns scripted results keyed by a substring of the command."""

    def __init__(self, results=None, raise_on=None):
        self.calls = []
        self.results = results or {}
        self.raise_on = raise_on or {}

    def __call__(self, cmd, input=None, capture_output=True, timeout=None):
        joined = " ".join(cmd)
        self.calls.append(cmd)
        for key, exc in self.raise_on.items():
            if key in joined:
                raise exc
        for key, (code, out) in self.results.items():
            if key in joined:
                return subprocess.CompletedProcess(cmd, code, out.encode(), b"secret docker stderr")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")


class RunArgsTest(unittest.TestCase):
    def test_hardening_flags_and_no_env(self):
        args = run_args(SandboxConfig(image="img:1"), "box")
        for flag in (["--network", "none"], ["--cap-drop", "ALL"], ["--security-opt", "no-new-privileges"],
                     ["--platform", "linux/amd64"]):
            i = args.index(flag[0])
            self.assertEqual(args[i + 1], flag[1])
        self.assertIn("--init", args)
        self.assertIn(f"{LABEL}=1", args)
        self.assertNotIn("-e", args)
        self.assertNotIn("--env", args)
        self.assertFalse(any(a in ("-v", "--volume", "--mount") for a in args))
        self.assertEqual(args[-3:], ["img:1", "sleep", "infinity"])


class SandboxTest(unittest.TestCase):
    def test_context_manager_removes_container_after_error(self):
        runner = FakeRunner()
        with self.assertRaises(KeyError):
            with Sandbox(SandboxConfig(image="img"), name="box", runner=runner):
                raise KeyError("boom")
        self.assertEqual(runner.calls[-1][:3], ["docker", "rm", "-f"])

    def test_errors_are_fixed_codes_without_docker_output(self):
        runner = FakeRunner(results={" run ": (125, "")})
        with self.assertRaises(SandboxError) as ctx:
            Sandbox(SandboxConfig(image="img"), runner=runner).start()
        self.assertEqual(str(ctx.exception), "start_failed")
        self.assertNotIn("secret", str(ctx.exception))

    def test_timeout_and_missing_docker_codes(self):
        sb = Sandbox(SandboxConfig(image="img"), runner=FakeRunner(raise_on={"exec": subprocess.TimeoutExpired("x", 1)}))
        with self.assertRaises(SandboxError) as ctx:
            sb.exec("true")
        self.assertEqual(ctx.exception.code, "exec_failed_timeout")
        sb = Sandbox(SandboxConfig(image="img"), runner=FakeRunner(raise_on={"run": FileNotFoundError()}))
        with self.assertRaises(SandboxError) as ctx:
            sb.start()
        self.assertEqual(ctx.exception.code, "docker_unavailable")

    def test_exec_passes_no_env_and_uses_workdir(self):
        runner = FakeRunner()
        Sandbox(SandboxConfig(image="img", workdir="/w"), name="box", runner=runner).exec("ls", input=b"x")
        cmd = runner.calls[-1]
        self.assertEqual(cmd[:6], ["docker", "exec", "-i", "-w", "/w", "box"])
        self.assertNotIn("-e", cmd)

    def test_export_diff_includes_untracked_and_reports_failure(self):
        runner = FakeRunner(results={"git add -N": (0, "diff --git a/x b/x\n")})
        self.assertIn("diff --git", Sandbox(SandboxConfig(image="img"), runner=runner).export_diff())
        runner = FakeRunner(results={"git add -N": (1, "")})
        with self.assertRaises(SandboxError) as ctx:
            Sandbox(SandboxConfig(image="img"), runner=runner).export_diff()
        self.assertEqual(ctx.exception.code, "diff_failed")


class AuditTest(unittest.TestCase):
    def audit(self, head, parent, same_tree=True, later="0"):
        runner = FakeRunner(results={
            "rev-parse HEAD^": (0, parent), "rev-parse HEAD": (0, head),
            "ls-tree": (0, "same" if same_tree else ""), "rev-list": (0, later),
            "status --porcelain": (0, "0"), "stash list": (0, "0")})
        return audit_repo(Sandbox(SandboxConfig(image="img"), runner=runner), "base")

    def test_accepts_base_or_empty_marker_commit(self):
        self.assertTrue(self.audit("base", "older")["head_matches"])
        self.assertTrue(self.audit("marker", "base", same_tree=True)["head_matches"])

    def test_rejects_changed_tree_or_other_head(self):
        self.assertFalse(self.audit("marker", "base", same_tree=False)["head_matches"])
        self.assertFalse(self.audit("other", "older")["head_matches"])
        self.assertEqual(self.audit("base", "older", later="3")["later_commits"], 3)


class LeftoverTest(unittest.TestCase):
    def test_lists_labelled_containers(self):
        runner = FakeRunner(results={"ps -a": (0, "a\nb\n")})
        self.assertEqual(leftover_containers(runner=runner), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
