import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from decimal import Decimal

from routing_experiment.swebench_runner import (BRIDGE, EXTENSION, STRATEGIES, STRATEGY_DIR, TEST_PATH,
                                                JournalCostCap, RunConfig, changed_paths, journal_spend,
                                                pi_command, pi_env, run, strategy_fingerprint,
                                                write_agent_dir)

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "swebench_manifests" / "pytest-dev__pytest-5840.json"


def cfg(tmp: Path, **kw) -> RunConfig:
    base = dict(manifest=MANIFEST, output_dir=tmp / "run", provider="mock", model="scripted-model",
                base_url="http://127.0.0.1:9/v1", api_key_env="MOCK_KEY", timeout_s=300)
    base.update(kw)
    return RunConfig(**base)


class UnitTest(unittest.TestCase):
    def test_changed_paths_and_test_detection(self):
        diff = "diff --git a/src/x.py b/src/x.py\n+1\ndiff --git a/tests/test_x.py b/tests/test_x.py\n"
        self.assertEqual(changed_paths(diff), ["src/x.py", "tests/test_x.py"])
        for p in ("tests/test_x.py", "testing/foo.py", "pkg/test_a.py", "pkg/a_test.py", "conftest.py"):
            self.assertTrue(TEST_PATH.search(p), p)
        for p in ("src/_pytest/terminal.py", "django/forms/fields.py", "setup.py", "contest.py"):
            self.assertFalse(TEST_PATH.search(p), p)

    def test_pi_command_has_only_routed_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = pi_command(cfg(Path(tmp)))
        self.assertIn("--no-builtin-tools", cmd)
        self.assertIn("--no-extensions", cmd)
        self.assertEqual(cmd[cmd.index("--extension") + 1], str(EXTENSION))

    def test_strategy_extension_loads_after_the_bridge(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = pi_command(cfg(Path(tmp), gateway_provider="morph/fp8", compaction_strategy="ledger-code"))
            default = pi_command(cfg(Path(tmp), gateway_provider="morph/fp8"))
        exts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--extension"]
        self.assertEqual(exts, [str(EXTENSION), str(BRIDGE), str(STRATEGY_DIR / "ledger-code.ts")])
        self.assertEqual([default[i + 1] for i, a in enumerate(default) if a == "--extension"],
                         [str(EXTENSION), str(BRIDGE)])

    def test_every_strategy_file_exists_and_is_fingerprinted(self):
        for name, file in STRATEGIES.items():
            fp = strategy_fingerprint(name)
            self.assertEqual(fp["name"], name)
            if file:
                self.assertTrue((STRATEGY_DIR / file).exists(), file)
                self.assertEqual(len(fp["sha256"]), 64)
            else:
                self.assertIsNone(fp["sha256"])
        with self.assertRaises(ValueError):
            strategy_fingerprint("nope")

    def test_pi_env_is_minimal(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {
                "OPENROUTER_API_KEY": "real-key", "AWS_SECRET_ACCESS_KEY": "x", "MOCK_KEY": "k"}):
            env = pi_env(cfg(Path(tmp)), Path(tmp), "box", {"workdir": "/testbed", "prelude": "p"})
        self.assertNotIn("OPENROUTER_API_KEY", env)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
        self.assertEqual(env["MOCK_KEY"], "k")
        self.assertEqual(env["PI_DOCKER_CONTAINER"], "box")
        self.assertEqual(env["PI_DOCKER_WORKDIR"], "/testbed")
        self.assertEqual(env["PI_SUMMARY_MAX_TOKENS"], "8192")  # strategies get Pi's summary output limit
        self.assertEqual(env["PI_STRATEGY_MAX_FAILED_COMPACTIONS"], "3")

    def test_agent_dir_points_at_base_url_with_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = cfg(Path(tmp), context_window=24576)
            write_agent_dir(Path(tmp) / "agent", c)
            models = json.loads((Path(tmp) / "agent" / "models.json").read_text())
        provider = models["providers"]["mock"]
        self.assertEqual(provider["baseUrl"], "http://127.0.0.1:9/v1")
        self.assertEqual(provider["apiKey"], "$MOCK_KEY")
        self.assertEqual(provider["models"][0]["contextWindow"], 24576)
        self.assertEqual(provider["models"][0]["maxTokens"], 8192)  # room for growing compaction summaries

    def test_manifests_carry_no_fix(self):
        for path in (HERE / "swebench_manifests").glob("*.json"):
            data = json.loads(path.read_text())
            self.assertNotIn("patch", data)
            self.assertNotIn("test_patch", data)


class GatewayModeUnitTest(unittest.TestCase):
    def write(self, path: Path, rows: list[dict]) -> None:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_journal_spend_counts_inline_cost_bound_and_in_flight(self):
        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp) / "g.jsonl"
            self.assertEqual(journal_spend(j, Decimal("0.01")), 0)
            self.write(j, [
                {"event": "routing_decision", "request_id": "a"},
                {"event": "request_finished", "request_id": "a", "status": "completed", "inline_cost_usd": "0.002"},
                {"event": "routing_decision", "request_id": "b"},
                {"event": "request_finished", "request_id": "b", "status": "completed", "inline_cost_usd": None},
                {"event": "routing_decision", "request_id": "c"},
                {"event": "request_finished", "request_id": "c", "status": "transport_error"},
                {"event": "routing_decision", "request_id": "d"},  # in flight
            ])
            self.assertEqual(journal_spend(j, Decimal("0.01")), Decimal("0.022"))

    def test_cost_cap_refuses_once_bound_would_pass_cap(self):
        class Inner:
            name = "fixed"
            def choose(self, request, state):
                return "ok"
        with tempfile.TemporaryDirectory() as tmp:
            j = Path(tmp) / "g.jsonl"
            cap = JournalCostCap(Inner(), j, Decimal("0.01"), Decimal("0.004"))
            self.assertEqual(cap.choose(None, None), "ok")
            self.write(j, [{"event": "request_finished", "request_id": "a", "status": "completed",
                            "inline_cost_usd": "0.007"}])
            with self.assertRaises(ValueError):
                cap.choose(None, None)
            self.assertTrue(cap.reached)

    def test_gateway_mode_never_gives_pi_the_openrouter_key(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "real"}):
            c = cfg(Path(tmp), gateway_provider="morph/fp8", api_key_env="ROUTING_GATEWAY_TOKEN")
            env = pi_env(c, Path(tmp), "box", {}, {"token": "local", "run_id": "r", "origin": "http://127.0.0.1:1"})
            cmd = pi_command(c, Path(tmp) / "s")
        self.assertNotIn("real", env.values())
        self.assertEqual(env["ROUTING_GATEWAY_TOKEN"], "local")
        self.assertIn(str(BRIDGE), cmd)
        self.assertNotIn("--no-session", cmd)


def _docker_ready(image: str) -> bool:
    if not shutil.which("docker") or not shutil.which("pi"):
        return False
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0


@unittest.skipUnless(MANIFEST.exists() and _docker_ready(json.loads(MANIFEST.read_text())["image"]),
                     "needs docker, pi and the pytest-5840 SWE-bench image")
class DockerIntegrationTest(unittest.TestCase):
    """Pi drives a scripted model; every tool must run in the container, never on the host."""

    def test_tools_run_in_container_and_patch_is_exported(self):
        from routing_experiment.scripted_llm_server import serve

        marker = Path("/tmp") / f"pi-docker-marker-{os.getpid()}"
        script = [
            {"tool": "bash", "args": {"command": f"hostname; pwd; touch {marker}; test -d /Users && echo HOST"}},
            {"tool": "read", "args": {"path": "/etc/hostname"}},
            {"tool": "write", "args": {"path": "agent_note.txt", "content": "written by agent\n"}},
            {"tool": "edit", "args": {"path": "setup.py", "edits": [
                {"oldText": "from setuptools import setup", "newText": "from setuptools import setup  # agent"}]}},
            {"tool": "bash", "args": {"command": "sleep 30", "timeout": 2}},
            {"tool": "bash", "args": {"command": "sleep 1; ps -eo args | grep -c '^sleep 30'"}},
            {"text": "Done."},
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MOCK_KEY": "mock"}):
            log = Path(tmp) / "llm.jsonl"
            server = serve(script, log)
            try:
                summary = run(cfg(Path(tmp), base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"))
            finally:
                server.shutdown()
                server.server_close()
            steps = [json.loads(line) for line in log.read_text().splitlines()]
            host_files = sorted(p.name for p in (Path(tmp) / "run" / "host-cwd").iterdir())
        self.assertIsNone(summary["error"])
        self.assertTrue(summary["audit"]["head_matches"])
        self.assertEqual(steps[0]["tools_offered"], ["bash", "edit", "read", "write"])
        bash_out, hostname = steps[1]["tool_results"][-1], steps[2]["tool_results"][-1].strip()
        self.assertIn("/testbed", bash_out)
        self.assertNotIn("HOST", bash_out)
        self.assertEqual(bash_out.splitlines()[0].strip(), hostname)  # read and bash hit the same container
        self.assertFalse(marker.exists())
        self.assertEqual(host_files, [".pi"])
        self.assertIn("timed out", steps[5]["tool_results"][-1])
        self.assertEqual(steps[6]["tool_results"][-1].strip(), "0")  # timeout killed the process in the container
        self.assertEqual(summary["patch"]["files"], ["agent_note.txt", "setup.py"])
        leftovers = subprocess.run(["docker", "ps", "-a", "--filter", "label=routing_experiment.sandbox=1",
                                    "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
        self.assertEqual(leftovers, [])

    def test_fix_left_in_git_stash_is_saved(self):
        from routing_experiment.scripted_llm_server import serve

        script = [
            {"tool": "edit", "args": {"path": "setup.py", "edits": [
                {"oldText": "from setuptools import setup", "newText": "from setuptools import setup  # fix"}]}},
            {"tool": "bash", "args": {"command": "git stash"}},
            {"text": "Done."},
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MOCK_KEY": "mock"}):
            server = serve(script, Path(tmp) / "llm.jsonl")
            try:
                summary = run(cfg(Path(tmp), base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"))
            finally:
                server.shutdown()
                server.server_close()
            stashed = (Path(tmp) / "run" / "stashed.patch").read_text()
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["patch"]["bytes"], 0)  # the official result stays the working tree
        self.assertIn("+from setuptools import setup  # fix", stashed)
        self.assertEqual(summary["stashed_patch_bytes"], len(stashed.encode()))


    def test_gateway_mode_tracks_cost_compaction_bridge_and_cap(self):
        """Gateway mode offline: the gateway forwards to the scripted mock instead of OpenRouter."""
        from routing_experiment.scripted_llm_server import COST_PER_REQUEST, serve

        script = [{"tool": "bash", "args": {"command": "true"}}] * 6 + [{"text": "Done."}]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "llm.jsonl"
            server = serve(script, log)
            try:
                # Cap allows 2 requests at $0.004 with a $0.003 bound: the 3rd is refused.
                summary = run(cfg(Path(tmp), gateway_provider="morph/fp8", max_usd=Decimal("0.0105"),
                                  request_bound_usd=Decimal("0.003"), pi_max_retries=0, base_url="",
                                  openrouter_base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"),
                              api_key="mock-openrouter-key")
            finally:
                server.shutdown()
                server.server_close()
            served = len(log.read_text().splitlines())
        billing = summary["billing"]
        self.assertTrue(billing["cost_limit_reached"])
        self.assertEqual(summary["error"], "cost_limit_reached")
        self.assertEqual(served, 2)
        self.assertEqual(Decimal(billing["total_cost_usd"]), Decimal(str(COST_PER_REQUEST)) * 2)
        self.assertEqual(summary["audit"]["head_matches"], True)


    def test_router_mode_routes_compaction_calls_and_keeps_agent(self):
        """Router config through the in-process gateway; a tiny window forces real Pi compactions."""
        from routing_experiment.scripted_llm_server import serve

        big = {"tool": "bash", "args": {"command": "seq 1 3000"}}  # ~14k chars of output
        script = [big] * 5 + [{"text": "Done."}]
        window, reserve = 8000, 2000
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.json"
            config.write_text(json.dumps({
                "schema": "compaction_aware_router/v1", "model": "scripted-model",
                "providers": ["alpha/fp8", "beta/fp8"], "start_provider": "alpha/fp8",
                "lambda_usd_per_s": 0.0, "tau_s": 600, "alpha": 0.2, "threshold_tokens": window - reserve,
                "cold_cached_tokens": 512, "heavy_uncached_tokens": 3000, "tokens_per_byte": 0.264,
                "forecast": {"agent_output": 150, "compaction_output": 1200, "warm_cached_frac": 0.8, "growth": 600},
                # alpha: cheap cached reads, dear output (agent turns); beta: the reverse (compaction calls)
                "prices": {"alpha/fp8": {"input": 1.0, "cached": 0.01, "output": 10.0},
                           "beta/fp8": {"input": 1.0, "cached": 1.0, "output": 1.0}},
                "priors": {"alpha/fp8": {"ttft": 0.5, "heavy_ttft": 0.6, "spt": 0.003},
                           "beta/fp8": {"ttft": 3.0, "heavy_ttft": 4.0, "spt": 0.008}}}))
            log = Path(tmp) / "llm.jsonl"
            server = serve(script, log, stateful=True)
            try:
                summary = run(cfg(Path(tmp), router_config=config, max_usd=Decimal("1"), base_url="",
                                  context_window=window, reserve_tokens=reserve, max_output_tokens=1024,
                                  pi_max_retries=0,
                                  openrouter_base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"),
                              api_key="mock-openrouter-key")
            finally:
                server.shutdown()
                server.server_close()
            served = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertIsNone(summary["error"])
        routing = summary["billing"]["routing"]
        comp = [r for r in served if r["compaction"]]
        agent = [r for r in served if not r["compaction"]]
        self.assertGreaterEqual(len(comp), 1)
        self.assertEqual({r["provider"] for r in comp}, {"beta/fp8"})
        self.assertEqual({r["provider"] for r in agent}, {"alpha/fp8"})
        self.assertEqual(routing["policy"], "compaction_aware_router")
        self.assertEqual(routing["compaction_calls"], len(comp))
        self.assertEqual(routing["compaction_calls_routed_away"], len(comp))
        self.assertEqual(routing["agent_switches"], 0)
        # The summary length bound reaches every summary request and no agent request.
        self.assertTrue(all("Additional focus: Keep the entire summary under 1500 words" in r["last_user_tail"]
                            for r in comp))
        self.assertFalse(any("Additional focus" in r["last_user_tail"] for r in agent))
        self.assertEqual(summary["billing"]["compaction_count"], len(comp))  # every summary succeeded in Pi
        self.assertIn("stay_after_compaction", routing["reasons"])
        self.assertIn("router_config_sha256", summary)
        self.assertTrue(all(c["response_time_s"] is not None for c in summary["billing"]["calls"]))


    def _router_run(self, strategy: str):
        from routing_experiment.scripted_llm_server import serve

        big = {"tool": "bash", "args": {"command": "seq 1 3000"}}
        script = [big] * 5 + [{"text": "Done."}]
        window, reserve = 8000, 2000
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "router.json"
            config.write_text(json.dumps({
                "schema": "compaction_aware_router/v1", "model": "scripted-model",
                "providers": ["alpha/fp8", "beta/fp8"], "start_provider": "alpha/fp8",
                "lambda_usd_per_s": 0.0, "tau_s": 600, "alpha": 0.2, "threshold_tokens": window - reserve,
                "cold_cached_tokens": 512, "heavy_uncached_tokens": 3000, "tokens_per_byte": 0.264,
                "forecast": {"agent_output": 150, "compaction_output": 1200, "warm_cached_frac": 0.8, "growth": 600},
                "prices": {"alpha/fp8": {"input": 1.0, "cached": 0.01, "output": 10.0},
                           "beta/fp8": {"input": 1.0, "cached": 1.0, "output": 1.0}},
                "priors": {"alpha/fp8": {"ttft": 0.5, "heavy_ttft": 0.6, "spt": 0.003},
                           "beta/fp8": {"ttft": 3.0, "heavy_ttft": 4.0, "spt": 0.008}}}))
            log = Path(tmp) / "llm.jsonl"
            server = serve(script, log, stateful=True)
            try:
                summary = run(cfg(Path(tmp), router_config=config, max_usd=Decimal("1"), base_url="",
                                  context_window=window, reserve_tokens=reserve, max_output_tokens=1024,
                                  pi_max_retries=0, compaction_strategy=strategy,
                                  openrouter_base_url=f"http://127.0.0.1:{server.server_address[1]}/v1"),
                              api_key="mock-openrouter-key")
            finally:
                server.shutdown()
                server.server_close()
            served = [json.loads(line) for line in log.read_text().splitlines()]
        return summary, served

    def test_llm_strategy_summary_calls_are_tagged_and_routed_as_compactions(self):
        """ledger-code makes its own summary call; the bridge's headers must reach the gateway with it."""
        summary, served = self._router_run("ledger-code")
        self.assertIsNone(summary["error"])
        self.assertEqual(summary["compaction_strategy"]["name"], "ledger-code")
        comp = [r for r in served if r["compaction"]]
        agent = [r for r in served if not r["compaction"]]
        self.assertGreaterEqual(len(comp), 1)
        self.assertEqual({r["provider"] for r in comp}, {"beta/fp8"})  # routed as compaction calls
        self.assertEqual({r["provider"] for r in agent}, {"alpha/fp8"})
        self.assertTrue(all("Additional focus: Keep the entire summary under 1500 words" in r["last_user_tail"]
                            for r in comp))
        self.assertEqual(summary["billing"]["routing"]["compaction_calls"], len(comp))
        self.assertEqual(summary["billing"]["compaction_count"], len(comp))
        self.assertEqual(summary["agent"]["compactions_failed"], 0)
        self.assertGreaterEqual(summary["agent"]["compactions_succeeded"], 1)

    def test_truncate_task_compacts_without_any_model_call(self):
        summary, served = self._router_run("truncate-task")
        self.assertIsNone(summary["error"])
        self.assertEqual([r for r in served if r["compaction"]], [])
        self.assertGreaterEqual(summary["agent"]["compactions_succeeded"], 1)
        self.assertEqual(summary["agent"]["compactions_failed"], 0)
        self.assertEqual(summary["billing"]["routing"]["compaction_calls"], 0)



if __name__ == "__main__":
    unittest.main()
