import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from fake_service import ADD_CREDIT_URL, API_KEY, EXAMPLE_DIRECTORY, FIXTURE_DIRECTORY, FakeServer, agent_job
from marstrace.viewer.common.trace.format.panel import SelectionToken

REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class McpStdioTest(unittest.TestCase):
    """The MCP server as a client sees it: a child process speaking JSON-RPC over stdio."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fake = FakeServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.fake.stop()

    def setUp(self) -> None:
        self.fake.reset()
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory)
        shutil.copytree(EXAMPLE_DIRECTORY, self.directory, dirs_exist_ok=True)
        environment = dict(
            os.environ,
            MARSTRACE_API_KEY=API_KEY,
            MARSTRACE_API_URL=self.fake.api_url,
            PYTHONPATH=REPOSITORY,
        )
        self.process = subprocess.Popen(
            [sys.executable, "-m", "marstrace.cli", "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
            cwd=self.directory,
        )
        self.addCleanup(self.stop)
        self.next_id = 0

    def stop(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def send(self, method: str, params: dict[str, Any] | None = None, is_notification: bool = False) -> dict[str, Any] | None:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not is_notification:
            self.next_id += 1
            message["id"] = self.next_id
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        if is_notification:
            return None
        response = json.loads(self.process.stdout.readline())
        self.assertEqual(response["id"], self.next_id)
        return response

    def call(self, name: str, **arguments: Any) -> dict[str, Any]:
        return self.send("tools/call", {"name": name, "arguments": arguments})["result"]

    def initialize(self) -> dict[str, Any]:
        response = self.send(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
        )
        self.send("notifications/initialized", is_notification=True)
        return response

    def test_handshake_and_tool_list(self) -> None:
        result = self.initialize()["result"]
        self.assertEqual(result["protocolVersion"], "2025-06-18")
        self.assertEqual(result["serverInfo"]["name"], "marstrace")
        self.assertEqual(self.send("ping")["result"], {})
        list_tool = self.send("tools/list")["result"]["tools"]
        self.assertEqual(
            [tool["name"] for tool in list_tool],
            [
                "marstrace_guide", "marstrace_hardware", "marstrace_credit", "marstrace_cubin_find",
                "marstrace_cubin_show", "marstrace_check",
                "marstrace_estimate", "marstrace_submit", "marstrace_jobs", "marstrace_job", "marstrace_wait",
                "marstrace_cancel", "marstrace_result", "marstrace_fetch", "marstrace_show",
                "marstrace_timeline", "marstrace_bubbles", "marstrace_stats", "marstrace_compare",
            ],
        )
        for tool in list_tool:
            self.assertEqual(tool["inputSchema"]["type"], "object")
        submit = next(tool for tool in list_tool if tool["name"] == "marstrace_submit")
        self.assertEqual(submit["inputSchema"]["required"], ["directory", "accept_cost_at_bounds_usd"])
        self.assertIn("failed ones included", submit["description"])
        self.assertIn("minimum", result["instructions"])
        self.assertIn("marstrace_guide", result["instructions"])
        self.assertIn("intent", result["instructions"])

    def test_guide_and_show_need_no_service(self) -> None:
        self.initialize()
        remote = self.call("marstrace_guide", topic="remote")
        self.assertFalse(remote.get("isError", False))
        text = remote["content"][0]["text"]
        self.assertIn("# Tracing a kernel with MarsTrace", text)
        self.assertIn("tenant/api-keys", text)
        self.assertNotIn("name: marstrace-submit", text)
        read = self.call("marstrace_guide", topic="read")["content"][0]["text"]
        self.assertIn("Gate the trace first", read)
        self.assertEqual(self.send("tools/call", {"name": "marstrace_guide", "arguments": {}})["error"]["code"], -32602)

    def test_the_trace_tools_answer_what_the_commands_print_with_json(self) -> None:
        self.initialize()
        trace_directory = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "traces")
        tiles = os.path.join(trace_directory, "fa4-b300.json")
        other = os.path.join(trace_directory, "fa4-b300-other-ctas.json")
        waits = os.path.join(FIXTURE_DIRECTORY, "fa4-b300-correction-waits.json")
        stats = json.loads(self.call("marstrace_stats", trace=tiles, top=2)["content"][0]["text"])
        self.assertEqual(stats["regions"][0]["region"], "softmax: one tile")
        self.assertEqual(len(stats["slowest"]), 2)
        bubbles = json.loads(self.call("marstrace_bubbles", trace=waits, min=1)["content"][0]["text"])
        self.assertEqual(bubbles["by_role"][0]["role"], "Correction Warp")
        self.assertTrue(all(bubble["duration"] >= 1 for bubble in bubbles["longest"]))
        compare = json.loads(self.call("marstrace_compare", before=tiles, after=other)["content"][0]["text"])
        self.assertEqual(len(compare["regions"]), 5)
        timeline = json.loads(
            self.call("marstrace_timeline", trace=tiles, block=88, by="role", **{"from": 53, "to": 62})["content"][0]["text"]
        )
        self.assertEqual(timeline["window"], [53.0, 62.0])
        self.assertEqual(len(timeline["lanes"]), 5)
        self.assertNotIn("svg", timeline)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "trace.svg")
            drawn = json.loads(
                self.call("marstrace_timeline", trace=tiles, block=88, svg=True, svg_path=path, zoom="53:62")["content"][0]["text"]
            )
            self.assertTrue(drawn["svg"].startswith("<svg"))
            self.assertIn("zoom: 53.0 to 62.0", drawn["svg"])
            with open(path, encoding="utf-8") as svg_file:
                self.assertEqual(svg_file.read(), drawn["svg"])
        checked = json.loads(self.call("marstrace_check", directory=EXAMPLE_DIRECTORY)["content"][0]["text"])
        self.assertTrue(checked["ok"])
        self.assertEqual(checked["cubins"][0]["target"], "sm_90a")
        missing = self.call("marstrace_stats", trace="no-such-file.json")
        self.assertTrue(missing["isError"])
        self.assertIn("no such file", missing["content"][0]["text"])

    def test_show_with_a_selection_and_json_answers_the_json_alone(self) -> None:
        self.initialize()
        trace = os.path.join(REPOSITORY, "tests", "fixtures", "trace_sass_regions.json")
        kernel = json.loads(self.call("marstrace_show", trace=trace, options=["--json"])["content"][0]["text"])[
            "kernel_prototype"
        ]
        token = f"mtrace/1 kernel={SelectionToken.kernel_tag(kernel)} t=0:1000000000ns lane=block:0 order=thread"
        shown = self.call("marstrace_show", trace=trace, options=["--select", token, "--json"])
        self.assertFalse(shown["isError"])
        self.assertIn("scope_stats", json.loads(shown["content"][0]["text"]))
        stats = self.call("marstrace_show", trace=trace, options=["--select", token, "--stats"])["content"][0]["text"]
        self.assertTrue(stats.startswith("\x1b[1mSelection:") or stats.startswith("Selection:"))

    def test_show_answers_the_delivered_analysis(self) -> None:
        self.initialize()
        with open(os.path.join(REPOSITORY, "tests", "fixtures", "trace_sass_regions.json")) as trace_file:
            document = json.load(trace_file)
        with open(os.path.join(REPOSITORY, "tests", "fixtures", "analysis_section.json")) as section_file:
            document["sections"].append(json.load(section_file))
        trace = os.path.join(self.directory, "with-analysis.json")
        with open(trace, "w") as trace_file:
            json.dump(document, trace_file)
        text = self.call("marstrace_show", trace=trace, options=["--analysis"])["content"][0]["text"]
        self.assertIn("[WORK-ONLY]", text)
        self.assertIn("enter site 0: SASS 34 PLOP3.LUT (matmul.cu:9)", text)
        data = json.loads(self.call("marstrace_show", trace=trace, options=["--analysis", "--json"])["content"][0]["text"])
        self.assertEqual(data["summary"]["schema"], "xplain.summary/2")

    def test_protocol_errors(self) -> None:
        self.initialize()
        self.assertEqual(self.send("resources/list")["error"]["code"], -32601)
        self.assertEqual(self.send("tools/call", {"name": "missing"})["error"]["code"], -32602)
        error = self.send("tools/call", {"name": "marstrace_job", "arguments": {"job": "x"}})["error"]
        self.assertEqual(error["code"], -32602)
        self.assertIn("needs 'job_id'", error["message"])
        self.process.stdin.write("not json\n")
        self.process.stdin.flush()
        self.assertEqual(json.loads(self.process.stdout.readline())["error"]["code"], -32700)

    def test_trace_through_mcp_alone(self) -> None:
        self.initialize()
        self.assertEqual(self.call("marstrace_credit")["structuredContent"]["add_credit_url"], ADD_CREDIT_URL)
        binary = os.path.join(self.directory, "matmul.cubin")
        self.assertEqual(self.call("marstrace_cubin_show", binary=binary)["structuredContent"]["kernels"], ["square_matrix_mul"])
        quote = self.call("marstrace_estimate", directory=self.directory)["structuredContent"]
        self.assertEqual((quote["cost_at_bounds"]["total_usd"], quote["cuda_version"]), ("$116.200000", "13.0"))
        self.assertEqual(self.call("marstrace_estimate", directory=self.directory, cuda_version="12.9")["structuredContent"]["cuda_version"], "12.9")
        self.assertTrue(self.call("marstrace_estimate", directory=self.directory, cuda_version="12.7")["isError"])
        self.assertEqual((quote["minimum_usd"], quote["available_usd"], quote["admissible"]), ("$100.000000", "$118.250000", True))
        refused = self.call("marstrace_submit", directory=self.directory, accept_cost_at_bounds_usd=116)
        self.assertTrue(refused["isError"])
        self.assertIn("is $116.200000, above the accepted $116", refused["structuredContent"]["error"]["message"])
        self.assertEqual(self.fake.state.map_job, {})
        submitted = self.call("marstrace_submit", directory=self.directory, accept_cost_at_bounds_usd=116.2, cuda_version="12.9", idempotency_key="k-1")
        self.assertEqual(submitted["structuredContent"]["estimate"]["cost_at_bounds"]["total_usd"], "$116.200000")
        self.assertEqual(submitted["structuredContent"]["job"]["cuda_version"], "12.9")
        job_id = submitted["structuredContent"]["job"]["job_id"]
        again = self.call("marstrace_submit", directory=self.directory, accept_cost_at_bounds_usd=116.2, cuda_version="12.9", idempotency_key="k-1")
        self.assertEqual(again["structuredContent"]["job"]["job_id"], job_id)
        self.assertEqual(len(self.fake.state.map_job), 1)
        self.assertEqual(self.call("marstrace_wait", job_id=job_id, timeout_seconds=30)["structuredContent"]["status"], "succeeded")
        self.assertEqual(self.call("marstrace_result", job_id=job_id)["structuredContent"]["manifest"]["file"]["name"], "marstrace.json")
        files = self.call("marstrace_fetch", job_id=job_id)["structuredContent"]["files"]
        trace = next(path for path in files if path.endswith("marstrace.json"))
        self.assertTrue(os.path.isfile(os.path.join(self.directory, trace)))
        shown = self.call("marstrace_show", trace=trace, options=["--stats"])
        self.assertFalse(shown["isError"])
        self.assertIn("mainloop", shown["content"][0]["text"])
        self.assertEqual(self.call("marstrace_jobs")["structuredContent"]["items"][0]["job_id"], job_id)

    def test_workspace_with_files_through_mcp(self) -> None:
        self.initialize()
        directory = os.path.join(self.directory, "agent")
        os.makedirs(directory)
        agent_job(directory)
        self.assertEqual(self.call("marstrace_hardware")["structuredContent"]["agent"]["model"], "claude-opus-5-5")
        quote = self.call("marstrace_estimate", directory=directory)["structuredContent"]
        self.assertEqual((quote["hardware"], quote["max_attempts"]), ("h200", 1))
        submitted = self.call("marstrace_submit", directory=directory, accept_cost_at_bounds_usd=float(quote["cost_at_bounds"]["total_usd"].lstrip("$")))
        self.assertFalse(submitted["isError"])
        self.assertEqual(submitted["structuredContent"]["job"]["status"], "queued")
        self.assertEqual(self.call("marstrace_cancel", job_id=submitted["structuredContent"]["job"]["job_id"])["structuredContent"]["status"], "cancelled")

    def test_a_thinking_job_through_mcp(self) -> None:
        self.initialize()
        optimize = {"build": "./build.sh", "run": "python3 run.py", "verify": "python3 verify.py", "max_turns": 300}
        quote = self.call("marstrace_estimate", directory=self.directory, mode="thinking-light", optimize=optimize)["structuredContent"]
        self.assertEqual((quote["mode"], quote["minimum_usd"]), ("thinking-light", "$100.000000"))
        self.assertEqual(quote["notes"], ["The build and run have no network access: include every dependency the image lacks in the source archive."])
        self.assertEqual(json.loads(self.fake.state.requests_to("POST", r"^/v1/quotes$")[-1]["body"])["optimize"], optimize)
        self.assertEqual(self.call("marstrace_estimate", directory=self.directory)["structuredContent"]["notes"], [])
        refused = self.call("marstrace_estimate", directory=self.directory, optimize=optimize)
        self.assertTrue(refused["isError"])
        self.assertIn("[optimize] is taken only in mode thinking-light or thinking-heavy", refused["structuredContent"]["error"]["message"])
        missing = self.call("marstrace_estimate", directory=self.directory, mode="thinking-heavy", optimize={"run": "python3 run.py"})
        self.assertIn("[optimize] verify is required in mode thinking-heavy", missing["structuredContent"]["error"]["message"])
        self.assertEqual(self.send("tools/call", {"name": "marstrace_estimate", "arguments": {"directory": self.directory, "optimize": "run"}})["error"]["code"], -32602)
        total = float(quote["cost_at_bounds"]["total_usd"].lstrip("$"))
        self.fake.state.hold_status = "running"
        submitted = self.call("marstrace_submit", directory=self.directory, mode="thinking-light", optimize=optimize, accept_cost_at_bounds_usd=total)
        self.assertFalse(submitted["isError"], submitted)
        job_id = submitted["structuredContent"]["job"]["job_id"]
        self.assertEqual(self.call("marstrace_wait", job_id=job_id, timeout_seconds=2)["structuredContent"]["status"], "running")
        job = self.call("marstrace_job", job_id=job_id)["structuredContent"]
        self.assertEqual(
            job["progress"]["optimize"],
            {"iteration": 3, "kept": 2, "reverted": 1, "best_speedup": 1.37, "elapsed_seconds": 1820, "budget_seconds": 3600, "stage": "optimizing"},
        )
        self.assertEqual(job["optimize"]["max_turns"], 300)
        self.fake.state.hold_status = None
        self.assertEqual(self.call("marstrace_wait", job_id=job_id, timeout_seconds=30)["structuredContent"]["status"], "succeeded")
        self.assertEqual(self.call("marstrace_job", job_id=job_id)["structuredContent"]["result"]["optimization"]["status"], "improved")
        fetched = self.call("marstrace_fetch", job_id=job_id)["structuredContent"]
        self.assertEqual([os.path.basename(path) for path in fetched["files"]], ["marstrace.json", "result-manifest.json"])
        self.assertEqual(fetched["optimization"]["best_speedup"], 1.41)
        self.assertIn("optimization: improved, correctness passed, best speedup 1.41x", fetched["optimization_text"])
        patch = os.path.join("marstrace-results", job_id, "optimization", "optimized.patch")
        self.assertIn(patch, fetched["optimization_files"])
        self.assertTrue(os.path.isfile(os.path.join(self.directory, patch)))
        shown = self.call("marstrace_show", trace=fetched["files"][0], options=["--optimization"])
        self.assertIn("n2048", shown["content"][0]["text"])

    def test_service_refusal_is_a_tool_error(self) -> None:
        self.initialize()
        self.fake.state.available_micro_usd = 0
        result = self.call("marstrace_submit", directory=self.directory, accept_cost_at_bounds_usd=400)
        self.assertTrue(result["isError"])
        self.assertIn("needed to start", result["structuredContent"]["error"]["message"])
        self.assertIn(ADD_CREDIT_URL, result["structuredContent"]["error"]["message"])
        self.assertEqual(self.fake.state.requests_to("POST", r"^/v1/jobs$"), [])
        self.fake.state.available_micro_usd = 118_250_000
        self.fake.state.do_refuse_admission = True
        result = self.call("marstrace_submit", directory=self.directory, accept_cost_at_bounds_usd=400)
        self.assertTrue(result["isError"])
        self.assertEqual(result["structuredContent"]["error"]["code"], "insufficient_credit")
        self.assertEqual(result["structuredContent"]["error"]["add_credit_url"], ADD_CREDIT_URL)
        missing = self.call("marstrace_cubin_show", binary=os.path.join(self.directory, "absent.cubin"))
        self.assertTrue(missing["isError"])


class McpWithoutKeyTest(unittest.TestCase):
    """The MCP server started before the user has a key: it answers, and says how to get one."""

    def setUp(self) -> None:
        environment = {key: value for key, value in os.environ.items() if key != "MARSTRACE_API_KEY"}
        environment["PYTHONPATH"] = REPOSITORY
        self.process = subprocess.Popen(
            [sys.executable, "-m", "marstrace.cli", "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=environment,
        )
        self.addCleanup(self.stop)

    def stop(self) -> None:
        self.process.stdin.close()
        self.process.wait(timeout=10)
        self.process.stdout.close()

    def send(self, request_id: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def test_a_service_tool_answers_how_to_get_a_key(self) -> None:
        initialized = self.send(
            1,
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
        )
        self.assertIn("marstrace_guide", initialized["result"]["instructions"])
        credit = self.send(2, "tools/call", {"name": "marstrace_credit", "arguments": {}})["result"]
        self.assertTrue(credit["isError"])
        error = json.loads(credit["content"][0]["text"])["error"]
        self.assertEqual(error["code"], "api_key_missing")
        for step in ("/register", "/tenant/billing/credits", "/tenant/api-keys", "export MARSTRACE_API_KEY"):
            self.assertIn(step, error["message"])
        guide = self.send(3, "tools/call", {"name": "marstrace_guide", "arguments": {"topic": "read"}})["result"]
        self.assertFalse(guide.get("isError", False))


if __name__ == "__main__":
    unittest.main()
