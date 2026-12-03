import contextlib
import json
import io
import os
import shutil
import tempfile
import unittest
import urllib.request
from unittest import mock
from fake_service import ADD_CREDIT_URL, API_KEY, EXAMPLE_DIRECTORY, FIXTURE_DIRECTORY, FakeServer, agent_job, thinking_job
from marstrace.analysis import DeliveredAnalysis
from marstrace.cli import CommandLine
from marstrace.workflow import MarsTraceWorkflow


class CommandLineTest(unittest.TestCase):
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

    def run_cli(self, *list_argument: str, is_tty: bool = False, answer: str = "") -> tuple[int, str, str]:
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, {"MARSTRACE_API_KEY": API_KEY, "MARSTRACE_API_URL": self.fake.api_url}),
            mock.patch("sys.stdin.isatty", return_value=is_tty),
            mock.patch("builtins.input", return_value=answer),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            status = CommandLine.run(list(list_argument))
        return status, stdout.getvalue(), stderr.getvalue()

    def test_hardware_lists_the_service_rates_once_and_each_architecture(self) -> None:
        status, output, _ = self.run_cli("hardware")
        self.assertEqual(status, 0)
        self.assertEqual(
            output.count(
                "$7.000000 input, $0.700000 cache read, $8.750000 5-minute cache write, "
                "$14.000000 1-hour cache write, $35.000000 output per million, on every hardware"
            ),
            1,
        )
        self.assertRegex(output, r"h200\s+H200\s+sm_90a\s+available")
        self.assertIn("CUDA 12.8, 12.9, 13.0 (default)", output)
        self.assertIn("CUDA 12.9, 13.0 (default)", output)
        self.assertNotIn("GPU-hour", output)
        self.assertRegex(output, r"b300\s+B300\s+sm_103a\s+not available now")

    def test_hardware_says_when_the_service_has_no_price(self) -> None:
        self.fake.state.map_hardware["rates"] = None
        status, output, _ = self.run_cli("hardware")
        self.assertEqual(status, 0)
        self.assertIn("tokens    no published price", output)
        self.assertIn("agent model: claude-opus-5-5", output)
        self.assertIn("max_wall_seconds 1200", output)

    def test_credit(self) -> None:
        status, output, _ = self.run_cli("credit")
        self.assertEqual(status, 0)
        self.assertIn("available $118.250000", output)
        self.assertIn("minimum   $100.000000 to start a job", output)
        self.assertIn("jobs      can start", output)
        self.assertIn(ADD_CREDIT_URL, output)
        self.fake.state.available_micro_usd = -500000
        output = self.run_cli("credit")[1]
        self.assertIn("available -$0.500000", output)
        self.assertIn("cannot start; add credit", output)
        self.fake.state.available_micro_usd = None
        self.assertIn("available no limit", self.run_cli("credit")[1])

    def test_estimate_prints_the_cost_at_the_bounds_and_the_balance(self) -> None:
        status, output, _ = self.run_cli("estimate", self.directory)
        self.assertEqual(status, 0)
        self.assertIn("hardware  h200, H200 (sm_90a)", output)
        self.assertIn("cuda      13.0", output)
        self.assertIn("bounds    per attempt 4000000 input and 60000 output tokens; 2 attempt(s)", output)
        self.assertIn("at most   $116.200000: $58.100000 per attempt, every input token priced at the dearest input rate", output)
        self.assertNotIn("GPU", output)
        self.assertIn("failed ones included", output)
        self.assertIn("balance   $118.250000 available, $100.000000 needed to start", output)
        self.assertNotIn("refused", output)
        self.assertEqual(self.fake.state.requests_to("POST", r"^/v1/jobs$"), [])

    def test_estimate_prints_the_token_rates_and_the_chosen_cuda_version(self) -> None:
        directory = os.path.join(self.directory, "agent")
        os.makedirs(directory)
        agent_job(directory)
        status, output, error = self.run_cli("estimate", directory, "--hardware", "h200", "--cuda-version", "12.9")
        self.assertEqual(status, 0, error)
        self.assertIn(
            "tokens    claude-opus-5-5: $7.000000 input, $0.700000 cache read, $8.750000 5-minute cache write, "
            "$14.000000 1-hour cache write, $35.000000 output per million",
            output,
        )
        self.assertIn("per attempt 2000000 input and 100000 output tokens; 1 attempt(s)", output)
        self.assertIn("cuda      12.9", output)
        self.assertEqual(json.loads(self.fake.state.requests_to("POST", r"^/v1/quotes$")[-1]["body"])["cuda_version"], "12.9")
        self.assertIn("upload    source_archive", error)
        self.assertIn("upload    file", error)
        nb_upload = len(self.fake.state.requests_to("POST", r"^/v1/uploads$"))
        status, _, error = self.run_cli("estimate", directory, "--cuda-version", "12.7")
        self.assertEqual(status, 1)
        self.assertIn("h200 does not offer CUDA 12.7; it offers 12.8, 12.9, 13.0", error)
        self.assertEqual(len(self.fake.state.requests_to("POST", r"^/v1/uploads$")), nb_upload)
        status, _, error = self.run_cli("estimate", directory, "--cuda-version", "13")
        self.assertEqual(status, 1)
        self.assertIn("must be a CUDA version such as", error)

    def test_submit_refuses_below_the_minimum_before_asking(self) -> None:
        self.fake.state.available_micro_usd = 50_000_000
        status, output, error = self.run_cli("submit", self.directory, is_tty=True, answer="y")
        self.assertEqual(status, 1)
        self.assertIn("refused   A job starts only while", output)
        self.assertIn("($50.000000 available, $100.000000 needed to start)", error)
        self.assertIn(ADD_CREDIT_URL, error)
        self.assertEqual(self.fake.state.requests_to("POST", r"^/v1/jobs$"), [])

    def test_submit_asks_before_spending(self) -> None:
        status, _, error = self.run_cli("submit", self.directory)
        self.assertEqual(status, 1)
        self.assertIn("--yes", error)
        status, _, error = self.run_cli("submit", self.directory, is_tty=True, answer="n")
        self.assertEqual(status, 1)
        self.assertIn("not submitted", error)
        self.assertEqual(self.fake.state.map_job, {})
        status, output, _ = self.run_cli("submit", self.directory, is_tty=True, answer="y")
        self.assertEqual(status, 0)
        self.assertEqual(len(self.fake.state.map_job), 1)

    def test_submit_wait_fetches_the_results(self) -> None:
        status, output, _ = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, output)
        self.assertIn("quality   usable", output)
        self.assertIn("held      $100.000000", output)
        self.assertIn("charged   $1.926750", output)
        self.assertIn("cuda      13.0", output)
        self.assertIn("          service_agent_output_tokens 38810: $1.358350", output)
        self.assertNotIn("service_agent_input_tokens", output)
        self.assertIn("attempt   1 succeeded", output)
        job_id = next(iter(self.fake.state.map_job))
        results = os.path.join(self.directory, "marstrace-results", job_id)
        self.assertTrue(os.path.isfile(os.path.join(results, "marstrace.json")))
        status, output, _ = self.run_cli("show", os.path.join(results, "marstrace.json"), "--stats")
        self.assertEqual(status, 0)
        self.assertIn("mainloop", output)

    def test_a_job_whose_trace_is_unusable_says_it_is_not_charged(self) -> None:
        self.fake.state.is_trace_unusable = True
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        self.assertIn("charged   $0.000000 (the trace is unusable, so the job is not charged)", output)

    def test_a_job_that_fails_without_a_result_says_it_is_not_charged(self) -> None:
        self.fake.state.do_fail_job = True
        unused_status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        job_id = output.split("job       ", 1)[1].split()[0]
        status, output, error = self.run_cli("job", job_id)
        self.assertEqual(status, 0, error)
        self.assertIn("status    failed", output)
        self.assertIn("charged   $0.000000 (the job failed without a result, so it is not charged)", output)

    def test_every_attempt_is_charged_and_the_balance_gates_the_next_job(self) -> None:
        self.fake.state.do_preempt_first_attempt = True
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        self.assertIn("attempt   1 failed (supplier): vm_preempted: The GPU machine was reclaimed by the supplier.", output)
        self.assertIn("charged   $2.145150", output)
        status, output, error = self.run_cli("submit", self.directory, "--yes")
        self.assertEqual(status, 1)
        self.assertIn("balance   $16.104850 available, $100.000000 needed to start", output)
        self.assertIn(ADD_CREDIT_URL, error)

    def test_a_recorded_key_is_resubmitted(self) -> None:
        status, _, error = self.run_cli("submit", self.directory, "--yes", "--idempotency-key", "cli-1")
        self.assertEqual(status, 0, error)
        status, output, error = self.run_cli("submit", self.directory, "--idempotency-key", "cli-1")
        self.assertEqual(status, 0, error)
        self.assertIn("resubmit", error)
        self.assertEqual(len(self.fake.state.map_job), 1)

    def test_jobs_job_cancel_fetch(self) -> None:
        self.fake.state.hold_status = "running"
        self.run_cli("submit", self.directory, "--yes")
        job_id = next(iter(self.fake.state.map_job))
        status, output, _ = self.run_cli("jobs")
        self.assertEqual(status, 0)
        self.assertIn(job_id, output)
        status, output, _ = self.run_cli("job", job_id)
        self.assertIn("status    queued", output)
        status, output, _ = self.run_cli("fetch", job_id)
        self.assertEqual(status, 1)
        status, output, _ = self.run_cli("cancel", job_id)
        self.assertIn("status    cancelled", output)
        self.fake.state.hold_status = None
        self.fake.state.map_job[job_id]["status"] = "queued"
        self.run_cli("job", job_id, "--wait")
        output_directory = os.path.join(self.directory, "fetched")
        status, output, _ = self.run_cli("fetch", job_id, "-o", output_directory)
        self.assertEqual(status, 0)
        self.assertEqual(sorted(os.listdir(output_directory)), ["marstrace.json", "result-manifest.json"])

    def test_fetch_and_show_print_the_delivered_analysis_with_where_its_findings_sit(self) -> None:
        self.fake.state.do_deliver_analysis = True
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        self.assertIn("analysis (analyser 0.5.0+2e81c09f0218)", output)
        self.assertIn("[WORK-ONLY] every traced region is work", output)
        self.assertIn(
            "where: whole kernel, enter site 0: SASS 34 PLOP3.LUT (matmul.cu:9); "
            "leave site 1: SASS 108 ISETP.GT.AND (matmul.cu:8)",
            output,
        )
        self.assertIn("blocks resident per SM: 1.59", output)
        self.assertIn("what this trace cannot tell:", output)
        job_id = next(iter(self.fake.state.map_job))
        trace = os.path.join(self.directory, "marstrace-results", job_id, "marstrace.json")
        status, output, error = self.run_cli("show", trace, "--analysis")
        self.assertEqual(status, 0, error)
        self.assertIn("[UNSEEN]", output)
        status, output, error = self.run_cli("show", trace, "--analysis", "--json")
        self.assertEqual(json.loads(output)["summary"]["schema"], "xplain.summary/2")

    def test_the_analysis_prints_the_run_summary_and_each_later_runs_findings(self) -> None:
        analysis = DeliveredAnalysis.from_document(
            {
                "sections": [
                    {
                        "type": "marscompute.analysis",
                        "data": {
                            "status": "complete",
                            "summary": {"findings": [{"code": "TILE-COST", "title": "tile cost"}]},
                            "run_summary": "2 run(s) delivered with 1024 records at warp level",
                            "run_summaries": [
                                {"run": 1, "summary": {"findings": [{"code": "LOOP", "title": "one iteration takes 1.18 us"}]}}
                            ],
                        },
                    }
                ]
            }
        )
        text = analysis.text()
        self.assertIn("2 run(s) delivered with 1024 records", text)
        self.assertIn("run 1 findings:\n  1. [LOOP] one iteration takes 1.18 us", text)

    def test_a_queued_job_says_why_it_waits(self) -> None:
        self.assertEqual(
            MarsTraceWorkflow.queue_text({"reason": "workspace_limit", "position": 2, "workspace_dispatched_limit": 2}),
            "your workspace already runs its 2 jobs; number 2 in its queue",
        )
        self.assertIn(
            "next attempt at 2026-11-25T05:00:00Z",
            MarsTraceWorkflow.queue_text({"reason": "retry_wait", "next_attempt_at": "2026-11-25T05:00:00Z"}),
        )

    def test_a_trace_without_an_analysis_says_so(self) -> None:
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        self.assertNotIn("findings:", output)
        job_id = next(iter(self.fake.state.map_job))
        trace = os.path.join(self.directory, "marstrace-results", job_id, "marstrace.json")
        status, output, error = self.run_cli("show", trace, "--analysis")
        self.assertIn("analysis: this report carries none", output)

    def test_a_thinking_mode_needs_its_optimize_table_and_an_unknown_mode_is_caught_locally(self) -> None:
        manifest = os.path.join(self.directory, "marstrace.toml")
        with open(manifest) as manifest_file:
            text = manifest_file.read()
        with open(manifest, "w") as manifest_file:
            manifest_file.write('mode = "thinking-light"\n' + text)
        status, output, error = self.run_cli("submit", self.directory, "--yes")
        self.assertNotEqual(status, 0)
        self.assertIn("[optimize] is required in mode thinking-light", error + output)
        self.assertEqual(self.fake.state.requests_to("POST", r"^/v1/uploads$"), [])
        with open(manifest, "w") as manifest_file:
            manifest_file.write('mode = "thinking"\n' + text)
        status, output, error = self.run_cli("estimate", self.directory)
        self.assertNotEqual(status, 0)
        self.assertIn("'mode' is one of fast, thinking-heavy, thinking-light", error + output)

    def test_estimate_of_a_thinking_job_prints_its_mode_minimum_and_the_network_note(self) -> None:
        thinking_job(self.directory)
        status, output, error = self.run_cli("estimate", self.directory)
        self.assertEqual(status, 0, error)
        self.assertIn("mode      thinking-light", output)
        self.assertIn("bounds    per attempt 44000000 input and 460000 output tokens; 2 attempt(s)", output)
        self.assertIn("at most   $500.000000: $250.000000 per attempt, each attempt stops at its $250 cost cap", output)
        self.assertIn("balance   $118.250000 available, $100.000000 needed to start a thinking-light job", output)
        self.assertIn("note      The build and run have no network access: include every dependency the image lacks in the source archive.", output)
        request = json.loads(self.fake.state.requests_to("POST", r"^/v1/quotes$")[-1]["body"])
        self.assertEqual(
            (request["mode"], request["optimize"]),
            ("thinking-light", {"build": "./build.sh", "run": "python3 run.py", "verify": "python3 verify.py", "kernel": "square_matrix_mul"}),
        )
        self.assertNotIn("note", self.run_cli("estimate", EXAMPLE_DIRECTORY)[1])

    def test_estimate_prints_the_typical_range_and_takes_the_attempt_cost_cap(self) -> None:
        thinking_job(self.directory)
        manifest = os.path.join(self.directory, "marstrace.toml")
        with open(manifest) as manifest_file:
            text = manifest_file.read()
        with open(manifest, "w") as manifest_file:
            manifest_file.write(text.replace("[limits]\n", "[limits]\nmax_attempt_cost_usd = 100\n"))
        self.fake.state.typical_micro_usd = {"low_micro_usd": "30000000", "high_micro_usd": "80000000", "jobs": 12}
        status, output, error = self.run_cli("estimate", self.directory)
        self.assertEqual(status, 0, error)
        self.assertIn("typical   $30.000000 to $80.000000 (the middle half of the last 12 thinking-light jobs)", output)
        self.assertIn("at most   $200.000000: $100.000000 per attempt, each attempt stops at its $100 cost cap", output)
        request = json.loads(self.fake.state.requests_to("POST", r"^/v1/quotes$")[-1]["body"])
        self.assertEqual(request["limits"]["max_attempt_cost_usd"], 100)

    def test_a_thinking_heavy_job_needs_its_own_minimum(self) -> None:
        thinking_job(self.directory, mode="thinking-heavy")
        status, output, error = self.run_cli("submit", self.directory, "--yes")
        self.assertEqual(status, 1)
        self.assertIn("needed to start a thinking-heavy job", output)
        self.assertIn("$300.000000 needed to start", output)
        self.assertIn("refused   A thinking-heavy job needs at least $300 of available credit", output)
        self.assertEqual(self.fake.state.requests_to("POST", r"^/v1/jobs$"), [])
        self.fake.state.available_micro_usd = 400_000_000
        status, output, error = self.run_cli("submit", self.directory, "--yes")
        self.assertEqual(status, 0, error)
        self.assertIn("held      $300.000000", output)

    def test_job_and_submit_wait_print_the_optimization_progress(self) -> None:
        thinking_job(self.directory)
        self.fake.state.hold_status = "running"
        status, output, error = self.run_cli("submit", self.directory, "--yes")
        self.assertEqual(status, 0, error)
        self.assertNotIn("optimize  ", output)
        job_id = next(iter(self.fake.state.map_job))
        for unused_step in range(3):
            urllib.request.urlopen(
                urllib.request.Request(
                    f"{self.fake.api_url}/v1/jobs/{job_id}/wait?timeout_seconds=1",
                    headers={"Authorization": f"Bearer {API_KEY}"},
                )
            ).close()
        status, output, error = self.run_cli("job", job_id)
        self.assertEqual(status, 0, error)
        self.assertIn("status    running", output)
        self.assertIn("optimize  optimizing, iteration 3: 2 kept, 1 reverted, best speedup 1.37x, 1820 s of 3600 s", output)
        self.fake.reset()
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        self.assertIn("optimize optimizing, iteration 3", error)
        self.assertIn("optimize writing, iteration 6", error)
        self.assertIn("optimize  writing, iteration 6: 3 kept, 3 reverted, best speedup 1.41x, 3240 s of 3600 s", output)
        self.assertIn(
            "optimized improved, best speedup 1.41x over 2 configuration(s), correctness passed, 6 iteration(s): 3 kept, 3 reverted",
            output,
        )

    def test_fetch_writes_the_optimization_and_show_prints_it(self) -> None:
        thinking_job(self.directory)
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 0, error)
        job_id = next(iter(self.fake.state.map_job))
        results = os.path.join(self.directory, "marstrace-results", job_id)
        optimization = os.path.join(results, "optimization")
        self.assertIn("optimization: improved, correctness passed, best speedup 1.41x", output)
        self.assertRegex(output, r"n1024\s+812.4\s+590.1\s+1.38x\s+1.2%\s+yes")
        self.assertIn(f"patch     {os.path.join(optimization, 'optimized.patch')}", output)
        self.assertIn(f"reports   {os.path.join(optimization, 'performance_report.md')}", output)
        self.assertNotIn(f"saved     {os.path.join(optimization, 'optimized.patch')}", output)
        self.assertEqual(
            sorted(os.listdir(optimization)),
            ["code_modification_report.md", "iterations", "optimization_process_report.md", "optimized.patch", "performance_report.md"],
        )
        status, output, error = self.run_cli("fetch", job_id, "-o", os.path.join(self.directory, "again"))
        self.assertEqual(status, 0, error)
        self.assertTrue(os.path.isfile(os.path.join(self.directory, "again", "optimization", "optimized.patch")))
        trace = os.path.join(results, "marstrace.json")
        status, output, error = self.run_cli("show", trace, "--optimization")
        self.assertEqual(status, 0, error)
        self.assertIn("kept      iter_001_shared_tiles 1.41x", output)
        self.assertIn(os.path.join(optimization, "optimized.patch"), output)
        status, output, error = self.run_cli("show", trace, "--optimization", "--json")
        self.assertEqual(json.loads(output)["list_config"][1]["name"], "n2048")
        self.assertIn("mainloop", self.run_cli("show", trace, "--stats")[1])
        self.assertIn("optimization: this report carries none", self.run_cli("show", os.path.join(self.directory, "again", "marstrace.json").replace("again", "missing"), "--optimization")[1])

    def test_fetch_refuses_an_unsafe_deliverable(self) -> None:
        thinking_job(self.directory)
        with open(os.path.join(FIXTURE_DIRECTORY, "optimization_section.json")) as section_file:
            section = json.load(section_file)
        section["data"]["list_file"][0]["path"] = "../../escape.md"
        self.fake.state.optimization_section = section
        status, output, error = self.run_cli("submit", self.directory, "--yes", "--wait")
        self.assertEqual(status, 1)
        self.assertIn("unsafe path '../../escape.md'; nothing was written", error)
        self.assertFalse(os.path.exists(os.path.join(self.directory, "marstrace-results", "escape.md")))

    def test_cubin_find_copies_into_the_workspace(self) -> None:
        cache = os.path.join(self.directory, "cache")
        os.makedirs(cache)
        shutil.copyfile(os.path.join(self.directory, "matmul.cubin"), os.path.join(cache, "matmul.cubin"))
        job = os.path.join(self.directory, "job")
        with mock.patch("marstrace.binary.DslCache.default_roots", return_value=[]):
            status, output, error = self.run_cli("cubin", "find", "square", "--dir", cache, "--copy-to", job)
        self.assertEqual(status, 0, error)
        self.assertIn("[0] square_matrix_mul", output)
        self.assertIn("add it to [workspace] cubins", output)
        self.assertTrue(os.path.isfile(os.path.join(job, "matmul.cubin")))

    def test_cubin_show(self) -> None:
        status, output, _ = self.run_cli("cubin", "show", os.path.join(self.directory, "matmul.cubin"))
        self.assertEqual(status, 0)
        self.assertIn("cubin, sm_90a,", output)
        self.assertIn("square_matrix_mul", output)

    def test_missing_key_is_reported(self) -> None:
        with mock.patch.dict(os.environ, {"MARSTRACE_API_KEY": ""}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(CommandLine.run(["credit"]), 1)
        self.assertIn("marstrace: set MARSTRACE_API_KEY", stderr.getvalue())
        self.assertIn("console.marscompute.ai/tenant/api-keys", stderr.getvalue())

    def test_guide_lists_and_prints_the_skills(self) -> None:
        status, output, _ = self.run_cli("guide")
        self.assertEqual(status, 0)
        self.assertRegex(output, r"submit\s+submit a kernel")
        self.assertRegex(output, r"bubbles\s+find where warps wait")
        self.assertRegex(output, r"remote\s+set up an account")
        self.assertRegex(output, r"read\s+gate a fetched trace")
        status, output, _ = self.run_cli("guide", "read")
        self.assertEqual(status, 0)
        self.assertTrue(output.startswith("# Reading a MarsTrace report"))
        for topic in ("submit", "timeline", "bubbles", "stats"):
            status, output, _ = self.run_cli("guide", topic)
            self.assertEqual(status, 0)
            self.assertTrue(output.startswith("# "))
            self.assertNotIn("name: marstrace-", output)


if __name__ == "__main__":
    unittest.main()
