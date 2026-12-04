import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
from fake_service import EXAMPLE_DIRECTORY, FIXTURE_DIRECTORY
from marstrace.binary import DslCache, KernelBinary
from marstrace.cli import CommandLine
from marstrace.trace.model import TraceRun
from marstrace.workflow import MarsTraceWorkflow

REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_without_key(*list_argument: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    environment = {key: value for key, value in os.environ.items() if key != "MARSTRACE_API_KEY"}
    with (
        mock.patch.dict(os.environ, environment, clear=True),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        status = CommandLine.run(list(list_argument))
    return status, stdout.getvalue(), stderr.getvalue()


class WithoutKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.directory)
        shutil.copytree(EXAMPLE_DIRECTORY, self.directory, dirs_exist_ok=True)

    def test_hardware_lists_the_published_gpus(self) -> None:
        status, output, _ = run_without_key("hardware")
        self.assertEqual(status, 0)
        self.assertIn("marscompute.ai/marstrace", output)
        self.assertRegex(output, r"b300\s+B300\s+sm_103a\s+offered")
        status, output, _ = run_without_key("hardware", "--json")
        answer = json.loads(output)
        self.assertTrue(answer["published"])
        self.assertEqual([entry["architecture"] for entry in answer["hardware"]], ["sm_90a", "sm_100a", "sm_103a"])

    def test_check_passes_a_good_job_and_names_a_wrong_target(self) -> None:
        status, output, _ = run_without_key("check", self.directory)
        self.assertEqual(status, 0)
        self.assertIn("cubin matmul.cubin: sm_90a", output)
        status, _, stderr = run_without_key("check", self.directory, "--hardware", "b300")
        self.assertEqual(status, 1)
        self.assertIn("targets sm_90a, but b300 is sm_103a", stderr)

    def test_a_family_cubin_is_sent_to_its_own_hardware(self) -> None:
        shutil.copy(os.path.join(FIXTURE_DIRECTORY, "k_sm_100f.cubin"), os.path.join(self.directory, "matmul.cubin"))
        status, _, stderr = run_without_key("check", self.directory, "--hardware", "b300")
        self.assertEqual(status, 1)
        self.assertIn("targets sm_100f, a family cubin", stderr)
        self.assertIn("architecture is sm_100", stderr)
        self.assertNotIn("rebuild", stderr)

    def test_estimate_checks_the_manifest_before_asking_for_a_key(self) -> None:
        with open(os.path.join(self.directory, "marstrace.toml"), "a", encoding="utf-8") as manifest:
            manifest.write("\nhardwar = 'h200'\n")
        status, _, stderr = run_without_key("estimate", self.directory)
        self.assertEqual(status, 1)
        self.assertIn("hardwar", stderr)
        self.assertNotIn("MARSTRACE_API_KEY", stderr)

    def test_the_signup_steps_say_there_is_no_approval(self) -> None:
        status, _, stderr = run_without_key("credit")
        self.assertEqual(status, 1)
        self.assertIn("needs no approval", stderr)
        self.assertIn("tenant/billing/profile", stderr)
        self.assertIn("MarsTrace under Models", stderr)


class CubinTargetTests(unittest.TestCase):
    def test_the_target_keeps_its_a_or_f_suffix(self) -> None:
        for name, target in (("k_sm_100.cubin", "sm_100"), ("k_sm_100a.cubin", "sm_100a"), ("k_sm_100f.cubin", "sm_100f")):
            binary = KernelBinary.load(os.path.join(FIXTURE_DIRECTORY, name))
            self.assertEqual(binary.target(), target)
            self.assertTrue(binary.runs_on("sm_100a"))
        self.assertEqual(KernelBinary.load(os.path.join(EXAMPLE_DIRECTORY, "matmul.cubin")).target(), "sm_90a")

    def test_find_copies_under_the_name_asked(self) -> None:
        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as job:
            shutil.copy(os.path.join(FIXTURE_DIRECTORY, "k_sm_100a.cubin"), os.path.join(cache, "a" * 120 + ".cubin"))
            found = DslCache.search(pattern="k", list_directory=[cache], copy_to=job, pick=0, copy_as="k.cubin")
            self.assertEqual(found["copied_to"], os.path.join(job, "k.cubin"))
            self.assertTrue(os.path.isfile(os.path.join(job, "k.cubin")))


class WordingTests(unittest.TestCase):
    def test_show_help_uses_the_client_words(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit):
            CommandLine.run(["show", "--help"])
        self.assertNotIn("Section_IntraKernelTrace", stdout.getvalue())
        self.assertNotIn("payload tick", stdout.getvalue())

    def test_kernel_names_are_shortened_for_headings(self) -> None:
        self.assertEqual(
            TraceRun.short_kernel("kernel_cutlass_kernel_flash_attncuteflash_fwd_sm100FlashAttentionForwardSm100_object_at__tensor0000o1"),
            "flash_attncuteflash_fwd_sm100 FlashAttentionForwardSm100",
        )
        self.assertEqual(TraceRun.short_kernel("_ZN9deep_gemm4implILi1EEEvv"), "deep_gemm::impl<…>")
        self.assertEqual(TraceRun.short_kernel("square_matrix_mul"), "square_matrix_mul")

    def test_a_cap_that_ended_the_session_is_named(self) -> None:
        list_line = MarsTraceWorkflow.ending_lines(
            quality="unusable",
            list_reason_code=["no_trace_produced", "agent_input_cap_reached"],
        )
        self.assertEqual(list_line[0], "quality   unusable no_trace_produced, agent_input_cap_reached")
        self.assertEqual(len(list_line), 2)
        self.assertIn("[agent] max_input_tokens", list_line[1])
        self.assertIn("max_attempt_cost_usd", list_line[1])
        self.assertEqual(MarsTraceWorkflow.ending_lines(quality="usable", list_reason_code=[]), ["quality   usable"])

    def test_the_samples_read_offline(self) -> None:
        for name in ("fa4-b300.json", "fa4-b300-correction-waits.json"):
            status, output, _ = run_without_key("bubbles", os.path.join(REPOSITORY, "examples", "traces", name), "--json")
            self.assertEqual(status, 0)
            self.assertTrue(json.loads(output)["by_role"])
        status, output, _ = run_without_key("bubbles", os.path.join(REPOSITORY, "examples", "traces", "fa4-b300-correction-waits.json"), "--json")
        self.assertGreater(json.loads(output)["by_role"][0]["wait"], 0)
        status, output, _ = run_without_key("show", os.path.join(REPOSITORY, "examples", "traces", "fa4-b300.json"), "--analysis")
        self.assertEqual(status, 0)
        self.assertIn("findings", output)


if __name__ == "__main__":
    unittest.main()
