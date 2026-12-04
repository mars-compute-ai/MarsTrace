import contextlib
import io
import json
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from marstrace.cli import CommandLine
from marstrace.trace.bubbles import Bubble, BubbleFinder
from marstrace.trace.model import Segment, TraceRun
from marstrace.trace.stats import TraceStats
from marstrace.trace.timeline import TimelineView

REPOSITORY = Path(__file__).resolve().parent.parent
# four CTAs of a FlashAttention-4 forward trace on a B300: five roles, one region per tile
TILES = str(REPOSITORY / "examples" / "traces" / "fa4-b300.json")
OTHER_CTAS = str(REPOSITORY / "examples" / "traces" / "fa4-b300-other-ctas.json")
# two CTAs of the correction warps of the same kernel: a wait region and a work region per KV block
WAITS = str(REPOSITORY / "tests" / "fixtures" / "fa4-b300-correction-waits.json")


def run_cli(*list_argument: str) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        status = CommandLine.run(list(list_argument))
    return status, stdout.getvalue(), stderr.getvalue()


class TraceRunTests(unittest.TestCase):
    def test_a_delivered_trace_loads_as_rows_by_role(self) -> None:
        run = TraceRun.load(TILES)
        self.assertEqual(run.clock_type, "gpu")
        self.assertEqual(run.list_block(), [0, 37, 88, 120])
        self.assertEqual(
            run.list_role(),
            ["Softmax Warp", "MMA Warp", "Load Warp", "Correction Warp", "Epilogue Warp"],
        )
        list_row = run.rows_of_block(88)
        self.assertEqual(len(list_row), 15)
        self.assertEqual([row.warp for row in list_row if row.role == "Softmax Warp"], list(range(8)))
        mma = next(row for row in list_row if row.role == "MMA Warp")
        self.assertEqual([segment.iteration for segment in mma.list_segment], list(range(len(mma.list_segment))))
        self.assertTrue(all(earlier.end <= later.start for earlier, later in zip(mma.list_segment, mma.list_segment[1:])))

    def test_a_wait_is_read_from_where_the_region_starts(self) -> None:
        self.assertEqual(TraceRun.kind_from_label("correction wait for score stage: one KV block"), "wait")
        self.assertEqual(TraceRun.kind_from_label("load KV stage wait to TMA issue"), "wait")
        self.assertEqual(TraceRun.kind_from_label("load TMA issue to next stage wait"), "work")
        run = TraceRun.load(WAITS)
        self.assertEqual(run.map_region_kind["correction wait for score stage: one KV block"], "wait")
        self.assertEqual(run.map_region_kind["correction O rescale: one KV block"], "work")
        self.assertFalse(run.is_kind_declared)

    def test_a_missing_file_or_run_is_refused(self) -> None:
        status, _, stderr = run_cli("stats", "no-such-file.json")
        self.assertEqual(status, 1)
        self.assertIn("no such file", stderr)
        status, _, stderr = run_cli("stats", TILES, "--run", "3")
        self.assertEqual(status, 1)
        self.assertIn("out of range", stderr)


class BubbleTests(unittest.TestCase):
    def test_waits_and_gaps_add_up_per_role(self) -> None:
        run = TraceRun.load(WAITS)
        list_bubble = BubbleFinder.find(run)
        self.assertTrue(any(bubble.kind == Bubble.KIND_WAIT for bubble in list_bubble))
        self.assertTrue(any(bubble.kind == Bubble.KIND_GAP for bubble in list_bubble))
        for bubble in list_bubble:
            self.assertGreaterEqual(bubble.duration, 0)
        report = BubbleFinder.report(run)
        role = report["by_role"][0]
        self.assertEqual(role["role"], "Correction Warp")
        wait = sum(bubble.duration for bubble in list_bubble if bubble.kind == Bubble.KIND_WAIT)
        self.assertAlmostEqual(role["wait"], run.to_unit(wait), places=2)
        self.assertAlmostEqual(sum(location["share_pct"] for location in report["by_location"]), 100.0, delta=0.5)
        self.assertLessEqual(len(report["longest"]), BubbleFinder.TOP_DEFAULT)

    def test_the_command_prints_tables_and_json(self) -> None:
        status, output, _ = run_cli("bubbles", WAITS)
        self.assertEqual(status, 0)
        self.assertIn("Bubbles by role", output)
        self.assertIn("correction wait for score stage", output)
        status, output, _ = run_cli("bubbles", WAITS, "--json", "--min", "1")
        self.assertEqual(status, 0)
        report = json.loads(output)
        self.assertTrue(all(bubble["duration"] >= 1 for bubble in report["longest"]))


class NestedWaitTests(unittest.TestCase):
    def test_a_wait_inside_another_wait_counts_once(self) -> None:
        def segment(label: str, kind: str, start: int, end: int) -> Segment:
            return Segment(label=label, role="MMA", kind=kind, start=start, end=end, iteration=0)

        list_segment = [
            segment("epilogue wait", TraceRun.KIND_WAIT, 0, 100),
            segment("k wait", TraceRun.KIND_WAIT, 10, 30),
            segment("mma issue", TraceRun.KIND_WORK, 30, 40),
            segment("k wait", TraceRun.KIND_WAIT, 40, 60),
            segment("store", TraceRun.KIND_WORK, 120, 150),
        ]
        list_piece = BubbleFinder.innermost_pieces(list_segment)
        self.assertEqual([(start, end, holder.label if holder else None) for start, end, holder in list_piece], [
            (0, 10, "epilogue wait"),
            (10, 30, "k wait"),
            (30, 40, "mma issue"),
            (40, 60, "k wait"),
            (60, 100, "epilogue wait"),
            (100, 120, None),
            (120, 150, "store"),
        ])
        wait = sum(end - start for start, end, holder in list_piece if holder is not None and holder.kind == TraceRun.KIND_WAIT)
        self.assertEqual(wait, 90)
        self.assertLessEqual(wait, 150)


class StatsTests(unittest.TestCase):
    def test_regions_roles_and_overlap(self) -> None:
        report = TraceStats.report(TraceRun.load(TILES), top=3)
        self.assertEqual(len(report["regions"]), 5)
        self.assertEqual(report["regions"][0]["region"], "softmax: one tile")
        self.assertAlmostEqual(sum(region["share_pct"] for region in report["regions"]), 100.0, delta=0.5)
        softmax = report["roles"][0]
        self.assertEqual(softmax["role"], "Softmax Warp")
        self.assertGreater(softmax["iteration"]["p50"], 0)
        self.assertGreater(report["overlap"]["two_or_more_roles_pct"], 90)
        self.assertEqual(len(report["slowest"]), 3)

    def test_the_command_prints_tables_and_json(self) -> None:
        status, output, _ = run_cli("stats", TILES)
        self.assertEqual(status, 0)
        self.assertIn("Regions (largest total first)", output)
        self.assertIn("Overlap:", output)
        status, output, _ = run_cli("stats", TILES, "--json")
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output)["unit"], "us")

    def test_compare_matches_regions_by_name(self) -> None:
        status, output, _ = run_cli("compare", TILES, OTHER_CTAS, "--json")
        self.assertEqual(status, 0)
        report = json.loads(output)
        self.assertEqual({region["region"] for region in report["regions"]}, {"softmax: one tile", "mma: one tile", "load: one tile", "correction: one tile", "epilogue: one tile O store"})
        self.assertTrue(all(region["p50_change_pct"] is not None for region in report["regions"]))
        status, output, _ = run_cli("compare", TILES, TILES)
        self.assertEqual(status, 0)
        self.assertIn("span +0.0%", output)


class TimelineTests(unittest.TestCase):
    def test_the_terminal_timeline_draws_every_warp_of_the_block(self) -> None:
        status, output, _ = run_cli("timeline", TILES, "--block", "88", "--width", "60")
        self.assertEqual(status, 0)
        list_lane = [line for line in output.splitlines() if line.endswith("|") and "|" in line[:30]]
        self.assertEqual(len(list_lane), 15)
        self.assertTrue(all(len(line.split("|")[1]) == 60 for line in list_lane))
        self.assertIn("▒", output)
        status, output, _ = run_cli("timeline", TILES, "--by", "role", "--from", "50", "--to", "60")
        self.assertEqual(status, 0)
        self.assertIn("window 50.0-60.0 us", output)

    def test_an_svg_and_its_zoom_parse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.svg"
            status, _, _ = run_cli("timeline", TILES, "--block", "88", "--by", "role", "--zoom", "53:62", "--svg", str(path))
            self.assertEqual(status, 0)
            root = ElementTree.parse(path).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            text = path.read_text()
            self.assertIn("zoom: 53.0 to 62.0", text)
            self.assertIn("#1", text)

    def test_json_lanes_hold_the_window(self) -> None:
        view = TimelineView.build(TraceRun.load(TILES), block=88, window_from=53, window_to=62)
        document = view.to_json()
        self.assertEqual(document["window"], [53.0, 62.0])
        for lane in document["lanes"]:
            for interval in lane["intervals"]:
                self.assertLess(interval["start"], 62.0)
                self.assertGreater(interval["start"] + interval["duration"], 53.0)

    def test_a_nested_region_shows_through_the_one_around_it(self) -> None:
        def segment(label: str, start: int, end: int) -> Segment:
            return Segment(label=label, role="Consumer", kind=TraceRun.KIND_WORK, start=start, end=end, iteration=0)

        list_segment = [segment("mainloop", 0, 1_000), segment("issue", 100, 160), segment("wait", 160, 400)]
        cover = TimelineView._innermost_cover(list_segment=list_segment, bin_start=150, bin_end=450)
        self.assertEqual(max(cover, key=lambda key: cover[key]), ("wait", 0))
        self.assertEqual(cover[("mainloop", 0)], 50)
        self.assertEqual(cover[("issue", 0)], 10)

    def test_an_empty_block_is_refused(self) -> None:
        status, _, stderr = run_cli("timeline", TILES, "--block", "5")
        self.assertEqual(status, 1)
        self.assertIn("recorded nothing", stderr)


if __name__ == "__main__":
    unittest.main()
