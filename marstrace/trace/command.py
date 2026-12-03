import argparse
import importlib
import json
from pathlib import Path
from typing import Any
from prettytable import PrettyTable
from marstrace.error import TraceFileError
from marstrace.trace.bubbles import BubbleFinder
from marstrace.trace.compare import TraceComparison
from marstrace.trace.model import TraceRun
from marstrace.trace.stats import TraceStats
from marstrace.trace.timeline import TimelineView


class TraceCommands:
    """``marstrace timeline``, ``bubbles``, ``stats`` and ``compare``: read a trace result in a terminal."""

    PNG_MODULE = "cairosvg"
    LABEL_CHARS_MAX = 48

    @staticmethod
    def _print_json(value: Any) -> None:
        """Print a value as indented JSON."""
        print(json.dumps(value, indent=1, ensure_ascii=False))

    @staticmethod
    def _print_header(map_header: dict[str, Any]) -> None:
        """Print what the run is."""
        grid = "x".join(str(value) for value in map_header["grid"]) if map_header["grid"] else "?"
        block = "x".join(str(value) for value in map_header["block"]) if map_header["block"] else "?"
        print(map_header["kernel_short"])
        print(
            f"run {map_header['run']} of {map_header['runs']}, grid {grid}, block {block}, "
            f"{map_header['records']} records, {map_header['rows']} rows in {map_header['blocks']} blocks, "
            f"span {map_header['span']} {map_header['unit']}; region kinds {map_header['kinds']}"
        )
        print()

    @staticmethod
    def _table(
        list_field: list[str],
        list_row: list[list[Any]],
    ) -> str:
        """A plain table."""
        table = PrettyTable(list_field)
        table.align = "r"
        for name in list_field[:1]:
            table.align[name] = "l"
        for row in list_row:
            table.add_row(row)
        return table.get_string()

    @staticmethod
    def _short(text: str | None) -> str:
        """A region name cut to fit a table."""
        if text is None:
            return "(row start)"
        return text if len(text) <= TraceCommands.LABEL_CHARS_MAX else text[: TraceCommands.LABEL_CHARS_MAX - 1] + "…"

    @staticmethod
    def timeline(args: argparse.Namespace) -> None:
        """Print a block's timeline, or write it as SVG or PNG."""
        run = TraceRun.load(args.result, args.run)
        view = TimelineView.build(
            run=run,
            block=args.block,
            by=args.by,
            window_from=args.window_from,
            window_to=args.window_to,
        )
        if args.svg or args.png:
            svg = view.render_svg(
                title=args.title,
                zoom=TraceCommands.parse_zoom(args.zoom),
            )
            if args.svg:
                Path(args.svg).write_text(svg)
                print(f"wrote {args.svg}")
            if args.png:
                try:
                    cairosvg = importlib.import_module(TraceCommands.PNG_MODULE)
                except ImportError as err:
                    raise TraceFileError("--png needs cairosvg (and the cairo library): pip install 'mars-trace[png]', or use --svg") from err
                cairosvg.svg2png(bytestring=svg.encode(), write_to=args.png, scale=2.0)
                print(f"wrote {args.png}")
            return
        if args.json:
            TraceCommands._print_json(view.to_json())
            return
        print(
            view.render_text(
                width=args.width,
                is_color=args.color,
            )
        )

    @staticmethod
    def parse_zoom(text: str | None) -> tuple[float, float] | None:
        """``FROM:TO`` as two numbers, or None; the MCP tool reads its zoom the same way."""
        if text is None:
            return None
        first, separator, second = text.partition(":")
        try:
            return (float(first), float(second)) if separator else None
        except ValueError as err:
            raise TraceFileError(f"--zoom {text!r}: write it as FROM:TO, such as 53:62") from err

    @staticmethod
    def bubbles(args: argparse.Namespace) -> None:
        """Print where the run's rows have gaps or wait."""
        run = TraceRun.load(args.result, args.run)
        report = BubbleFinder.report(
            run=run,
            top=args.top,
            min_duration=args.min,
        )
        if args.json:
            TraceCommands._print_json(report)
            return
        unit = run.unit
        TraceCommands._print_header(report)
        print("Bubbles by role (gap: no work or wait region open; wait: inside a wait region)")
        print(
            TraceCommands._table(
                ["role", "rows", f"row time {unit}", f"gap {unit}", f"wait {unit}", "bubble %", f"per row {unit}"],
                [
                    [role["role"], role["rows"], role["row_time"], role["gap"], role["wait"], role["bubble_pct"], role["per_row"]]
                    for role in report["by_role"]
                ],
            )
        )
        print()
        print("Where they sit (largest total first)")
        print(
            TraceCommands._table(
                ["role", "kind", "after", "before", "count", f"p50 {unit}", f"total {unit}", "share %"],
                [
                    [
                        location["role"],
                        location["kind"],
                        TraceCommands._short(location["after"]),
                        TraceCommands._short(location["before"]),
                        location["count"],
                        location["p50"],
                        location["total"],
                        location["share_pct"],
                    ]
                    for location in report["by_location"][: args.top]
                ],
            )
        )
        print()
        print("By iteration (bubble time per iteration of each role; --json lists every iteration)")
        list_iteration_row = []
        for role in run.list_role():
            list_role_iteration = [item for item in report["by_iteration"] if item["role"] == role]
            if not list_role_iteration:
                continue
            first = list_role_iteration[0]
            last = list_role_iteration[-1]
            worst = max(list_role_iteration, key=lambda item: item["mean"])
            list_iteration_row.append(
                [role, len(list_role_iteration), first["mean"], last["mean"], f"{worst['iteration']} ({worst['mean']})"]
            )
        print(
            TraceCommands._table(
                ["role", "iterations", f"first mean {unit}", f"last mean {unit}", f"worst iteration (mean {unit})"],
                list_iteration_row,
            )
        )
        print()
        print(f"Longest {len(report['longest'])}")
        print(
            TraceCommands._table(
                ["where", "role", "kind", f"at {unit}", f"duration {unit}", "after", "before", "iteration"],
                [
                    [
                        bubble["where"],
                        bubble["role"],
                        bubble["kind"],
                        bubble["at"],
                        bubble["duration"],
                        TraceCommands._short(bubble["after"]),
                        TraceCommands._short(bubble["before"]),
                        bubble["iteration"],
                    ]
                    for bubble in report["longest"]
                ],
            )
        )

    @staticmethod
    def stats(args: argparse.Namespace) -> None:
        """Print the run's region, role and overlap statistics."""
        run = TraceRun.load(args.result, args.run)
        report = TraceStats.report(
            run=run,
            top=args.top,
        )
        if args.json:
            TraceCommands._print_json(report)
            return
        unit = run.unit
        TraceCommands._print_header(report)
        print("Regions (largest total first)")
        print(
            TraceCommands._table(
                ["region", "role", "kind", "count", f"p50 {unit}", f"p95 {unit}", f"max {unit}", f"total {unit}", "share %"],
                [
                    [
                        TraceCommands._short(region["region"]),
                        region["role"],
                        region["kind"],
                        region["count"],
                        region["p50"],
                        region["p95"],
                        region["max"],
                        region["total"],
                        region["share_pct"],
                    ]
                    for region in report["regions"]
                ],
            )
        )
        print()
        print("Roles (iteration: time between starts of the iteration region; work/wait/gap: share of the measured row time)")
        print(
            TraceCommands._table(
                ["role", "rows", "iteration region", "iterations/row", f"iteration p50 {unit}", f"p95 {unit}", "work %", "wait %", "gap %"],
                [
                    [
                        role["role"],
                        role["rows"],
                        TraceCommands._short(role["iteration_region"]),
                        role["iterations_per_row"],
                        role["iteration"]["p50"],
                        role["iteration"]["p95"],
                        "" if role["work_pct"] is None else role["work_pct"],
                        "" if role["wait_pct"] is None else role["wait_pct"],
                        "" if role["gap_pct"] is None else role["gap_pct"],
                    ]
                    for role in report["roles"]
                ],
            )
        )
        overlap = report["overlap"]
        print()
        print(
            f"Overlap: in {overlap['two_or_more_roles_pct']}% of a block's working time two or more roles work "
            f"at once ({overlap['blocks']} blocks)"
        )
        print(
            "  "
            + ", ".join(f"{role['role']} {role['overlapped_pct']}%" for role in overlap["by_role"])
            + " of each role's working time overlaps another role"
        )
        print()
        print(f"Slowest {len(report['slowest'])} intervals")
        print(
            TraceCommands._table(
                ["region", "role", "where", "iteration", f"at {unit}", f"duration {unit}"],
                [
                    [
                        TraceCommands._short(slow["region"]),
                        slow["role"],
                        slow["where"],
                        slow["iteration"],
                        slow["at"],
                        slow["duration"],
                    ]
                    for slow in report["slowest"]
                ],
            )
        )

    @staticmethod
    def compare(args: argparse.Namespace) -> None:
        """Print two runs side by side."""
        before = TraceRun.load(args.before, args.run)
        after = TraceRun.load(args.after, args.after_run if args.after_run is not None else args.run)
        report = TraceComparison.report(
            before=before,
            after=after,
        )
        if args.json:
            TraceCommands._print_json(report)
            return
        unit = before.unit

        def change(value: float | None) -> str:
            return "" if value is None else f"{value:+.1f}%"

        print(f"before: {report['before']['file']} (run {report['before']['run']}), span {report['before']['span']} {unit}")
        print(f"after:  {report['after']['file']} (run {report['after']['run']}), span {report['after']['span']} {unit}")
        print(
            f"span {change(report['span_change_pct'])}; roles working at once "
            f"{report['overlap_before_pct']}% -> {report['overlap_after_pct']}% of working time"
        )
        print()
        print(
            TraceCommands._table(
                ["region", "count", f"p50 before {unit}", f"p50 after {unit}", "p50 change", f"total before {unit}", f"total after {unit}"],
                [
                    [
                        TraceCommands._short(region["region"]),
                        f"{region['count_before']} -> {region['count_after']}",
                        "" if region["p50_before"] is None else region["p50_before"],
                        "" if region["p50_after"] is None else region["p50_after"],
                        change(region["p50_change_pct"]),
                        "" if region["total_before"] is None else region["total_before"],
                        "" if region["total_after"] is None else region["total_after"],
                    ]
                    for region in report["regions"]
                ],
            )
        )
        print()
        print(
            TraceCommands._table(
                ["role", f"iteration p50 before {unit}", f"after {unit}", "change", "bubble % before", "after"],
                [
                    [
                        role["role"],
                        "" if role["iteration_p50_before"] is None else role["iteration_p50_before"],
                        "" if role["iteration_p50_after"] is None else role["iteration_p50_after"],
                        change(role["iteration_change_pct"]),
                        "" if role["bubble_pct_before"] is None else role["bubble_pct_before"],
                        "" if role["bubble_pct_after"] is None else role["bubble_pct_after"],
                    ]
                    for role in report["roles"]
                ],
            )
        )

    @staticmethod
    def _add_result(
        parser: argparse.ArgumentParser,
        name: str = "result",
    ) -> None:
        """The trace result a command reads, and which of its runs."""
        parser.add_argument(
            name,
            help="a trace result: marstrace.json of a fetched job, or a trace report (.json)",
        )
        parser.add_argument(
            "--run",
            type=int,
            default=0,
            help="which run of the file, from 0 (default 0)",
        )

    @staticmethod
    def _add_json(parser: argparse.ArgumentParser) -> None:
        """The option that prints JSON for an agent to read."""
        parser.add_argument(
            "--json",
            action="store_true",
            help="print JSON instead of tables",
        )

    @staticmethod
    def register(subparsers: argparse._SubParsersAction) -> None:
        """Add the commands to the ``marstrace`` command line."""
        timeline = subparsers.add_parser(
            name="timeline",
            help="draw a block's warps or roles over time, in the terminal or as SVG/PNG",
        )
        TraceCommands._add_result(timeline)
        timeline.add_argument("--block", type=int, default=None, help="the block (CTA) to draw; default: the one with the most intervals")
        timeline.add_argument("--by", choices=[TimelineView.BY_WARP, TimelineView.BY_ROLE], default=TimelineView.BY_WARP, help="a lane per warp (default) or per role")
        timeline.add_argument("--from", dest="window_from", type=float, default=None, help="window start, in us (or cycles) from the kernel start")
        timeline.add_argument("--to", dest="window_to", type=float, default=None, help="window end, in us (or cycles) from the kernel start")
        timeline.add_argument("--width", type=int, default=TimelineView.WIDTH_DEFAULT, help=f"time columns in the terminal (default {TimelineView.WIDTH_DEFAULT})")
        timeline.add_argument("--color", action="store_true", help="colour each role with ANSI codes")
        timeline.add_argument("--svg", default=None, help="write the timeline as an SVG image to this file")
        timeline.add_argument("--png", default=None, help="write it as PNG (needs cairosvg)")
        timeline.add_argument("--zoom", default=None, help="with --svg/--png: draw the window FROM:TO again below, enlarged, in us (or cycles)")
        timeline.add_argument("--title", default=None, help="the image's title (default: the kernel's name)")
        TraceCommands._add_json(timeline)
        timeline.set_defaults(func=TraceCommands.timeline)

        bubbles = subparsers.add_parser(
            name="bubbles",
            help="find where warps wait or have gaps: by role, by location, by iteration, and the longest",
        )
        TraceCommands._add_result(bubbles)
        bubbles.add_argument("--top", type=int, default=BubbleFinder.TOP_DEFAULT, help=f"rows of each list (default {BubbleFinder.TOP_DEFAULT})")
        bubbles.add_argument("--min", type=float, default=0.0, help="ignore bubbles shorter than this, in us (or cycles)")
        TraceCommands._add_json(bubbles)
        bubbles.set_defaults(func=TraceCommands.bubbles)

        stats = subparsers.add_parser(
            name="stats",
            help="region durations, iteration time per role, overlap between roles, slowest intervals",
        )
        TraceCommands._add_result(stats)
        stats.add_argument("--top", type=int, default=TraceStats.TOP_DEFAULT, help=f"slowest intervals to list (default {TraceStats.TOP_DEFAULT})")
        TraceCommands._add_json(stats)
        stats.set_defaults(func=TraceCommands.stats)

        compare = subparsers.add_parser(
            name="compare",
            help="compare two trace results, such as before and after a change",
        )
        compare.add_argument("before", help="the reference trace result")
        compare.add_argument("after", help="the trace result to compare with it")
        compare.add_argument("--run", type=int, default=0, help="which run of each file (default 0)")
        compare.add_argument("--after-run", type=int, default=None, help="another run of the second file")
        TraceCommands._add_json(compare)
        compare.set_defaults(func=TraceCommands.compare)
