import json
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from marstrace.error import TraceFileError
from marstrace.viewer.cli.show import ShowCommand, TraceData


@dataclass
class Segment:
    """One interval a warp (or thread) spent in a region of the trace.

    Args:
        label: the region's name, as the trace names it
        role: the warp role the region belongs to
        kind: ``work``, ``wait`` or ``mixed``
        start: when it began, in the run's clock units
        end: when it ended, in the run's clock units
        iteration: how many earlier intervals of the same region its row holds
    """

    label: str
    role: str
    kind: str
    start: int
    end: int
    iteration: int

    @property
    def duration(self) -> int:
        """The interval's length, in the run's clock units."""
        return self.end - self.start


@dataclass
class Row:
    """The intervals one row of the trace recorded: a warp, or a thread on a per-thread run.

    Args:
        row_id: the id the records are stored under
        block: the block (CTA) the row belongs to
        warp: the warp index within its block
        role: the role of most of its intervals
        list_segment: its intervals, ordered by start
    """

    row_id: int
    block: int
    warp: int
    role: str
    list_segment: list[Segment] = field(default_factory=list)

    @property
    def start(self) -> int:
        """When the row's first interval began."""
        return self.list_segment[0].start

    @property
    def end(self) -> int:
        """When the row's last interval ended."""
        return max(segment.end for segment in self.list_segment)

    def locator(self) -> str:
        """The row as ``block <b> warp <w>``."""
        return f"block {self.block} warp {self.warp}"


@dataclass
class TraceRun:
    """One traced kernel run of a MarsTrace result, as rows of region intervals.

    Args:
        path: the file it was read from
        run_index: which run of the file it is
        nb_runs: how many runs the file holds
        kernel: the kernel's name
        grid: the launch grid, or None when the run does not give it
        block_dim: the launch block, or None
        clock_type: ``gpu`` (nanoseconds) or ``sm`` (core cycles)
        nb_records: the records the run holds
        list_row: the rows with at least one interval
        map_region_role: region label to warp role
        map_region_kind: region label to ``work``, ``wait`` or ``mixed``, or ``period`` for a region
            that runs from a site to the same site's next pass: one iteration, whatever it holds
        is_kind_declared: whether the trace declared the kinds, rather than the labels suggesting them
    """

    ROLE_UNKNOWN = "unassigned"
    KIND_WORK = "work"
    KIND_WAIT = "wait"
    KIND_MIXED = "mixed"
    KIND_PERIOD = "period"
    SET_KIND = frozenset({KIND_WORK, KIND_WAIT, KIND_MIXED})
    WAIT_WORDS = ("wait", "stall", "spin", "idle")
    NANOSECONDS_PER_MICROSECOND = 1000.0
    KERNEL_CHARS_MAX = 80
    CUTE_DSL_PREFIX = "kernel_cutlass_kernel_"
    ITANIUM_NESTED_PREFIX = "_ZN"
    CUTE_DSL_ARGUMENTS = re.compile(r"_object_at_.*$|_tensor\d{4}.*$")
    LOWER_TO_UPPER = re.compile(r"(?<=[a-z0-9])(?=[A-Z][a-z])")

    path: str
    run_index: int
    nb_runs: int
    kernel: str
    grid: list[int] | None
    block_dim: list[int] | None
    clock_type: str
    nb_records: int
    list_row: list[Row]
    map_region_role: dict[str, str]
    map_region_kind: dict[str, str]
    is_kind_declared: bool

    @staticmethod
    def load(
        path: str,
        run_index: int = 0,
    ) -> "TraceRun":
        """Read one run of a MarsTrace result: ``marstrace.json`` of a fetched job, or a trace report.

        Args:
            path: the file
            run_index: which run, from 0

        Returns:
            the run

        Raises:
            TraceFileError: the file is missing, holds no trace, or has no such run
        """
        if not Path(path).is_file():
            raise TraceFileError(f"{path}: no such file")
        try:
            document = json.loads(Path(path).read_text())
        except (OSError, ValueError) as err:
            raise TraceFileError(f"{path}: not a JSON trace result ({err})") from err
        section = ShowCommand._find_intra_kernel_section(document)
        list_run = (section or {}).get("runs") or []
        if not list_run:
            raise TraceFileError(f"{path}: holds no kernel trace")
        if not 0 <= run_index < len(list_run):
            raise TraceFileError(f"{path}: --run {run_index} is out of range; it holds {len(list_run)} run(s)")
        map_run = list_run[run_index]
        map_analysis = map_run.get("analysis") if isinstance(map_run.get("analysis"), dict) else {}
        data = TraceData.from_run(map_run)
        map_region_role = {
            str(label): str(role) for label, role in (map_analysis.get("scope_roles") or {}).items()
        }
        map_declared = map_analysis.get("region_kinds")
        is_kind_declared = isinstance(map_declared, dict) and bool(map_declared)
        set_period = {
            str(region[2])
            for region in map_analysis.get("site_regions") or []
            if isinstance(region, list) and len(region) >= 3 and region[0] == region[1]
        }
        map_region_kind = {
            label: (
                TraceRun.KIND_PERIOD
                if label in set_period
                else str(map_declared[label])
                if is_kind_declared and map_declared.get(label) in TraceRun.SET_KIND
                else TraceRun.kind_from_label(label)
            )
            for label in data.list_scope_label
        }
        list_row = TraceRun._rows(
            data=data,
            map_region_role=map_region_role,
            map_region_kind=map_region_kind,
        )
        return TraceRun(
            path=path,
            run_index=run_index,
            nb_runs=len(list_run),
            kernel=data.kernel_prototype,
            grid=data.grid_dim,
            block_dim=data.block_dim,
            clock_type=data.clock_type,
            nb_records=data.total_records,
            list_row=list_row,
            map_region_role=map_region_role,
            map_region_kind=map_region_kind,
            is_kind_declared=is_kind_declared,
        )

    @staticmethod
    def kind_from_label(label: str) -> str:
        """The kind a region's name suggests: ``wait`` when the part naming where it starts says it
        waits (``wait for S`` or ``stage wait to TMA issue``, not ``TMA issue to next wait``), else ``work``."""
        lowered = label.lower().split(" to ")[0]
        return TraceRun.KIND_WAIT if any(word in lowered for word in TraceRun.WAIT_WORDS) else TraceRun.KIND_WORK

    @staticmethod
    def _rows(
        data: TraceData,
        map_region_role: dict[str, str],
        map_region_kind: dict[str, str],
    ) -> list[Row]:
        """The rows of a run, each with its intervals in time order and numbered per region."""
        list_row: list[Row] = []
        for row_id in data.list_tid:
            list_interval = sorted(
                data.map_tid_intervals[row_id],
                key=lambda interval: (interval.t_start, interval.t_end),
            )
            if not list_interval:
                continue
            map_count: dict[str, int] = defaultdict(int)
            list_segment: list[Segment] = []
            for interval in list_interval:
                list_segment.append(
                    Segment(
                        label=interval.scope_label,
                        role=map_region_role.get(interval.scope_label, TraceRun.ROLE_UNKNOWN),
                        kind=map_region_kind.get(interval.scope_label, TraceRun.KIND_WORK),
                        start=interval.t_start,
                        end=interval.t_end,
                        iteration=map_count[interval.scope_label],
                    )
                )
                map_count[interval.scope_label] += 1
            list_role = [segment.role for segment in list_segment]
            list_row.append(
                Row(
                    row_id=row_id,
                    block=data.block_of(row_id),
                    warp=data.warp_of(row_id),
                    role=max(set(list_role), key=list_role.count),
                    list_segment=list_segment,
                )
            )
        return list_row

    @property
    def unit(self) -> str:
        """The unit durations are shown in: ``us`` on the GPU clock, ``cycles`` on the SM clock."""
        return "us" if self.clock_type == "gpu" else "cycles"

    def to_unit(self, ticks: float) -> float:
        """A duration in the shown unit, from the run's clock units."""
        if self.clock_type == "gpu":
            return round(ticks / TraceRun.NANOSECONDS_PER_MICROSECOND, 3)
        return round(float(ticks), 1)

    @property
    def start(self) -> int:
        """When the run's first interval began."""
        return min(row.start for row in self.list_row) if self.list_row else 0

    @property
    def end(self) -> int:
        """When the run's last interval ended."""
        return max(row.end for row in self.list_row) if self.list_row else 0

    def list_role(self) -> list[str]:
        """The roles of the run, in the order the trace first names them."""
        list_role: list[str] = []
        for role in [*self.map_region_role.values(), *(row.role for row in self.list_row)]:
            if role not in list_role:
                list_role.append(role)
        return [role for role in list_role if any(row.role == role for row in self.list_row)]

    def list_block(self) -> list[int]:
        """The blocks (CTAs) with at least one recorded row."""
        return sorted({row.block for row in self.list_row})

    def rows_of_block(self, block: int) -> list[Row]:
        """A block's rows, grouped by role in the run's role order, then by warp."""
        list_role = self.list_role()
        return sorted(
            (row for row in self.list_row if row.block == block),
            key=lambda row: (list_role.index(row.role), row.warp),
        )

    def busiest_block(self) -> int:
        """The block that recorded the most intervals: the default one to draw."""
        map_count: dict[int, int] = defaultdict(int)
        for row in self.list_row:
            map_count[row.block] += len(row.list_segment)
        return max(sorted(map_count), key=lambda block: map_count[block])

    @staticmethod
    def short_kernel(name: str) -> str:
        """A kernel name for a heading: a CuTeDSL name without its prefix and argument mangling
        (``flash_attncuteflash_fwd_sm100 FlashAttentionForwardSm100``), a C++ symbol as its scope
        and name (``deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<…>``), others cut to fit."""
        if name.startswith(TraceRun.ITANIUM_NESTED_PREFIX):
            name = TraceRun._itanium_scope(name)
        elif name.startswith(TraceRun.CUTE_DSL_PREFIX):
            stem = TraceRun.CUTE_DSL_ARGUMENTS.sub("", name[len(TraceRun.CUTE_DSL_PREFIX):])
            match = TraceRun.LOWER_TO_UPPER.search(stem)
            name = f"{stem[:match.start()]} {stem[match.start():]}" if match else stem
        return name if len(name) <= TraceRun.KERNEL_CHARS_MAX else name[: TraceRun.KERNEL_CHARS_MAX - 1] + "…"

    @staticmethod
    def _itanium_scope(symbol: str) -> str:
        """The scope and name of a nested C++ symbol (``_ZN9deep_gemm4implI...``), without its
        template arguments; the symbol itself when it does not read as one."""
        list_part: list[str] = []
        position = len(TraceRun.ITANIUM_NESTED_PREFIX)
        while position < len(symbol) and symbol[position].isdigit():
            digits = re.match(r"\d+", symbol[position:])
            length = int(digits.group(0))
            position += len(digits.group(0))
            list_part.append(symbol[position:position + length])
            position += length
        if not list_part:
            return symbol
        is_template = position < len(symbol) and symbol[position] == "I"
        return "::".join(list_part) + ("<…>" if is_template else "")

    def header(self) -> dict[str, Any]:
        """What the run is: kernel, launch, clock and size, for every command's output."""
        return {
            "file": self.path,
            "run": self.run_index,
            "runs": self.nb_runs,
            "kernel": self.kernel,
            "kernel_short": TraceRun.short_kernel(self.kernel),
            "grid": self.grid,
            "block": self.block_dim,
            "clock": self.clock_type,
            "unit": self.unit,
            "records": self.nb_records,
            "rows": len(self.list_row),
            "blocks": len(self.list_block()),
            "span": self.to_unit(self.end - self.start),
            "kinds": "declared" if self.is_kind_declared else "inferred from region names",
        }


class Distribution:
    """Summary numbers of a list of durations, in the run's shown unit."""

    PERCENT_95 = 0.95

    @staticmethod
    def of(
        run: TraceRun,
        list_duration: list[int],
    ) -> dict[str, float | int]:
        """Count, min, median, 95th percentile, max, mean and total of the durations.

        Args:
            run: the run whose unit to use
            list_duration: the durations, in the run's clock units

        Returns:
            the summary; zeros when there are none
        """
        if not list_duration:
            return {"count": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0, "total": 0.0}
        list_sorted = sorted(list_duration)
        index_95 = min(len(list_sorted) - 1, int(Distribution.PERCENT_95 * len(list_sorted)))
        return {
            "count": len(list_sorted),
            "min": run.to_unit(list_sorted[0]),
            "p50": run.to_unit(statistics.median(list_sorted)),
            "p95": run.to_unit(list_sorted[index_95]),
            "max": run.to_unit(list_sorted[-1]),
            "mean": run.to_unit(statistics.fmean(list_sorted)),
            "total": run.to_unit(sum(list_sorted)),
        }
