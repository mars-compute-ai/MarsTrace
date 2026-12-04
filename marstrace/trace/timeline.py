import math
from dataclasses import dataclass, field
from html import escape
from typing import Any
from marstrace.error import TraceFileError
from marstrace.trace.model import Row, Segment, TraceRun


@dataclass
class Lane:
    """One line of a timeline: a warp, or every warp of a role merged.

    Args:
        role: the role it shows
        name: its label, such as ``w12`` or the role
        list_segment: its intervals inside the window
    """

    role: str
    name: str
    list_segment: list[Segment] = field(default_factory=list)


@dataclass
class TimelineView:
    """A window of one block of a run, laid out as lanes, to print in a terminal or draw as SVG.

    Args:
        run: the run
        block: the block shown
        start: the window's start, in the run's clock units
        end: the window's end
        list_lane: the lanes, grouped by role
        list_region: the regions shown, in legend order
        by: ``warp`` or ``role``, how the lanes were laid out
    """

    BY_WARP = "warp"
    BY_ROLE = "role"
    WIDTH_DEFAULT = 100
    GLYPH_WAIT = "░"
    GLYPH_IDLE = " "
    GLYPH_PERIOD = "¦"
    LIST_GLYPH_WORK = (("█", "▒"), ("■", "□"), ("▆", "▃"), ("▚", "▞"))
    LIST_ANSI = ("34", "33", "32", "35", "31", "36", "90")
    LIST_COLOR = ("#3B6EA8", "#E07B26", "#3E9651", "#8C5BA8", "#C94A4A", "#2C9C9C", "#8A6D4E")
    LIST_SHADE = (1.0, 0.62, 0.38, 0.8, 0.5)
    TICKS = 8
    SVG_WIDTH = 1200
    SVG_LABEL_WIDTH = 190
    SVG_RIGHT = 28
    SVG_TOP = 86
    SVG_LANE = 17
    SVG_LANE_GAP = 4
    SVG_GROUP_GAP = 12
    SVG_AXIS = 44
    SVG_LEGEND_ROW = 22
    SVG_MIN_BAR = 0.8
    SVG_LABEL_MIN_BAR = 34
    ODD_ITERATION_SHADE = 0.55
    SVG_FONT = "Inter, Segoe UI, Helvetica Neue, Arial, sans-serif"

    run: TraceRun
    block: int
    start: int
    end: int
    list_lane: list[Lane]
    list_region: list[str]
    by: str = BY_WARP

    @staticmethod
    def build(
        run: TraceRun,
        block: int | None = None,
        by: str = BY_WARP,
        window_from: float | None = None,
        window_to: float | None = None,
    ) -> "TimelineView":
        """Lay out a block of a run.

        Args:
            run: the run
            block: the block to show, or None for the one with the most intervals
            by: ``warp`` for a lane per warp, ``role`` for a lane per role
            window_from: the window's start in the shown unit, from the run's start; None for the block's start
            window_to: the window's end in the shown unit, from the run's start; None for the block's end

        Returns:
            the view

        Raises:
            TraceFileError: the block recorded nothing
        """
        if not run.list_row:
            raise TraceFileError(f"{run.path}: run {run.run_index} has no intervals to draw")
        chosen = run.busiest_block() if block is None else block
        list_row = run.rows_of_block(chosen)
        if not list_row:
            raise TraceFileError(f"block {chosen} recorded nothing; blocks with records: {TimelineView._few(run.list_block())}")
        ticks_per_unit = TraceRun.NANOSECONDS_PER_MICROSECOND if run.clock_type == "gpu" else 1.0
        start = min(row.start for row in list_row)
        end = max(row.end for row in list_row)
        if window_from is not None:
            start = run.start + int(window_from * ticks_per_unit)
        if window_to is not None:
            end = run.start + int(window_to * ticks_per_unit)
        if end <= start:
            raise TraceFileError("the window is empty: --to must be after --from")
        list_lane = (
            TimelineView._lanes_by_role(run, list_row, start, end)
            if by == TimelineView.BY_ROLE
            else TimelineView._lanes_by_warp(list_row, start, end)
        )
        list_region: list[str] = []
        for role in run.list_role():
            for label, region_role in run.map_region_role.items():
                if region_role == role and label not in list_region:
                    list_region.append(label)
        for lane in list_lane:
            for segment in lane.list_segment:
                if segment.label not in list_region:
                    list_region.append(segment.label)
        list_region = [label for label in list_region if any(segment.label == label for lane in list_lane for segment in lane.list_segment)]
        return TimelineView(
            run=run,
            block=chosen,
            start=start,
            end=end,
            list_lane=list_lane,
            list_region=list_region,
            by=by,
        )

    @staticmethod
    def _few(list_value: list[int]) -> str:
        """A short listing of ids."""
        return ", ".join(str(value) for value in list_value[:8]) + (" ..." if len(list_value) > 8 else "")

    @staticmethod
    def _clip(
        list_segment: list[Segment],
        start: int,
        end: int,
    ) -> list[Segment]:
        """The intervals that overlap the window."""
        return [segment for segment in list_segment if segment.end > start and segment.start < end]

    @staticmethod
    def _lanes_by_warp(
        list_row: list[Row],
        start: int,
        end: int,
    ) -> list[Lane]:
        """A lane per warp."""
        return [
            Lane(
                role=row.role,
                name=f"w{row.warp}",
                list_segment=TimelineView._clip(row.list_segment, start, end),
            )
            for row in list_row
        ]

    @staticmethod
    def _lanes_by_role(
        run: TraceRun,
        list_row: list[Row],
        start: int,
        end: int,
    ) -> list[Lane]:
        """A lane per role, holding the intervals of its first warp: the warps of a role run in step."""
        list_lane = []
        for role in run.list_role():
            list_role_row = [row for row in list_row if row.role == role]
            if list_role_row:
                list_lane.append(
                    Lane(
                        role=role,
                        name=f"{len(list_role_row)} warp{'s' if len(list_role_row) > 1 else ''}",
                        list_segment=TimelineView._clip(list_role_row[0].list_segment, start, end),
                    )
                )
        return list_lane

    @staticmethod
    def _innermost_cover(
        list_segment: list[Segment],
        bin_start: float,
        bin_end: float,
    ) -> dict[tuple[str, int], float]:
        """The time of a bin each region holds, less the time of the regions nested inside it,
        so an inner region shows through the outer one around it."""
        list_overlap = [
            (segment, min(segment.end, bin_end) - max(segment.start, bin_start))
            for segment in list_segment
            if segment.kind != TraceRun.KIND_PERIOD
        ]
        list_overlap = [(segment, overlap) for segment, overlap in list_overlap if overlap > 0]
        map_cover: dict[tuple[str, int], float] = {}
        for outer, overlap in list_overlap:
            nested = sum(
                inner_overlap
                for inner, inner_overlap in list_overlap
                if inner is not outer
                and inner.start >= outer.start
                and inner.end <= outer.end
                and inner.end - inner.start < outer.end - outer.start
            )
            exclusive = max(overlap - nested, 0.0)
            if exclusive > 0:
                key = (outer.label, outer.iteration % 2)
                map_cover[key] = map_cover.get(key, 0.0) + exclusive
        return map_cover

    def _glyph_map(self) -> dict[str, tuple[str, str]]:
        """Glyphs per region, for even and odd iterations: block shapes for work, a light shade for waits."""
        map_glyph: dict[str, tuple[str, str]] = {}
        map_role_count: dict[str, int] = {}
        for label in self.list_region:
            if self.run.map_region_kind.get(label) == TraceRun.KIND_WAIT:
                map_glyph[label] = (TimelineView.GLYPH_WAIT, TimelineView.GLYPH_WAIT)
                continue
            if self.run.map_region_kind.get(label) == TraceRun.KIND_PERIOD:
                map_glyph[label] = (TimelineView.GLYPH_PERIOD, TimelineView.GLYPH_PERIOD)
                continue
            role = self.run.map_region_role.get(label, TraceRun.ROLE_UNKNOWN)
            index = map_role_count.get(role, 0)
            map_role_count[role] = index + 1
            map_glyph[label] = TimelineView.LIST_GLYPH_WORK[index % len(TimelineView.LIST_GLYPH_WORK)]
        return map_glyph

    def role_index(self, role: str) -> int:
        """The role's position in the run's role order, for its colour."""
        list_role = self.run.list_role()
        return list_role.index(role) if role in list_role else len(list_role)

    def render_text(
        self,
        width: int = WIDTH_DEFAULT,
        is_color: bool = False,
    ) -> str:
        """The view as Unicode lines, a column per time bin.

        Args:
            width: how many time columns
            is_color: colour each role with ANSI codes

        Returns:
            the lines, with a header, the lanes, a time axis and a legend
        """
        map_glyph = self._glyph_map()
        bin_ticks = (self.end - self.start) / width
        name_width = max(len(f"{lane.role} {lane.name}") for lane in self.list_lane) + 1
        list_line = [
            TraceRun.short_kernel(self.run.kernel),
            f"block {self.block}, {len(self.list_lane)} lanes, window {self.run.to_unit(self.start - self.run.start)}"
            f"-{self.run.to_unit(self.end - self.run.start)} {self.run.unit} from the kernel start",
            "",
        ]
        previous_role: str | None = None
        for lane in self.list_lane:
            if previous_role is not None and lane.role != previous_role:
                list_line.append("")
            previous_role = lane.role
            list_cell = []
            for column in range(width):
                bin_start = self.start + column * bin_ticks
                bin_end = bin_start + bin_ticks
                is_period_start = any(
                    segment.kind == TraceRun.KIND_PERIOD and bin_start <= segment.start < bin_end
                    for segment in lane.list_segment
                )
                map_cover = TimelineView._innermost_cover(
                    list_segment=lane.list_segment,
                    bin_start=bin_start,
                    bin_end=bin_end,
                )
                if not map_cover:
                    list_cell.append(TimelineView.GLYPH_PERIOD if is_period_start else TimelineView.GLYPH_IDLE)
                    continue
                label, parity = max(map_cover, key=lambda key: map_cover[key])
                list_cell.append(map_glyph.get(label, TimelineView.LIST_GLYPH_WORK[0])[parity])
            cells = "".join(list_cell)
            if is_color:
                cells = f"\x1b[{TimelineView.LIST_ANSI[self.role_index(lane.role) % len(TimelineView.LIST_ANSI)]}m{cells}\x1b[0m"
            list_line.append(f"{(lane.role + ' ' + lane.name).ljust(name_width)}|{cells}|")
        list_tick = self._ticks()
        axis = [" "] * (width + 1)
        labels = [" "] * (width + 12)
        for tick in list_tick:
            column = int((tick - (self.start - self.run.start) / self._ticks_per_unit()) / ((self.end - self.start) / self._ticks_per_unit()) * width)
            if 0 <= column <= width:
                axis[column] = "+"
                text = f"{tick:g}"
                for offset, character in enumerate(text):
                    if column + offset < len(labels):
                        labels[column + offset] = character
        list_line.append(" " * name_width + "".join(axis))
        list_line.append(" " * name_width + "".join(labels).rstrip() + f"  {self.run.unit}")
        list_line.append("")
        for label in self.list_region:
            role = self.run.map_region_role.get(label, TraceRun.ROLE_UNKNOWN)
            kind = self.run.map_region_kind.get(label, TraceRun.KIND_WORK)
            list_line.append(f"  {''.join(sorted(set(map_glyph[label]), key=map_glyph[label].index))}  {label} ({role}, {kind})")
        list_line.append(f"  {TimelineView.GLYPH_IDLE!r}  no work or wait region open (a gap); work alternates glyphs per iteration")
        return "\n".join(list_line)

    def _ticks_per_unit(self) -> float:
        """Clock units per shown unit."""
        return TraceRun.NANOSECONDS_PER_MICROSECOND if self.run.clock_type == "gpu" else 1.0

    def _ticks(self) -> list[float]:
        """Round tick values across the window, in the shown unit from the kernel start."""
        low = (self.start - self.run.start) / self._ticks_per_unit()
        high = (self.end - self.run.start) / self._ticks_per_unit()
        raw_step = (high - low) / TimelineView.TICKS
        magnitude = 10 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 1
        step = next(
            (multiple * magnitude for multiple in (1, 2, 2.5, 5, 10) if multiple * magnitude >= raw_step),
            10 * magnitude,
        )
        first = math.ceil(low / step) * step
        return [round(first + index * step, 6) for index in range(int((high - first) / step) + 1)]

    def to_json(self) -> dict[str, Any]:
        """The view's lanes and intervals, in the shown unit from the kernel start."""
        return {
            **self.run.header(),
            "shown_block": self.block,
            "window": [self.run.to_unit(self.start - self.run.start), self.run.to_unit(self.end - self.run.start)],
            "lanes": [
                {
                    "role": lane.role,
                    "lane": lane.name,
                    "intervals": [
                        {
                            "region": segment.label,
                            "kind": segment.kind,
                            "iteration": segment.iteration,
                            "start": self.run.to_unit(segment.start - self.run.start),
                            "duration": self.run.to_unit(segment.duration),
                        }
                        for segment in lane.list_segment
                    ],
                }
                for lane in self.list_lane
            ],
        }

    def render_svg(
        self,
        title: str | None = None,
        zoom: tuple[float, float] | None = None,
    ) -> str:
        """The view drawn as a standalone SVG image, optionally with a zoomed window below it.

        Args:
            title: the image's title, or None for the kernel's name
            zoom: a window to draw again below, enlarged, in the shown unit from the kernel start

        Returns:
            the SVG document
        """
        zoom_view = (
            TimelineView.build(
                run=self.run,
                block=self.block,
                by=self.by,
                window_from=zoom[0],
                window_to=zoom[1],
            )
            if zoom is not None
            else None
        )
        map_fill = self._fill_map()
        list_body: list[str] = []
        heading = escape(title or TraceRun.short_kernel(self.run.kernel))
        grid = "x".join(str(value) for value in self.run.grid) if self.run.grid else "?"
        block_dim = "x".join(str(value) for value in self.run.block_dim) if self.run.block_dim else "?"
        subtitle = (
            f"block {self.block} of grid {grid}, {block_dim} threads, {len(self.list_lane)} lanes;"
            f" {self.run.to_unit(self.end - self.start):.1f} {self._unit_text()} shown"
        )
        list_body.append(f'<text x="24" y="36" font-size="19" font-weight="600" fill="#111827">{heading}</text>')
        list_body.append(f'<text x="24" y="60" font-size="13" fill="#4B5563">{escape(subtitle)}</text>')
        bottom = self._panel(
            list_part=list_body,
            top=float(TimelineView.SVG_TOP),
            map_fill=map_fill,
            highlight=zoom_view,
        )
        if zoom_view is not None:
            caption = (
                f"zoom: {zoom_view.run.to_unit(zoom_view.start - self.run.start)}"
                f" to {zoom_view.run.to_unit(zoom_view.end - self.run.start)} {self._unit_text()}"
            )
            list_body.append(f'<text x="24" y="{bottom + 30:.1f}" font-size="13" font-weight="600" fill="#4B5563">{escape(caption)}</text>')
            bottom = zoom_view._panel(
                list_part=list_body,
                top=bottom + 48,
                map_fill=map_fill,
                highlight=None,
            )
        legend_top = bottom + 18
        legend_columns = 2
        column_width = (TimelineView.SVG_WIDTH - 48) / legend_columns
        list_entry = [
            (label, map_fill[label]) for label in self.list_region if self.run.map_region_kind.get(label) != TraceRun.KIND_PERIOD
        ] + [("no work or wait region open", ("#F3F4F6", 1.0))]
        if any(self.run.map_region_kind.get(label) == TraceRun.KIND_PERIOD for label in self.list_region):
            list_entry.append(("start of an iteration (period region)", ("#111827", 1.0)))
        for index, (label, (color, opacity)) in enumerate(list_entry):
            x = 24 + (index % legend_columns) * column_width
            y_entry = legend_top + (index // legend_columns) * TimelineView.SVG_LEGEND_ROW
            is_wait = self.run.map_region_kind.get(label) == TraceRun.KIND_WAIT
            fill = f'url(#{self._pattern_id(label)})' if is_wait else color
            stroke = ' stroke="#D1D5DB"' if label.startswith("no work") else ""
            if label.startswith("start of an iteration"):
                list_body.append(f'<line x1="{x + 11:.1f}" y1="{y_entry - 2:.1f}" x2="{x + 11:.1f}" y2="{y_entry + 14:.1f}" stroke="#111827" stroke-width="1.2" stroke-opacity="0.55"/>')
            else:
                list_body.append(f'<rect x="{x:.1f}" y="{y_entry:.1f}" width="22" height="12" rx="2" fill="{fill}" fill-opacity="{1.0 if is_wait else opacity}"{stroke}/>')
            role = self.run.map_region_role.get(label)
            suffix = f"  ({self._role_name(role)}{', wait' if is_wait else ''})" if role else ""
            list_body.append(f'<text x="{x + 30:.1f}" y="{y_entry + 10.5:.1f}" font-size="12" fill="#374151">{escape(label)}{escape(suffix)}</text>')
        if self.list_region:
            list_body.append(
                f'<text x="24" y="{legend_top + math.ceil(len(list_entry) / legend_columns) * TimelineView.SVG_LEGEND_ROW + 6:.1f}" '
                f'font-size="11" fill="#6B7280">#N: the iteration of the region on its warp; alternate iterations are shaded lighter'
                f'{"; a lane per role shows its first warp" if self.by == TimelineView.BY_ROLE else ""}</text>'
            )
        height = int(legend_top + math.ceil(len(list_entry) / legend_columns) * TimelineView.SVG_LEGEND_ROW + 24)
        list_part = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{TimelineView.SVG_WIDTH}" height="{height}" '
            f'viewBox="0 0 {TimelineView.SVG_WIDTH} {height}" font-family="{TimelineView.SVG_FONT}">',
            "<defs>",
        ]
        for label in self.list_region:
            if self.run.map_region_kind.get(label) == TraceRun.KIND_WAIT:
                color = map_fill[label][0]
                list_part.append(
                    f'<pattern id="{self._pattern_id(label)}" width="6" height="6" patternUnits="userSpaceOnUse" '
                    f'patternTransform="rotate(45)"><rect width="6" height="6" fill="{color}" fill-opacity="0.16"/>'
                    f'<line x1="0" y1="0" x2="0" y2="6" stroke="{color}" stroke-width="2.4" stroke-opacity="0.75"/></pattern>'
                )
        list_part.append("</defs>")
        list_part.append(f'<rect width="{TimelineView.SVG_WIDTH}" height="{height}" rx="10" fill="#ffffff"/>')
        return "\n".join([*list_part, *list_body, "</svg>"]) + "\n"

    def _panel(
        self,
        list_part: list[str],
        top: float,
        map_fill: dict[str, tuple[str, float]],
        highlight: "TimelineView | None",
    ) -> float:
        """Draw the view's lanes and time axis from ``top``; returns where the axis ends."""
        plot_left = TimelineView.SVG_LABEL_WIDTH
        plot_width = TimelineView.SVG_WIDTH - plot_left - TimelineView.SVG_RIGHT
        span = self.end - self.start
        list_y: list[float] = []
        y = top
        previous_role: str | None = None
        for lane in self.list_lane:
            if previous_role is not None and lane.role != previous_role:
                y += TimelineView.SVG_GROUP_GAP
            list_y.append(y)
            y += TimelineView.SVG_LANE + TimelineView.SVG_LANE_GAP
            previous_role = lane.role
        plot_bottom = y - TimelineView.SVG_LANE_GAP

        def x_of(tick: int) -> float:
            return plot_left + (tick - self.start) / span * plot_width

        for tick in self._ticks():
            x = plot_left + (tick * self._ticks_per_unit() + self.run.start - self.start) / span * plot_width
            list_part.append(f'<line x1="{x:.1f}" y1="{top - 6:.1f}" x2="{x:.1f}" y2="{plot_bottom + 4:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
            list_part.append(f'<text x="{x:.1f}" y="{plot_bottom + 22:.1f}" font-size="11" fill="#6B7280" text-anchor="middle">{tick:g}</text>')
        list_part.append(
            f'<text x="{plot_left + plot_width:.1f}" y="{plot_bottom + 38:.1f}" font-size="11" fill="#6B7280" text-anchor="end">'
            f'time from kernel start ({self._unit_text()})</text>'
        )
        previous_role = None
        for lane, lane_y in zip(self.list_lane, list_y):
            if lane.role != previous_role:
                color = TimelineView.LIST_COLOR[self.role_index(lane.role) % len(TimelineView.LIST_COLOR)]
                list_part.append(
                    f'<text x="24" y="{lane_y + 12.5:.1f}" font-size="12.5" font-weight="600" fill="{color}">{escape(self._role_name(lane.role))}</text>'
                )
                previous_role = lane.role
            list_part.append(f'<text x="{plot_left - 10}" y="{lane_y + 12.5:.1f}" font-size="11" fill="#6B7280" text-anchor="end">{escape(lane.name)}</text>')
            list_part.append(f'<rect x="{plot_left}" y="{lane_y:.1f}" width="{plot_width}" height="{TimelineView.SVG_LANE}" rx="2" fill="#F3F4F6"/>')
            for segment in sorted(lane.list_segment, key=lambda segment: segment.start - segment.end):
                if segment.kind == TraceRun.KIND_PERIOD:
                    if self.start <= segment.start <= self.end:
                        list_part.append(
                            f'<line x1="{x_of(segment.start):.2f}" y1="{lane_y - 2:.1f}" x2="{x_of(segment.start):.2f}" '
                            f'y2="{lane_y + TimelineView.SVG_LANE + 2:.1f}" stroke="#111827" stroke-width="1.2" stroke-opacity="0.55"/>'
                        )
                    continue
                left = max(x_of(segment.start), plot_left)
                right = min(x_of(segment.end), plot_left + plot_width)
                bar = max(right - left, TimelineView.SVG_MIN_BAR)
                fill = f'url(#{self._pattern_id(segment.label)})' if segment.kind == TraceRun.KIND_WAIT else map_fill[segment.label][0]
                opacity = 1.0 if segment.kind == TraceRun.KIND_WAIT else map_fill[segment.label][1]
                if segment.kind != TraceRun.KIND_WAIT and segment.iteration % 2 == 1:
                    opacity *= TimelineView.ODD_ITERATION_SHADE
                list_part.append(
                    f'<rect x="{left:.2f}" y="{lane_y + 1:.1f}" width="{bar:.2f}" height="{TimelineView.SVG_LANE - 2}" '
                    f'fill="{fill}" fill-opacity="{opacity:.2f}"><title>{escape(segment.label)} #{segment.iteration}: '
                    f'{self.run.to_unit(segment.duration)} {self.run.unit}</title></rect>'
                )
                if bar >= TimelineView.SVG_LABEL_MIN_BAR and segment.kind != TraceRun.KIND_WAIT:
                    list_part.append(
                        f'<text x="{left + bar / 2:.1f}" y="{lane_y + 12.2:.1f}" font-size="10" fill="#ffffff" '
                        f'text-anchor="middle">#{segment.iteration}</text>'
                    )
        if highlight is not None:
            left = x_of(highlight.start)
            right = x_of(highlight.end)
            list_part.append(
                f'<rect x="{left:.2f}" y="{top - 6:.1f}" width="{max(right - left, 2.0):.2f}" height="{plot_bottom - top + 10:.1f}" '
                f'fill="#111827" fill-opacity="0.06" stroke="#111827" stroke-width="1.2" stroke-dasharray="4 3"/>'
            )
        return plot_bottom + TimelineView.SVG_AXIS

    def _fill_map(self) -> dict[str, tuple[str, float]]:
        """A colour and opacity per region: the role's colour, shaded per region of the role."""
        map_fill: dict[str, tuple[str, float]] = {}
        map_role_count: dict[str, int] = {}
        for label in self.list_region:
            role = self.run.map_region_role.get(label, TraceRun.ROLE_UNKNOWN)
            color = TimelineView.LIST_COLOR[self.role_index(role) % len(TimelineView.LIST_COLOR)]
            if self.run.map_region_kind.get(label) == TraceRun.KIND_WAIT:
                map_fill[label] = (color, 1.0)
                continue
            index = map_role_count.get(role, 0)
            map_role_count[role] = index + 1
            map_fill[label] = (color, TimelineView.LIST_SHADE[index % len(TimelineView.LIST_SHADE)])
        return map_fill

    def _pattern_id(self, label: str) -> str:
        """The id of a wait region's hatch pattern."""
        return f"wait{self.list_region.index(label)}"

    def _unit_text(self) -> str:
        """The shown unit as an image prints it."""
        return "µs" if self.run.unit == "us" else self.run.unit

    @staticmethod
    def _role_name(role: str) -> str:
        """A role as the image names it: ``MMA Warp`` becomes ``MMA``."""
        for suffix in (" warps", " warp", " Warps", " Warp"):
            if role.endswith(suffix):
                return role[: -len(suffix)]
        return role
