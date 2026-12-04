import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from marstrace.trace.model import Distribution, Row, Segment, TraceRun


@dataclass
class Bubble:
    """Time a row spent not working: a gap between its intervals, or an interval of a wait region.

    A gap is time with no work or wait region open: idle, or work the trace has no region for.
    Period regions (a site to its own next pass) are iterations, not work, and leave gaps open.

    Args:
        row: the row it sits on
        kind: ``gap`` (no work or wait region open) or ``wait`` (inside a wait region)
        start: when it began, in the run's clock units
        end: when it ended
        before: the region the row was in just before, or None at the row's start
        after: the region that follows, or the wait region itself
        iteration: the iteration of ``after`` it delays
    """

    KIND_GAP = "gap"
    KIND_WAIT = "wait"

    row: Row
    kind: str
    start: int
    end: int
    before: str | None
    after: str
    iteration: int

    @property
    def duration(self) -> int:
        """The bubble's length, in the run's clock units."""
        return self.end - self.start


class BubbleFinder:
    """Find the bubbles of a run and sum them by role, by iteration and by location."""

    TOP_DEFAULT = 10
    PERCENT = 100.0

    @staticmethod
    def innermost_pieces(list_segment: list[Segment]) -> list[tuple[int, int, Segment | None]]:
        """A row's time cut where any interval starts or ends, each piece held by the shortest interval
        open over it (None where none is open), so nested and overlapping intervals count once.

        Args:
            list_segment: the row's work, wait and mixed intervals, in start order

        Returns:
            ``(start, end, segment)`` pieces from the first start to the last end, neighbours of the
            same holder merged
        """
        list_point = sorted({point for segment in list_segment for point in (segment.start, segment.end)})
        list_open: list[tuple[int, int, int]] = []
        list_piece: list[tuple[int, int, Segment | None]] = []
        next_index = 0
        for piece_start, piece_end in zip(list_point, list_point[1:]):
            while next_index < len(list_segment) and list_segment[next_index].start <= piece_start:
                segment = list_segment[next_index]
                heapq.heappush(list_open, (segment.end - segment.start, -segment.start, next_index))
                next_index += 1
            while list_open and list_segment[list_open[0][2]].end <= piece_start:
                heapq.heappop(list_open)
            holder = list_segment[list_open[0][2]] if list_open else None
            if list_piece and list_piece[-1][2] is holder and list_piece[-1][1] == piece_start:
                list_piece[-1] = (list_piece[-1][0], piece_end, holder)
            else:
                list_piece.append((piece_start, piece_end, holder))
        return list_piece

    @staticmethod
    def find(run: TraceRun) -> list[Bubble]:
        """Every bubble of every row: the gaps between a row's intervals and its time in wait intervals.

        Where intervals nest or overlap, the time belongs to the innermost one, so a wait inside
        another wait, or work inside a wait, is not counted twice.

        Args:
            run: the run

        Returns:
            the bubbles, in row and time order
        """
        list_bubble: list[Bubble] = []
        for row in run.list_row:
            list_segment = sorted(
                (segment for segment in row.list_segment if segment.kind != TraceRun.KIND_PERIOD),
                key=lambda segment: segment.start,
            )
            if not list_segment:
                continue
            list_piece = BubbleFinder.innermost_pieces(list_segment)
            previous: str | None = None
            for index, (start, end, holder) in enumerate(list_piece):
                if holder is None:
                    following = next((piece[2] for piece in list_piece[index + 1 :] if piece[2] is not None), None)
                    list_bubble.append(
                        Bubble(
                            row=row,
                            kind=Bubble.KIND_GAP,
                            start=start,
                            end=end,
                            before=previous,
                            after=following.label if following is not None else "",
                            iteration=following.iteration if following is not None else 0,
                        )
                    )
                    continue
                if holder.kind == TraceRun.KIND_WAIT:
                    list_bubble.append(
                        Bubble(
                            row=row,
                            kind=Bubble.KIND_WAIT,
                            start=start,
                            end=end,
                            before=previous,
                            after=holder.label,
                            iteration=holder.iteration,
                        )
                    )
                previous = holder.label
        return list_bubble

    @staticmethod
    def report(
        run: TraceRun,
        top: int = TOP_DEFAULT,
        min_duration: float = 0.0,
    ) -> dict[str, Any]:
        """The bubbles summed per role, per iteration and per location, with the longest ones.

        Args:
            run: the run
            top: how many of the longest bubbles to list
            min_duration: ignore bubbles shorter than this, in the run's shown unit

        Returns:
            the summary, in the run's shown unit
        """
        list_bubble = [
            bubble for bubble in BubbleFinder.find(run) if run.to_unit(bubble.duration) >= min_duration
        ]
        map_role_span: dict[str, int] = defaultdict(int)
        map_role_rows: dict[str, int] = defaultdict(int)
        for row in run.list_row:
            list_measured = [segment for segment in row.list_segment if segment.kind != TraceRun.KIND_PERIOD]
            if list_measured:
                map_role_span[row.role] += max(segment.end for segment in list_measured) - list_measured[0].start
                map_role_rows[row.role] += 1
        list_role_summary = []
        for role in run.list_role():
            if not map_role_rows[role]:
                continue
            list_gap = [bubble.duration for bubble in list_bubble if bubble.row.role == role and bubble.kind == Bubble.KIND_GAP]
            list_wait = [bubble.duration for bubble in list_bubble if bubble.row.role == role and bubble.kind == Bubble.KIND_WAIT]
            span = map_role_span[role]
            list_role_summary.append(
                {
                    "role": role,
                    "rows": map_role_rows[role],
                    "row_time": run.to_unit(span),
                    "gap": run.to_unit(sum(list_gap)),
                    "wait": run.to_unit(sum(list_wait)),
                    "bubble_pct": round(BubbleFinder.PERCENT * (sum(list_gap) + sum(list_wait)) / span, 1) if span else 0.0,
                    "per_row": run.to_unit((sum(list_gap) + sum(list_wait)) / max(1, map_role_rows[role])),
                }
            )
        map_location: dict[tuple[str, str, str | None, str], list[int]] = defaultdict(list)
        map_iteration: dict[tuple[str, int], list[int]] = defaultdict(list)
        for bubble in list_bubble:
            map_location[(bubble.row.role, bubble.kind, bubble.before, bubble.after)].append(bubble.duration)
            map_iteration[(bubble.row.role, bubble.iteration)].append(bubble.duration)
        total_bubble = sum(bubble.duration for bubble in list_bubble) or 1
        list_location = sorted(
            (
                {
                    "role": role,
                    "kind": kind,
                    "after": before,
                    "before": after,
                    "share_pct": round(BubbleFinder.PERCENT * sum(list_duration) / total_bubble, 1),
                    **Distribution.of(run, list_duration),
                }
                for (role, kind, before, after), list_duration in map_location.items()
            ),
            key=lambda location: -location["total"],
        )
        list_by_iteration = [
            {
                "role": role,
                "iteration": iteration,
                **Distribution.of(run, list_duration),
            }
            for (role, iteration), list_duration in sorted(map_iteration.items(), key=lambda item: (run.list_role().index(item[0][0]) if item[0][0] in run.list_role() else 0, item[0][1]))
        ]
        list_longest = [
            {
                "where": bubble.row.locator(),
                "role": bubble.row.role,
                "kind": bubble.kind,
                "at": run.to_unit(bubble.start - run.start),
                "duration": run.to_unit(bubble.duration),
                "after": bubble.before,
                "before": bubble.after,
                "iteration": bubble.iteration,
            }
            for bubble in sorted(list_bubble, key=lambda bubble: -bubble.duration)[:top]
        ]
        return {
            **run.header(),
            "by_role": list_role_summary,
            "by_location": list_location,
            "by_iteration": list_by_iteration,
            "longest": list_longest,
        }
