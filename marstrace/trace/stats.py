from collections import defaultdict
from typing import Any
from marstrace.trace.bubbles import Bubble, BubbleFinder
from marstrace.trace.model import Distribution, TraceRun


class TraceStats:
    """Numbers of a run: each region's durations, each role's iteration time and busy share,
    how much the roles of a block overlap, and the slowest intervals."""

    TOP_DEFAULT = 10
    PERCENT = 100.0

    @staticmethod
    def report(
        run: TraceRun,
        top: int = TOP_DEFAULT,
    ) -> dict[str, Any]:
        """The run's statistics.

        Args:
            run: the run
            top: how many of the slowest intervals to list

        Returns:
            the statistics, in the run's shown unit
        """
        map_region_duration: dict[str, list[int]] = defaultdict(list)
        for row in run.list_row:
            for segment in row.list_segment:
                map_region_duration[segment.label].append(segment.duration)
        total_region_time = sum(sum(list_duration) for list_duration in map_region_duration.values()) or 1
        list_region = sorted(
            (
                {
                    "region": label,
                    "role": run.map_region_role.get(label, TraceRun.ROLE_UNKNOWN),
                    "kind": run.map_region_kind.get(label, TraceRun.KIND_WORK),
                    "share_pct": round(TraceStats.PERCENT * sum(list_duration) / total_region_time, 1),
                    **Distribution.of(run, list_duration),
                }
                for label, list_duration in map_region_duration.items()
            ),
            key=lambda region: -region["total"],
        )
        list_slowest = [
            {
                "region": segment.label,
                "role": segment.role,
                "where": row.locator(),
                "iteration": segment.iteration,
                "at": run.to_unit(segment.start - run.start),
                "duration": run.to_unit(segment.duration),
            }
            for row, segment in sorted(
                ((row, segment) for row in run.list_row for segment in row.list_segment),
                key=lambda pair: -pair[1].duration,
            )[:top]
        ]
        return {
            **run.header(),
            "regions": list_region,
            "roles": TraceStats._roles(run),
            "overlap": TraceStats._overlap(run),
            "slowest": list_slowest,
        }

    @staticmethod
    def _roles(run: TraceRun) -> list[dict[str, Any]]:
        """Per role: the iteration time (between starts of its most frequent region) and where its row time goes."""
        list_bubble = BubbleFinder.find(run)
        list_role_stats = []
        for role in run.list_role():
            list_row = [row for row in run.list_row if row.role == role]
            map_count: dict[str, int] = defaultdict(int)
            for row in list_row:
                for segment in row.list_segment:
                    map_count[segment.label] += 1
            list_period_label = [label for label in map_count if run.map_region_kind.get(label) == TraceRun.KIND_PERIOD]
            pacing = max(sorted(list_period_label or map_count), key=lambda label: map_count[label])
            list_period: list[int] = []
            for row in list_row:
                list_start = [segment.start for segment in row.list_segment if segment.label == pacing]
                list_period += [later - earlier for earlier, later in zip(list_start, list_start[1:])]
            list_measured_row = [
                [segment for segment in row.list_segment if segment.kind != TraceRun.KIND_PERIOD] for row in list_row
            ]
            row_time = sum(
                max(segment.end for segment in list_segment) - list_segment[0].start
                for list_segment in list_measured_row
                if list_segment
            )
            gap = sum(bubble.duration for bubble in list_bubble if bubble.row.role == role and bubble.kind == Bubble.KIND_GAP)
            wait = sum(bubble.duration for bubble in list_bubble if bubble.row.role == role and bubble.kind == Bubble.KIND_WAIT)
            list_role_stats.append(
                {
                    "role": role,
                    "rows": len(list_row),
                    "iteration_region": pacing,
                    "iterations_per_row": round(map_count[pacing] / max(1, len(list_row)), 1),
                    "iteration": Distribution.of(run, list_period),
                    "work_pct": round(TraceStats.PERCENT * max(0, row_time - gap - wait) / row_time, 1) if row_time else None,
                    "wait_pct": round(TraceStats.PERCENT * wait / row_time, 1) if row_time else None,
                    "gap_pct": round(TraceStats.PERCENT * gap / row_time, 1) if row_time else None,
                }
            )
        return list_role_stats

    @staticmethod
    def _overlap(run: TraceRun) -> dict[str, Any]:
        """How much of a block's working time has two or more roles working at once, over all blocks,
        and for each role the share of its working time that another role works through."""
        busy_any = 0
        busy_several = 0
        map_role_busy: dict[str, int] = defaultdict(int)
        map_role_shared: dict[str, int] = defaultdict(int)
        for block in run.list_block():
            list_event: list[tuple[int, int, str]] = []
            for row in run.rows_of_block(block):
                for segment in row.list_segment:
                    if segment.kind in (TraceRun.KIND_WAIT, TraceRun.KIND_PERIOD) or segment.duration <= 0:
                        continue
                    list_event.append((segment.start, 1, row.role))
                    list_event.append((segment.end, -1, row.role))
            list_event.sort(key=lambda event: (event[0], event[1]))
            map_active: dict[str, int] = defaultdict(int)
            previous_time: int | None = None
            for time, delta, role in list_event:
                if previous_time is not None and time > previous_time:
                    list_active = [active_role for active_role, count in map_active.items() if count > 0]
                    elapsed = time - previous_time
                    if list_active:
                        busy_any += elapsed
                    if len(list_active) >= 2:
                        busy_several += elapsed
                    for active_role in list_active:
                        map_role_busy[active_role] += elapsed
                        if len(list_active) >= 2:
                            map_role_shared[active_role] += elapsed
                map_active[role] += delta
                previous_time = time
        return {
            "blocks": len(run.list_block()),
            "busy": run.to_unit(busy_any),
            "two_or_more_roles_pct": round(TraceStats.PERCENT * busy_several / busy_any, 1) if busy_any else 0.0,
            "by_role": [
                {
                    "role": role,
                    "overlapped_pct": round(TraceStats.PERCENT * map_role_shared[role] / map_role_busy[role], 1)
                    if map_role_busy[role]
                    else 0.0,
                }
                for role in run.list_role()
            ],
        }
