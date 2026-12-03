from typing import Any
from marstrace.trace.bubbles import BubbleFinder
from marstrace.trace.model import TraceRun
from marstrace.trace.stats import TraceStats


class TraceComparison:
    """Two runs side by side, usually before and after a change: the kernel span, each region's
    durations, each role's iteration time and bubble share, matched by name."""

    PERCENT = 100.0

    @staticmethod
    def change_pct(
        before: float,
        after: float,
    ) -> float | None:
        """The change from ``before`` to ``after`` in percent, None when ``before`` is 0."""
        return round(TraceComparison.PERCENT * (after - before) / before, 1) if before else None

    @staticmethod
    def report(
        before: TraceRun,
        after: TraceRun,
    ) -> dict[str, Any]:
        """Compare two runs.

        Args:
            before: the reference run
            after: the run compared with it

        Returns:
            the comparison, in the runs' shown unit
        """
        stats_before = TraceStats.report(before)
        stats_after = TraceStats.report(after)
        bubbles_before = BubbleFinder.report(before)
        bubbles_after = BubbleFinder.report(after)
        map_region_before = {region["region"]: region for region in stats_before["regions"]}
        map_region_after = {region["region"]: region for region in stats_after["regions"]}
        list_region = []
        for label in [*map_region_before, *(label for label in map_region_after if label not in map_region_before)]:
            region_before = map_region_before.get(label)
            region_after = map_region_after.get(label)
            list_region.append(
                {
                    "region": label,
                    "p50_before": region_before["p50"] if region_before else None,
                    "p50_after": region_after["p50"] if region_after else None,
                    "p50_change_pct": TraceComparison.change_pct(region_before["p50"], region_after["p50"])
                    if region_before and region_after
                    else None,
                    "count_before": region_before["count"] if region_before else 0,
                    "count_after": region_after["count"] if region_after else 0,
                    "total_before": region_before["total"] if region_before else None,
                    "total_after": region_after["total"] if region_after else None,
                }
            )
        map_role_before = {role["role"]: role for role in stats_before["roles"]}
        map_role_after = {role["role"]: role for role in stats_after["roles"]}
        map_bubble_before = {role["role"]: role for role in bubbles_before["by_role"]}
        map_bubble_after = {role["role"]: role for role in bubbles_after["by_role"]}
        list_role = []
        for role in [*map_role_before, *(role for role in map_role_after if role not in map_role_before)]:
            iteration_before = map_role_before[role]["iteration"]["p50"] if role in map_role_before else None
            iteration_after = map_role_after[role]["iteration"]["p50"] if role in map_role_after else None
            list_role.append(
                {
                    "role": role,
                    "iteration_p50_before": iteration_before,
                    "iteration_p50_after": iteration_after,
                    "iteration_change_pct": TraceComparison.change_pct(iteration_before, iteration_after)
                    if iteration_before is not None and iteration_after is not None
                    else None,
                    "bubble_pct_before": map_bubble_before[role]["bubble_pct"] if role in map_bubble_before else None,
                    "bubble_pct_after": map_bubble_after[role]["bubble_pct"] if role in map_bubble_after else None,
                }
            )
        return {
            "before": before.header(),
            "after": after.header(),
            "span_change_pct": TraceComparison.change_pct(stats_before["span"], stats_after["span"]),
            "overlap_before_pct": stats_before["overlap"]["two_or_more_roles_pct"],
            "overlap_after_pct": stats_after["overlap"]["two_or_more_roles_pct"],
            "regions": list_region,
            "roles": list_role,
        }
