from __future__ import annotations

from dataclasses import dataclass, field
import sys
from typing import Literal, Sequence

from ..core import opiec_batch
from ..credibility import select_credible_intervals, select_scored_credible_intervals
from ..support import ResolverSpec
from .conversion import snapshots_to_opiec_points
from .models import MonitorResultLike, ProbabilisticPoint, ScoredInterval


def _merge_interval(
    intervals: list[ScoredInterval],
    start: int,
    end: int,
    probability: float,
) -> list[ScoredInterval]:
    filtered = [
        item
        for item in intervals
        if not (item[0][0] >= start and item[0][1] <= end)
    ]
    meeting_index = next(
        (
            index
            for index, ((_, existing_end), _) in enumerate(filtered)
            if existing_end == start
        ),
        None,
    )
    if meeting_index is None:
        filtered.append(((start, end), probability))
        return sorted(filtered, key=lambda item: item[0])

    (existing_start, existing_end), existing_probability = filtered.pop(meeting_index)
    merged_probability = (
        (existing_end - existing_start) * existing_probability
        + (end - start) * probability
    ) / (end - existing_start)
    filtered.append(((existing_start, end), merged_probability))
    return sorted(filtered, key=lambda item: item[0])


@dataclass
class _OnlineSeriesState:
    support_set: list[tuple[int, float]] | None = None
    previous_prefix: float = 0.0
    ignore_value: float = float(sys.maxsize)
    end_timestamp: int = -1
    last_probability: float | None = None
    intervals: list[ScoredInterval] = field(default_factory=list)


class OnlineOpiecBridge:
    def __init__(
        self,
        *,
        threshold: float,
        batch_size: int = 1,
        working_memory_size: int = sys.maxsize,
        resolver: ResolverSpec | None = None,
        verbose: bool = False,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.threshold = threshold
        self.batch_size = batch_size
        self.working_memory_size = working_memory_size
        self.resolver = resolver
        self.verbose = verbose
        self._states: dict[str, _OnlineSeriesState] = {}

    def append_point(self, point: ProbabilisticPoint) -> None:
        state = self._states.setdefault(point.series_id, _OnlineSeriesState())
        dense_probabilities: list[float] = []

        if state.end_timestamp == -1:
            start_timestamp = point.sample_index
        else:
            if point.sample_index <= state.end_timestamp:
                raise ValueError(
                    f"Out-of-order sample_index for {point.series_id}: "
                    f"{point.sample_index} <= {state.end_timestamp}"
                )
            if state.last_probability is None:
                raise ValueError("Missing previous probability for ongoing series state.")
            start_timestamp = state.end_timestamp + 1
            for _ in range(start_timestamp, point.sample_index):
                dense_probabilities.append(state.last_probability)

        dense_probabilities.append(point.probability)
        self._consume_dense(
            state=state,
            start_timestamp=start_timestamp,
            probabilities=dense_probabilities,
        )
        state.last_probability = point.probability

    def append_points(self, points: Sequence[ProbabilisticPoint]) -> None:
        for point in points:
            self.append_point(point)

    def feed_monitor_result(
        self,
        result: MonitorResultLike,
        *,
        stream_id: str,
        rule_signal: Literal["instant", "window"] = "instant",
        scale: float = 1.0,
        midpoint: float = 0.0,
        epsilon: float = 1e-6,
    ) -> list[ProbabilisticPoint]:
        points = snapshots_to_opiec_points(
            result,
            stream_id=stream_id,
            rule_signal=rule_signal,
            scale=scale,
            midpoint=midpoint,
            epsilon=epsilon,
        )
        self.append_points(points)
        return points

    def get_credible_intervals(self, series_id: str) -> list[tuple[int, int]]:
        state = self._states.get(series_id)
        if state is None:
            return []
        return select_credible_intervals(state.intervals)

    def get_scored_credible_intervals(self, series_id: str) -> list[ScoredInterval]:
        state = self._states.get(series_id)
        if state is None:
            return []
        return select_scored_credible_intervals(state.intervals)

    def get_all_credible_intervals(self) -> dict[str, list[tuple[int, int]]]:
        return {
            series_id: select_credible_intervals(state.intervals)
            for series_id, state in self._states.items()
        }

    def get_all_scored_credible_intervals(self) -> dict[str, list[ScoredInterval]]:
        return {
            series_id: select_scored_credible_intervals(state.intervals)
            for series_id, state in self._states.items()
        }

    def _consume_dense(
        self,
        *,
        state: _OnlineSeriesState,
        start_timestamp: int,
        probabilities: Sequence[float],
    ) -> None:
        if not probabilities:
            return

        cursor = 0
        current_start = start_timestamp
        while cursor < len(probabilities):
            batch = list(probabilities[cursor : cursor + self.batch_size])
            (
                batch_intervals,
                state.support_set,
                state.previous_prefix,
                state.ignore_value,
                state.end_timestamp,
            ) = opiec_batch(
                batch,
                threshold=self.threshold,
                start_timestamp=current_start,
                ignore_value=state.ignore_value,
                support_set=state.support_set,
                previous_prefix=state.previous_prefix,
                working_memory_size=self.working_memory_size,
                resolver=self.resolver,
                verbose=self.verbose,
            )
            for (interval_start, inclusive_end), interval_probability in batch_intervals:
                state.intervals = _merge_interval(
                    state.intervals,
                    interval_start,
                    inclusive_end + 1,
                    interval_probability,
                )
            cursor += len(batch)
            current_start += len(batch)
