from __future__ import annotations

import math
from typing import Literal, Sequence

from ..io import SeriesPoint, run_opiec_series
from ..support import ResolverSpec
from .models import (
    GroupSnapshotLike,
    MonitorResultLike,
    ProbabilisticPoint,
    RuleSnapshotLike,
)


def sanitize_atom(name: str) -> str:
    lowered = name.strip().lower()
    sanitized = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in lowered)
    sanitized = sanitized.strip("_")
    if not sanitized:
        sanitized = "series"
    if sanitized[0].isdigit():
        sanitized = f"s_{sanitized}"
    return sanitized


def probability_from_robustness(
    robustness: float,
    *,
    scale: float = 1.0,
    midpoint: float = 0.0,
    epsilon: float = 1e-6,
) -> float:
    if scale <= 0.0:
        raise ValueError("scale must be positive.")
    if epsilon <= 0.0 or epsilon >= 0.5:
        raise ValueError("epsilon must be in (0, 0.5).")

    shifted = (float(robustness) - midpoint) / scale
    if shifted >= 0.0:
        z = math.exp(-shifted)
        probability = 1.0 / (1.0 + z)
    else:
        z = math.exp(shifted)
        probability = z / (1.0 + z)
    return max(epsilon, min(1.0 - epsilon, probability))


def _build_point(
    *,
    prefix: str,
    name: str,
    stream_id: str,
    sample_index: int,
    robustness: float,
    scale: float,
    midpoint: float,
    epsilon: float,
) -> ProbabilisticPoint:
    fluent = f"{prefix}_{sanitize_atom(name)}"
    argument = sanitize_atom(stream_id)
    series_id = f"{fluent}({argument})=true"
    probability = probability_from_robustness(
        robustness,
        scale=scale,
        midpoint=midpoint,
        epsilon=epsilon,
    )
    return ProbabilisticPoint(
        series_id=series_id,
        sample_index=sample_index,
        probability=probability,
        fluent=fluent,
        arguments=(argument,),
    )


def snapshots_to_opiec_points(
    result: MonitorResultLike,
    *,
    stream_id: str,
    rule_signal: Literal["instant", "window"] = "instant",
    scale: float = 1.0,
    midpoint: float = 0.0,
    epsilon: float = 1e-6,
) -> list[ProbabilisticPoint]:
    if not result.is_ready:
        return []

    points: list[ProbabilisticPoint] = []
    for rule in result.rule_evaluations:
        robustness = (
            rule.instant_robustness if rule_signal == "instant" else rule.window_robustness
        )
        points.append(
            _build_point(
                prefix="rule",
                name=rule.name,
                stream_id=stream_id,
                sample_index=result.sample_index,
                robustness=robustness,
                scale=scale,
                midpoint=midpoint,
                epsilon=epsilon,
            )
        )

    for group in result.group_evaluations:
        points.append(
            _build_point(
                prefix="group",
                name=group.name,
                stream_id=stream_id,
                sample_index=result.sample_index,
                robustness=group.window_robustness,
                scale=scale,
                midpoint=midpoint,
                epsilon=epsilon,
            )
        )
    return points


def belief_snapshots_to_opiec_points(
    *,
    stream_id: str,
    rule_snapshots: Sequence[RuleSnapshotLike] = (),
    group_snapshots: Sequence[GroupSnapshotLike] = (),
    rule_signal: Literal["instant", "window"] = "instant",
    scale: float = 1.0,
    midpoint: float = 0.0,
    epsilon: float = 1e-6,
) -> list[ProbabilisticPoint]:
    points: list[ProbabilisticPoint] = []
    for snapshot in rule_snapshots:
        robustness = (
            snapshot.instant_robustness
            if rule_signal == "instant"
            else snapshot.window_robustness
        )
        points.append(
            _build_point(
                prefix="rule",
                name=snapshot.name,
                stream_id=stream_id,
                sample_index=snapshot.sample_index,
                robustness=robustness,
                scale=scale,
                midpoint=midpoint,
                epsilon=epsilon,
            )
        )
    for snapshot in group_snapshots:
        points.append(
            _build_point(
                prefix="group",
                name=snapshot.name,
                stream_id=stream_id,
                sample_index=snapshot.sample_index,
                robustness=snapshot.window_robustness,
                scale=scale,
                midpoint=midpoint,
                epsilon=epsilon,
            )
        )
    return points


def points_to_series(
    points: Sequence[ProbabilisticPoint],
) -> dict[str, list[SeriesPoint]]:
    points_by_series: dict[str, list[SeriesPoint]] = {}
    for point in points:
        points_by_series.setdefault(point.series_id, []).append(
            (point.sample_index, point.probability)
        )
    return points_by_series


def run_opiec_points(
    points: Sequence[ProbabilisticPoint],
    *,
    threshold: float,
    batch_size: int,
    working_memory_size: int,
    resolver: ResolverSpec | None,
    verbose: bool = False,
) -> dict[str, list[tuple[int, int]]]:
    return run_opiec_series(
        points_to_series(points),
        threshold=threshold,
        batch_size=batch_size,
        working_memory_size=working_memory_size,
        resolver=resolver,
        verbose=verbose,
    )
