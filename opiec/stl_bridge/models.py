from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

ScoredInterval = tuple[tuple[int, int], float]


class RuleEvaluationLike(Protocol):
    name: str
    instant_robustness: float
    window_robustness: float


class GroupEvaluationLike(Protocol):
    name: str
    window_robustness: float


class MonitorResultLike(Protocol):
    is_ready: bool
    sample_index: int
    rule_evaluations: Sequence[RuleEvaluationLike]
    group_evaluations: Sequence[GroupEvaluationLike]


class RuleSnapshotLike(Protocol):
    sample_index: int
    name: str
    instant_robustness: float
    window_robustness: float


class GroupSnapshotLike(Protocol):
    sample_index: int
    name: str
    window_robustness: float


@dataclass(frozen=True)
class ProbabilisticPoint:
    series_id: str
    sample_index: int
    probability: float
    fluent: str
    arguments: tuple[str, ...]
    value: str = "true"

    def to_probec_line(self) -> str:
        arguments = ",".join(self.arguments)
        return (
            f"{self.probability:.6f}::holdsAt("
            f"{self.fluent}({arguments})={self.value},{self.sample_index})."
        )
