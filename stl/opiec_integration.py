from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from opiec.stl_bridge import OnlineOpiecBridge, ProbabilisticPoint

from .monitor import MonitorResult


@dataclass(frozen=True)
class OpiecBridgeConfig:
    threshold: float = 0.5
    batch_size: int = 1
    working_memory_size: int = 2
    rule_signal: Literal["instant", "window"] = "instant"
    scale: float = 1.0
    midpoint: float = 0.0
    epsilon: float = 1e-6
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.threshold < 0.0 or self.threshold > 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.working_memory_size < 0:
            raise ValueError("working_memory_size must be non-negative.")
        if self.rule_signal not in {"instant", "window"}:
            raise ValueError("rule_signal must be either `instant` or `window`.")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive.")
        if self.epsilon <= 0.0 or self.epsilon >= 0.5:
            raise ValueError("epsilon must be in (0, 0.5).")


@dataclass(frozen=True)
class OpiecBridgeUpdate:
    sample_index: int
    timestamp_ns: int
    points: tuple[ProbabilisticPoint, ...]


class StlOpiecIntegration:
    def __init__(self, config: OpiecBridgeConfig):
        self.config = config
        self._bridge = OnlineOpiecBridge(
            threshold=config.threshold,
            batch_size=config.batch_size,
            working_memory_size=config.working_memory_size,
            resolver=None,
            verbose=config.verbose,
        )
        self._latest_update: OpiecBridgeUpdate | None = None

    def feed_monitor_result(
        self,
        result: MonitorResult,
        *,
        stream_id: str,
    ) -> OpiecBridgeUpdate | None:
        if not result.is_ready:
            return None

        points = tuple(
            self._bridge.feed_monitor_result(
                result,
                stream_id=stream_id,
                rule_signal=self.config.rule_signal,
                scale=self.config.scale,
                midpoint=self.config.midpoint,
                epsilon=self.config.epsilon,
            )
        )
        update = OpiecBridgeUpdate(
            sample_index=result.sample_index,
            timestamp_ns=result.timestamp_ns,
            points=points,
        )
        self._latest_update = update
        return update

    def get_latest_update(self) -> OpiecBridgeUpdate | None:
        return self._latest_update

    def get_latest_points(self) -> tuple[ProbabilisticPoint, ...]:
        if self._latest_update is None:
            return ()
        return self._latest_update.points

    def get_credible_intervals(self, series_id: str) -> tuple[tuple[int, int], ...]:
        return tuple(self._bridge.get_credible_intervals(series_id))

    def get_all_credible_intervals(self) -> dict[str, tuple[tuple[int, int], ...]]:
        return {
            series_id: tuple(intervals)
            for series_id, intervals in self._bridge.get_all_credible_intervals().items()
        }
