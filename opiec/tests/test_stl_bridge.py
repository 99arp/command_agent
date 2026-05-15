from __future__ import annotations

from dataclasses import dataclass
import unittest

from opiec.io import run_opiec_series
from opiec.stl_bridge import (
    OnlineOpiecBridge,
    ProbabilisticPoint,
    probability_from_robustness,
    snapshots_to_opiec_points,
)


@dataclass(frozen=True)
class _RuleEvaluation:
    name: str
    instant_robustness: float
    window_robustness: float


@dataclass(frozen=True)
class _GroupEvaluation:
    name: str
    window_robustness: float


@dataclass(frozen=True)
class _MonitorResult:
    is_ready: bool
    sample_index: int
    rule_evaluations: tuple[_RuleEvaluation, ...]
    group_evaluations: tuple[_GroupEvaluation, ...]


class STLBridgeTests(unittest.TestCase):
    def test_probability_from_robustness_uses_sigmoid_default(self) -> None:
        self.assertAlmostEqual(probability_from_robustness(0.0), 0.5, places=6)
        self.assertGreater(probability_from_robustness(1.0), 0.5)
        self.assertLess(probability_from_robustness(-1.0), 0.5)

    def test_snapshots_to_opiec_points_generates_rule_and_group_series(self) -> None:
        result = _MonitorResult(
            is_ready=True,
            sample_index=173,
            rule_evaluations=(
                _RuleEvaluation(
                    name="safe_distance",
                    instant_robustness=2.0,
                    window_robustness=1.0,
                ),
            ),
            group_evaluations=(
                _GroupEvaluation(
                    name="formation_ok",
                    window_robustness=0.2,
                ),
            ),
        )

        points = snapshots_to_opiec_points(result, stream_id="stream-1")
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0].series_id, "rule_safe_distance(stream_1)=true")
        self.assertEqual(points[0].sample_index, 173)
        self.assertIn(
            "holdsAt(rule_safe_distance(stream_1)=true,173)",
            points[0].to_probec_line(),
        )
        self.assertEqual(points[1].series_id, "group_formation_ok(stream_1)=true")

    def test_run_opiec_series_preserves_sample_index_timeline(self) -> None:
        intervals = run_opiec_series(
            {
                "rule_safe_distance(stream_1)=true": [
                    (173, 0.9),
                    (175, 0.9),
                ]
            },
            threshold=0.5,
            batch_size=1,
            working_memory_size=2,
            resolver=None,
        )

        self.assertEqual(intervals["rule_safe_distance(stream_1)=true"], [(173, 176)])

    def test_online_bridge_matches_offline_series_results(self) -> None:
        bridge = OnlineOpiecBridge(
            threshold=0.5,
            batch_size=1,
            working_memory_size=2,
            resolver=None,
        )
        series_id = "rule_safe_distance(stream_1)=true"
        bridge.append_point(
            ProbabilisticPoint(
                series_id=series_id,
                sample_index=173,
                probability=0.9,
                fluent="rule_safe_distance",
                arguments=("stream_1",),
            )
        )
        bridge.append_point(
            ProbabilisticPoint(
                series_id=series_id,
                sample_index=175,
                probability=0.9,
                fluent="rule_safe_distance",
                arguments=("stream_1",),
            )
        )

        self.assertEqual(bridge.get_credible_intervals(series_id), [(173, 176)])
        scored_intervals = bridge.get_scored_credible_intervals(series_id)
        self.assertEqual(len(scored_intervals), 1)
        self.assertEqual(scored_intervals[0][0], (173, 176))
        self.assertAlmostEqual(scored_intervals[0][1], 0.9, places=6)


if __name__ == "__main__":
    unittest.main()
