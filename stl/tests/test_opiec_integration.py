from __future__ import annotations

from dataclasses import dataclass
import unittest

from stl.opiec_integration import OpiecBridgeConfig, StlOpiecIntegration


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
    timestamp_ns: int
    rule_evaluations: tuple[_RuleEvaluation, ...]
    group_evaluations: tuple[_GroupEvaluation, ...]


class StlOpiecIntegrationTests(unittest.TestCase):
    def test_feed_monitor_result_converts_points_and_updates_intervals(self) -> None:
        integration = StlOpiecIntegration(
            OpiecBridgeConfig(
                threshold=0.5,
                batch_size=1,
                working_memory_size=2,
            )
        )

        first_update = integration.feed_monitor_result(
            _MonitorResult(
                is_ready=True,
                sample_index=173,
                timestamp_ns=1_730,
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
            ),
            stream_id="stream-1",
        )

        self.assertIsNotNone(first_update)
        self.assertEqual(first_update.sample_index, 173)
        self.assertEqual(first_update.points[0].series_id, "rule_safe_distance(stream_1)=true")
        self.assertEqual(first_update.points[1].series_id, "group_formation_ok(stream_1)=true")

        integration.feed_monitor_result(
            _MonitorResult(
                is_ready=True,
                sample_index=175,
                timestamp_ns=1_750,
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
            ),
            stream_id="stream-1",
        )

        self.assertEqual(
            integration.get_credible_intervals("rule_safe_distance(stream_1)=true"),
            ((173, 176),),
        )
        self.assertIn(
            "group_formation_ok(stream_1)=true",
            integration.get_all_credible_intervals(),
        )

    def test_feed_monitor_result_ignores_non_ready_result(self) -> None:
        integration = StlOpiecIntegration(OpiecBridgeConfig())

        update = integration.feed_monitor_result(
            _MonitorResult(
                is_ready=False,
                sample_index=0,
                timestamp_ns=0,
                rule_evaluations=(),
                group_evaluations=(),
            ),
            stream_id="stream-1",
        )

        self.assertIsNone(update)
        self.assertEqual(integration.get_latest_points(), ())

    def test_config_validates_probability_threshold(self) -> None:
        with self.assertRaises(ValueError):
            OpiecBridgeConfig(threshold=1.1)


if __name__ == "__main__":
    unittest.main()
