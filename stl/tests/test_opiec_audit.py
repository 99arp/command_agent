from __future__ import annotations

from dataclasses import dataclass
import unittest

from stl.opiec_integration import OpiecBridgeConfig, StlOpiecIntegration
from stl.persistence import AsyncMonitorPersistence, EvaluationRunRecord, SampleStreamRecord
from stl.tests.test_persistence import InMemoryBackend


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


class OpiecAuditPersistenceTests(unittest.TestCase):
    def test_feed_monitor_result_persists_auditable_opiec_points(self) -> None:
        backend = InMemoryBackend()
        persistence = AsyncMonitorPersistence(backend, batch_size=32, flush_interval_sec=10.0)
        try:
            persistence.register_stream(SampleStreamRecord(stream_id="stream-1"))
            persistence.register_run(
                EvaluationRunRecord(
                    run_id="run-1",
                    stream_id="stream-1",
                    threshold_m=10.0,
                    window_steps=5,
                    history_limit=100,
                    rules_path="stl_rules.yaml",
                    ruleset_hash="abc123",
                    ruleset_yaml="rules: []",
                )
            )
            integration = StlOpiecIntegration(
                OpiecBridgeConfig(
                    threshold=0.5,
                    batch_size=1,
                    working_memory_size=2,
                    rule_signal="instant",
                    scale=2.0,
                    midpoint=0.5,
                    epsilon=1e-4,
                ),
                audit_sink=persistence,
                run_id="run-1",
            )

            integration.feed_monitor_result(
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

            latest_rule_point = persistence.get_latest_opiec_point(
                "run-1",
                "rule_safe_distance(stream_1)=true",
            )
            self.assertIsNotNone(latest_rule_point)
            assert latest_rule_point is not None
            self.assertEqual(latest_rule_point.source_kind, "rule")
            self.assertEqual(latest_rule_point.source_name, "safe_distance")
            self.assertEqual(latest_rule_point.source_signal, "instant")
            self.assertEqual(latest_rule_point.robustness, 2.0)
            self.assertEqual(latest_rule_point.scale, 2.0)
            self.assertEqual(latest_rule_point.midpoint, 0.5)
            self.assertEqual(latest_rule_point.epsilon, 1e-4)

            group_series = persistence.get_opiec_point_series(
                "run-1",
                source_name="formation_ok",
            )
            self.assertEqual(len(group_series), 1)
            self.assertEqual(group_series[0].source_kind, "group")
            self.assertEqual(group_series[0].source_signal, "window")
            self.assertEqual(group_series[0].series_id, "group_formation_ok(stream_1)=true")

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

            latest_rule_intervals = persistence.get_latest_opiec_intervals(
                "run-1",
                "rule_safe_distance(stream_1)=true",
            )
            self.assertEqual(len(latest_rule_intervals), 1)
            self.assertEqual(latest_rule_intervals[0].source_name, "safe_distance")
            self.assertEqual(latest_rule_intervals[0].interval_start_sample_index, 173)
            self.assertEqual(
                latest_rule_intervals[0].interval_end_sample_index_exclusive,
                176,
            )
            self.assertTrue(latest_rule_intervals[0].is_open)
            self.assertAlmostEqual(
                latest_rule_intervals[0].probability,
                latest_rule_point.probability,
                places=6,
            )

            integration.feed_monitor_result(
                _MonitorResult(
                    is_ready=True,
                    sample_index=176,
                    timestamp_ns=1_760,
                    rule_evaluations=(
                        _RuleEvaluation(
                            name="safe_distance",
                            instant_robustness=-2.0,
                            window_robustness=-1.0,
                        ),
                    ),
                    group_evaluations=(
                        _GroupEvaluation(
                            name="formation_ok",
                            window_robustness=-0.2,
                        ),
                    ),
                ),
                stream_id="stream-1",
            )

            integration.feed_monitor_result(
                _MonitorResult(
                    is_ready=True,
                    sample_index=177,
                    timestamp_ns=1_770,
                    rule_evaluations=(
                        _RuleEvaluation(
                            name="safe_distance",
                            instant_robustness=-2.0,
                            window_robustness=-1.0,
                        ),
                    ),
                    group_evaluations=(
                        _GroupEvaluation(
                            name="formation_ok",
                            window_robustness=-0.2,
                        ),
                    ),
                ),
                stream_id="stream-1",
            )

            closed_rule_intervals = persistence.get_latest_opiec_intervals(
                "run-1",
                "rule_safe_distance(stream_1)=true",
            )
            self.assertEqual(len(closed_rule_intervals), 1)
            self.assertFalse(closed_rule_intervals[0].is_open)
            self.assertEqual(closed_rule_intervals[0].updated_sample_index, 177)
        finally:
            persistence.close()

    def test_persisted_interval_facts_match_current_multi_interval_selection(self) -> None:
        backend = InMemoryBackend()
        persistence = AsyncMonitorPersistence(backend, batch_size=32, flush_interval_sec=10.0)
        try:
            persistence.register_stream(SampleStreamRecord(stream_id="stream-1"))
            persistence.register_run(
                EvaluationRunRecord(
                    run_id="run-1",
                    stream_id="stream-1",
                    threshold_m=10.0,
                    window_steps=5,
                    history_limit=100,
                    rules_path="stl_rules.yaml",
                    ruleset_hash="abc123",
                    ruleset_yaml="rules: []",
                )
            )
            integration = StlOpiecIntegration(
                OpiecBridgeConfig(
                    threshold=0.5,
                    batch_size=1,
                    working_memory_size=2,
                    rule_signal="instant",
                ),
                audit_sink=persistence,
                run_id="run-1",
            )

            robustness_values = [2.0, 2.0] + ([-20.0] * 10) + [2.0, 2.0]
            for sample_index, robustness in enumerate(robustness_values, start=173):
                integration.feed_monitor_result(
                    _MonitorResult(
                        is_ready=True,
                        sample_index=sample_index,
                        timestamp_ns=sample_index * 10,
                        rule_evaluations=(
                            _RuleEvaluation(
                                name="safe_distance",
                                instant_robustness=robustness,
                                window_robustness=robustness,
                            ),
                        ),
                        group_evaluations=(),
                    ),
                    stream_id="stream-1",
                )

            series_id = "rule_safe_distance(stream_1)=true"
            expected_intervals = integration.get_credible_intervals(series_id)
            persisted_intervals = persistence.get_latest_opiec_intervals("run-1", series_id)

            self.assertEqual(len(expected_intervals), 2)
            self.assertEqual(
                [
                    (
                        interval.interval_start_sample_index,
                        interval.interval_end_sample_index_exclusive,
                    )
                    for interval in persisted_intervals
                ],
                list(expected_intervals),
            )
            self.assertEqual(
                [interval.interval_start_sample_index for interval in persisted_intervals],
                [173, 184],
            )
            self.assertEqual(
                [interval.is_open for interval in persisted_intervals],
                [False, True],
            )
        finally:
            persistence.close()


if __name__ == "__main__":
    unittest.main()
