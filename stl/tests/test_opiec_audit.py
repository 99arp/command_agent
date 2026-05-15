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
        finally:
            persistence.close()


if __name__ == "__main__":
    unittest.main()
