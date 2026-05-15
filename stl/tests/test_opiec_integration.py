from __future__ import annotations

from dataclasses import dataclass
from tempfile import TemporaryDirectory
import unittest

from stl.opiec_integration import (
    OpiecBridgeConfig,
    StlOpiecIntegration,
    build_declaration_specs,
    prepare_opiec_package,
)


@dataclass(frozen=True)
class _RuleEvaluation:
    name: str
    instant_robustness: float
    window_robustness: float
    current_value: float | None = None
    threshold: float | None = None
    op: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class _GroupEvaluation:
    name: str
    window_robustness: float


@dataclass(frozen=True)
class _CompiledRule:
    name: str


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
        self.assertEqual(first_update.declaration_records[0].source_name, "safe_distance")
        self.assertEqual(first_update.declaration_records[0].source_signal, "instant")
        self.assertEqual(first_update.declaration_records[1].source_kind, "group")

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

    def test_prepare_opiec_package_generates_scaffold_and_validation_errors(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            declaration_specs = build_declaration_specs(
                compiled_rules=(_CompiledRule(name="safe_distance"),),
                grouped_rules=("formation_ok",),
                rule_signal="instant",
            )
            package_status = prepare_opiec_package(
                output_root=tmp_dir,
                package_name="drone_rules",
                stream_id="stream-1",
                declaration_specs=declaration_specs,
            )

            declarations = package_status.layout.declarations_path.read_text(encoding="utf-8")
            loader = package_status.layout.loader_path.read_text(encoding="utf-8")
            time_model = package_status.layout.time_model_path.read_text(encoding="utf-8")
            prob_initially = package_status.layout.prob_initially_path.read_text(encoding="utf-8")
            query_facts = package_status.layout.query_facts_path.read_text(encoding="utf-8")
            query_rules = package_status.layout.query_rules_path.read_text(encoding="utf-8")
            rules_placeholder = package_status.layout.rules_path.read_text(encoding="utf-8")

            self.assertFalse(package_status.is_ready)
            self.assertIn("dynamicEntity(bridge_stream, 1).", declarations)
            self.assertIn("bridge_stream(stream_1).", declarations)
            self.assertIn("% source: rule:safe_distance (instant)", declarations)
            self.assertIn("fluent(rule_safe_distance, [bridge_stream], [true]).", declarations)
            self.assertIn(
                "%--------- statically determined fluents -----------------%",
                declarations,
            )
            self.assertIn("sdFluent(rule_safe_distance).", declarations)
            self.assertIn("sdFluent(group_formation_ok).", declarations)
            self.assertIn(
                "groundFluent(rule_safe_distance, rule_safe_distance(Stream)):- bridge_stream(Stream).",
                declarations,
            )
            self.assertIn("['event_description/prob_initially']", loader)
            self.assertIn("['event_description/query_facts']", loader)
            self.assertIn("['event_description/query_rules']", loader)
            self.assertIn("firstTimepoint(0).", time_model)
            self.assertIn("Tnext is T+1.", time_model)
            self.assertIn("Tprev is T-1.", time_model)
            self.assertIn("assertInitialProbabilities:-", prob_initially)
            self.assertIn(":- dynamic bridge_point/11.", query_facts)
            self.assertIn("bridge_source('rule', 'safe_distance', 'instant', 'rule_safe_distance').", query_facts)
            self.assertIn("satisfied_at(Source, T):-", query_rules)
            self.assertIn("group_failure_cause(Group, T, Rule):-", query_rules)
            self.assertIn(
                "assertz((0::cached(holdsAt(rule_safe_distance(_Stream)=true))))",
                prob_initially,
            )
            self.assertIn(
                "assertz((0::cached(holdsAt(group_formation_ok(_Stream)=true))))",
                prob_initially,
            )
            self.assertIn("HUMAN_AUTHORED_REQUIRED", rules_placeholder)
            self.assertTrue(package_status.errors)

    def test_bridge_does_not_start_until_package_is_complete(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            declaration_specs = build_declaration_specs(
                compiled_rules=(_CompiledRule(name="safe_distance"),),
                grouped_rules=(),
                rule_signal="instant",
            )
            integration = StlOpiecIntegration(
                OpiecBridgeConfig(
                    threshold=0.5,
                    batch_size=1,
                    working_memory_size=2,
                ),
                package_output_root=tmp_dir,
                package_name="drone_rules",
                stream_id="stream-1",
                declaration_specs=declaration_specs,
            )

            update = integration.feed_monitor_result(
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
                    group_evaluations=(),
                ),
                stream_id="stream-1",
            )

            self.assertIsNone(update)
            assert integration.get_package_status() is not None
            self.assertFalse(integration.get_package_status().is_ready)

    def test_prepare_opiec_package_is_ready_after_human_files_are_filled(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            declaration_specs = build_declaration_specs(
                compiled_rules=(_CompiledRule(name="safe_distance"),),
                grouped_rules=("formation_ok",),
                rule_signal="instant",
            )
            first_status = prepare_opiec_package(
                output_root=tmp_dir,
                package_name="drone_rules",
                stream_id="stream-1",
                declaration_specs=declaration_specs,
            )
            for path in (
                first_status.layout.rules_path,
                first_status.layout.hierarchy_path,
            ):
                path.write_text("% human-authored\n", encoding="utf-8")

            second_status = prepare_opiec_package(
                output_root=tmp_dir,
                package_name="drone_rules",
                stream_id="stream-1",
                declaration_specs=declaration_specs,
            )

            self.assertTrue(second_status.is_ready)
            self.assertEqual(second_status.errors, ())

    def test_query_framework_tracks_rule_and_group_failures(self) -> None:
        declaration_specs = build_declaration_specs(
            compiled_rules=(
                _CompiledRule(name="safe_distance"),
                _CompiledRule(name="safe_height"),
            ),
            grouped_rules={
                "safety": (
                    _CompiledRule(name="safe_distance"),
                    _CompiledRule(name="safe_height"),
                )
            },
            rule_signal="instant",
        )
        integration = StlOpiecIntegration(
            OpiecBridgeConfig(
                threshold=0.5,
                batch_size=1,
                working_memory_size=2,
            ),
            declaration_specs=declaration_specs,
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
                        current_value=12.0,
                        threshold=10.0,
                        op=">",
                        label="safe distance",
                    ),
                    _RuleEvaluation(
                        name="safe_height",
                        instant_robustness=-0.5,
                        window_robustness=-0.5,
                        current_value=9.5,
                        threshold=10.0,
                        op=">",
                        label="safe height",
                    ),
                ),
                group_evaluations=(
                    _GroupEvaluation(
                        name="safety",
                        window_robustness=-0.5,
                    ),
                ),
            ),
            stream_id="stream-1",
        )

        integration.feed_monitor_result(
            _MonitorResult(
                is_ready=True,
                sample_index=174,
                timestamp_ns=1_740,
                rule_evaluations=(
                    _RuleEvaluation(
                        name="safe_distance",
                        instant_robustness=2.0,
                        window_robustness=1.0,
                        current_value=12.0,
                        threshold=10.0,
                        op=">",
                    ),
                    _RuleEvaluation(
                        name="safe_height",
                        instant_robustness=1.0,
                        window_robustness=1.0,
                        current_value=11.0,
                        threshold=10.0,
                        op=">",
                    ),
                ),
                group_evaluations=(
                    _GroupEvaluation(
                        name="safety",
                        window_robustness=1.0,
                    ),
                ),
            ),
            stream_id="stream-1",
        )

        safe_height_records = integration.get_query_records("safe_height")
        self.assertEqual(len(safe_height_records), 2)
        self.assertFalse(safe_height_records[0].is_satisfied)
        self.assertTrue(safe_height_records[1].is_satisfied)

        safety_intervals = integration.get_satisfaction_intervals("safety")
        self.assertEqual(
            [(interval.start_sample_index, interval.end_sample_index, interval.is_satisfied) for interval in safety_intervals],
            [(173, 173, False), (174, 174, True)],
        )
        self.assertEqual(
            integration.get_credible_intervals_for_source("safe_height"),
            ((173, 175),),
        )

        safe_height_explanation = integration.explain_source_range(
            "safe_height",
            start_sample_index=173,
            end_sample_index=174,
        )
        assert safe_height_explanation is not None
        self.assertEqual(len(safe_height_explanation.failure_causes), 1)
        self.assertIn(
            "value 9.5 > 10 was not satisfied",
            safe_height_explanation.failure_causes[0].reason,
        )

        group_failure = integration.explain_group_failure("safety", sample_index=173)
        assert group_failure is not None
        self.assertEqual(group_failure.group_record.source_name, "safety")
        self.assertEqual(
            [cause.source_name for cause in group_failure.causes],
            ["safe_height"],
        )
        self.assertEqual(
            group_failure.causes[0].dependent_sources,
            (),
        )


if __name__ == "__main__":
    unittest.main()
