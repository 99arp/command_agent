from __future__ import annotations

import unittest
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from nemo import HUMAN_AUTHORED_MARKER, NemoWorkspaceExporter
import stl.persistence as persistence_module
from stl.persistence import (
    AsyncMonitorPersistence,
    EvaluationRunRecord,
    PersistedGroupBelief,
    PersistedOpiecInterval,
    PersistedOpiecPoint,
    PersistedRuleBelief,
    PersistedSample,
    SampleStreamRecord,
)


class InMemoryNemoBackend:
    def __init__(self) -> None:
        self.nemo_facts = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_stream(self, stream: SampleStreamRecord) -> None:
        self._upsert_facts(persistence_module._stream_nemo_facts(stream))

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        self._upsert_facts(persistence_module._run_nemo_facts(run))

    def write_batch(
        self,
        samples,
        rule_beliefs,
        group_beliefs,
        opiec_points,
        opiec_intervals,
        deleted_opiec_intervals,
    ) -> None:
        for sample in samples:
            self._upsert_facts(persistence_module._sample_nemo_facts(sample))
        for belief in rule_beliefs:
            self._upsert_facts(persistence_module._rule_belief_nemo_facts(belief))
        for belief in group_beliefs:
            self._upsert_facts(persistence_module._group_belief_nemo_facts(belief))
        for point in opiec_points:
            self._upsert_facts(persistence_module._opiec_point_nemo_facts(point))
        for interval in opiec_intervals:
            self._upsert_facts(persistence_module._opiec_interval_nemo_facts(interval))
        for interval in deleted_opiec_intervals:
            main_fact_id, arg_prefix = persistence_module._deleted_interval_nemo_fact_ids(
                interval
            )
            self.nemo_facts.pop(main_fact_id, None)
            for fact_id in tuple(self.nemo_facts):
                if fact_id.startswith(arg_prefix):
                    del self.nemo_facts[fact_id]

    def get_latest_belief(self, run_id: str, name: str):
        del run_id, name
        return None

    def get_belief_at(self, run_id: str, name: str, *, timestamp_ns=None, sample_index=None):
        del run_id, name, timestamp_ns, sample_index
        return None

    def get_belief_series(
        self,
        run_id: str,
        name: str,
        *,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        del (
            run_id,
            name,
            start_time_ns,
            end_time_ns,
            start_sample_index,
            end_sample_index,
        )
        return ()

    def get_sample_at(self, stream_id: str, *, timestamp_ns=None, sample_index=None):
        del stream_id, timestamp_ns, sample_index
        return None

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        del (
            stream_id,
            start_time_ns,
            end_time_ns,
            start_sample_index,
            end_sample_index,
        )
        return ()

    def get_latest_opiec_point(self, run_id: str, series_id: str):
        del run_id, series_id
        return None

    def get_opiec_point_series(
        self,
        run_id: str,
        *,
        series_id=None,
        source_name=None,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        del (
            run_id,
            series_id,
            source_name,
            start_time_ns,
            end_time_ns,
            start_sample_index,
            end_sample_index,
        )
        return ()

    def get_latest_opiec_intervals(self, run_id: str, series_id: str):
        del run_id, series_id
        return ()

    def get_opiec_interval_series(
        self,
        run_id: str,
        *,
        series_id=None,
        source_name=None,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        del (
            run_id,
            series_id,
            source_name,
            start_time_ns,
            end_time_ns,
            start_sample_index,
            end_sample_index,
        )
        return ()

    def iter_samples(
        self,
        stream_id: str,
        *,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
        batch_size=1000,
    ):
        del (
            stream_id,
            start_time_ns,
            end_time_ns,
            start_sample_index,
            end_sample_index,
            batch_size,
        )
        return iter(())

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ):
        facts = list(self.nemo_facts.values())
        if stream_id is not None and run_id is not None:
            facts = [
                fact
                for fact in facts
                if fact.stream_id == stream_id or fact.run_id == run_id
            ]
        elif stream_id is not None:
            facts = [fact for fact in facts if fact.stream_id == stream_id]
        elif run_id is not None:
            facts = [fact for fact in facts if fact.run_id == run_id]
        return tuple(
            sorted(
                facts,
                key=lambda fact: (
                    -1 if fact.sample_index is None else fact.sample_index,
                    fact.sort_group,
                    fact.fact_id,
                ),
            )
        )

    def _upsert_facts(self, facts) -> None:
        for fact in facts:
            self.nemo_facts[fact.fact_id] = fact


class NemoExportTests(unittest.TestCase):
    def test_async_persistence_materializes_nemo_compatible_facts(self) -> None:
        backend = InMemoryNemoBackend()
        persistence = AsyncMonitorPersistence(backend, batch_size=32, flush_interval_sec=10.0)
        try:
            persistence.register_stream(
                SampleStreamRecord(
                    stream_id="stream-1",
                    metadata={"mission": {"name": "alpha"}},
                )
            )
            persistence.register_run(
                EvaluationRunRecord(
                    run_id="run-1",
                    stream_id="stream-1",
                    threshold_m=10.0,
                    window_steps=5,
                    history_limit=100,
                    rules_path="stl_rules/drone_rules.yaml",
                    ruleset_hash="abc123",
                    ruleset_yaml="rules: []",
                    metadata={"combine_operator": "and"},
                )
            )
            persistence.record_sample(
                PersistedSample(
                    stream_id="stream-1",
                    sample_index=7,
                    timestamp_ns=700,
                    origin=(0.0, 0.0, 1.0),
                    drone1=(1.0, 2.0, 3.0),
                    drone2=(4.0, 5.0, 6.0),
                )
            )
            persistence.record_evaluations(
                rule_beliefs=(
                    PersistedRuleBelief(
                        run_id="run-1",
                        sample_index=7,
                        timestamp_ns=700,
                        name="safe_distance",
                        label="safe distance",
                        threshold=10.0,
                        op=">",
                        temporal_op="always",
                        interval=(0, 4),
                        current_value=12.0,
                        instant_robustness=2.0,
                        window_robustness=1.5,
                        ok_now=True,
                        ok_window=True,
                    ),
                ),
                group_beliefs=(
                    PersistedGroupBelief(
                        run_id="run-1",
                        sample_index=7,
                        timestamp_ns=700,
                        name="formation_ok",
                        rule_count=1,
                        window_robustness=1.5,
                        ok_now=True,
                        ok_window=True,
                    ),
                ),
            )
            persistence.record_opiec_points(
                (
                    PersistedOpiecPoint(
                        run_id="run-1",
                        sample_index=7,
                        timestamp_ns=700,
                        source_kind="rule",
                        source_name="safe_distance",
                        source_signal="instant",
                        series_id="rule_safe_distance(stream_1)=true",
                        fluent="rule_safe_distance",
                        arguments=("stream_1",),
                        value="true",
                        robustness=2.0,
                        probability=0.9,
                        scale=1.0,
                        midpoint=0.0,
                        epsilon=1e-6,
                    ),
                )
            )
            persistence.record_opiec_intervals(
                (
                    PersistedOpiecInterval(
                        run_id="run-1",
                        source_kind="rule",
                        source_name="safe_distance",
                        source_signal="instant",
                        series_id="rule_safe_distance(stream_1)=true",
                        fluent="rule_safe_distance",
                        arguments=("stream_1",),
                        value="true",
                        interval_start_sample_index=7,
                        interval_end_sample_index_exclusive=8,
                        probability=0.9,
                        is_open=True,
                        created_sample_index=7,
                        created_timestamp_ns=700,
                        updated_sample_index=7,
                        updated_timestamp_ns=700,
                    ),
                )
            )

            facts = persistence.get_nemo_facts(stream_id="stream-1", run_id="run-1")
            rendered_facts = {fact.fact_text for fact in facts}

            self.assertIn('sample_stream("stream-1").', rendered_facts)
            self.assertIn(
                'sample_stream_metadata("stream-1", "mission.name", "alpha").',
                rendered_facts,
            )
            self.assertIn(
                'monitor_sample_position("stream-1", 7, 700, "drone1", 1.0, 2.0, 3.0).',
                rendered_facts,
            )
            self.assertIn(
                'stl_rule_evaluation("run-1", 7, 700, "safe_distance", "safe distance", 10.0, ">", "always", 0, 4, 12.0, 2.0, 1.5, true, true).',
                rendered_facts,
            )
            self.assertIn(
                'opiec_bridge_point_argument("run-1", 7, "rule_safe_distance(stream_1)=true", 0, "stream_1").',
                rendered_facts,
            )
            self.assertIn(
                'opiec_interval_fact("run-1", "rule", "safe_distance", "instant", "rule_safe_distance(stream_1)=true", "rule_safe_distance", "true", 7, 8, 0.9, true, 7, 700, 7, 700).',
                rendered_facts,
            )
        finally:
            persistence.close()

    def test_nemo_exporter_writes_generated_program_and_preserves_user_rules(self) -> None:
        backend = InMemoryNemoBackend()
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
                    rules_path="stl_rules/drone_rules.yaml",
                    ruleset_hash="abc123",
                    ruleset_yaml="rules: []",
                )
            )
            with TemporaryDirectory() as tmp_dir:
                exporter = NemoWorkspaceExporter(
                    fact_source=persistence,
                    output_root=tmp_dir,
                    package_name="drone_rules",
                    stream_id="stream-1",
                    run_id="run-1",
                    export_interval_sec=0.01,
                )
                exporter.layout.generated_facts_path.write_text(
                    "% stale generated facts\nstale_fact(\"old\").\n",
                    encoding="utf-8",
                )
                exporter.layout.program_path.write_text(
                    "% stale program\nstale_rule(?X) :- stale_fact(?X).\n",
                    encoding="utf-8",
                )
                exporter.layout.rules_path.write_text(
                    "% custom rule\n"
                    "ready_run(?Run) :- evaluation_run(?Run, ?Stream, ?Threshold, ?Window, ?History, ?RulesPath, ?RulesHash).\n",
                    encoding="utf-8",
                )
                persistence.record_sample(
                    PersistedSample(
                        stream_id="stream-1",
                        sample_index=1,
                        timestamp_ns=100,
                        origin=(0.0, 0.0, 0.0),
                        drone1=(1.0, 0.0, 0.0),
                        drone2=(2.0, 0.0, 0.0),
                    )
                )
                exporter.request_export()
                exporter.close()

                generated_facts = exporter.layout.generated_facts_path.read_text(encoding="utf-8")
                program = exporter.layout.program_path.read_text(encoding="utf-8")
                rules = exporter.layout.rules_path.read_text(encoding="utf-8")
                runner = exporter.layout.run_analysis_path.read_text(encoding="utf-8")

                self.assertNotIn(HUMAN_AUTHORED_MARKER, rules)
                self.assertNotIn("stale_fact", generated_facts)
                self.assertNotIn("stale_rule", program)
                self.assertTrue(exporter.layout.analysis_dir.is_dir())
                self.assertIn('OUTPUT_DIR="$SCRIPT_DIR/analysis"', runner)
                self.assertIn('GENERATED_FACTS_PATH="$SCRIPT_DIR/generated_facts.nemo"', runner)
                self.assertIn('RULES_PATH="$SCRIPT_DIR/rules.nemo"', runner)
                self.assertIn('cat "$GENERATED_FACTS_PATH"', runner)
                self.assertIn('cat "$RULES_PATH"', runner)
                self.assertIn('"$PROGRAM_PATH" -D "$OUTPUT_DIR" -o', runner)
                self.assertIn('monitor_sample("stream-1", 1, 100).', generated_facts)
                self.assertIn(
                    "ready_run(?Run) :- evaluation_run(?Run, ?Stream, ?Threshold, ?Window, ?History, ?RulesPath, ?RulesHash).",
                    program,
                )
                self.assertIn('evaluation_run("run-1", "stream-1", 10.0, 5, 100, "stl_rules/drone_rules.yaml", "abc123").', program)
        finally:
            persistence.close()

    def test_analysis_runner_rebuilds_program_from_current_rules(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / "nemo" / "outputs"
            exporter = NemoWorkspaceExporter(
                fact_source=InMemoryNemoBackend(),
                output_root=output_root,
                package_name="drone_rules",
                stream_id="stream-1",
                run_id="run-1",
                export_interval_sec=10.0,
            )
            try:
                exporter.layout.generated_facts_path.write_text(
                    '% generated\nmonitor_sample("stream-1", 1, 100).\n',
                    encoding="utf-8",
                )
                exporter.layout.rules_path.write_text(
                    '% current rules\nquery_result(?Run) :- evaluation_run(?Run, ?Stream, ?Threshold, ?Window, ?History, ?RulesPath, ?RulesHash).\n',
                    encoding="utf-8",
                )

                fake_nmo_path = exporter.layout.package_dir.parents[1] / "nmo"
                capture_path = exporter.layout.package_dir / "captured_program.nemo"
                fake_nmo_path.write_text(
                    "\n".join(
                        [
                            "#!/usr/bin/env bash",
                            "set -euo pipefail",
                            f'cp "$1" "{capture_path}"',
                            'printf "fake nmo\\n"',
                            "",
                        ]
                    ),
                    encoding="utf-8",
                )
                fake_nmo_path.chmod(0o755)

                result = subprocess.run(
                    [str(exporter.layout.run_analysis_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )

                self.assertEqual(result.stdout.strip(), "fake nmo")
                captured_program = capture_path.read_text(encoding="utf-8")
                self.assertIn('monitor_sample("stream-1", 1, 100).', captured_program)
                self.assertIn("query_result(?Run) :- evaluation_run(?Run, ?Stream, ?Threshold, ?Window, ?History, ?RulesPath, ?RulesHash).", captured_program)
                self.assertIn("% --- rules.nemo ---", captured_program)
            finally:
                exporter.close()
                if fake_nmo_path.exists():
                    fake_nmo_path.unlink()


if __name__ == "__main__":
    unittest.main()
