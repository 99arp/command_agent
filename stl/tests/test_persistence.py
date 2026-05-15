from __future__ import annotations

import unittest

from stl.persistence import (
    AsyncMonitorPersistence,
    EvaluationRunRecord,
    PersistedOpiecInterval,
    PersistedOpiecPoint,
    PersistedGroupBelief,
    PersistedRuleBelief,
    PersistedSample,
    SampleStreamRecord,
)


class InMemoryBackend:
    def __init__(self):
        self.streams = {}
        self.runs = {}
        self.samples = {}
        self.rule_beliefs = {}
        self.group_beliefs = {}
        self.opiec_points = {}
        self.opiec_intervals = {}

    def ensure_schema(self) -> None:
        return None

    def upsert_stream(self, stream: SampleStreamRecord) -> None:
        self.streams[stream.stream_id] = stream

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        self.runs[run.run_id] = run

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
            self.samples[(sample.stream_id, sample.sample_index)] = sample
        for belief in rule_beliefs:
            self.rule_beliefs[(belief.run_id, belief.sample_index, belief.name)] = belief
        for belief in group_beliefs:
            self.group_beliefs[(belief.run_id, belief.sample_index, belief.name)] = belief
        for point in opiec_points:
            self.opiec_points[(point.run_id, point.sample_index, point.series_id)] = point
        for interval in opiec_intervals:
            self.opiec_intervals[
                (
                    interval.run_id,
                    interval.series_id,
                    interval.interval_start_sample_index,
                )
            ] = interval
        for interval in deleted_opiec_intervals:
            self.opiec_intervals.pop(
                (
                    interval.run_id,
                    interval.series_id,
                    interval.interval_start_sample_index,
                ),
                None,
            )

    def get_latest_belief(self, run_id: str, name: str):
        return self.get_belief_at(run_id, name, sample_index=2**63 - 1)

    def get_belief_at(self, run_id: str, name: str, *, timestamp_ns=None, sample_index=None):
        matches = self._belief_matches(
            self.rule_beliefs.values(),
            run_id,
            name,
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )
        if matches:
            return sorted(matches, key=lambda belief: belief.sample_index)[-1]

        matches = self._belief_matches(
            self.group_beliefs.values(),
            run_id,
            name,
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )
        if not matches:
            return None
        return sorted(matches, key=lambda belief: belief.sample_index)[-1]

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
        matches = self._belief_series_matches(
            self.rule_beliefs.values(),
            run_id,
            name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        if matches:
            return tuple(sorted(matches, key=lambda belief: belief.sample_index))

        matches = self._belief_series_matches(
            self.group_beliefs.values(),
            run_id,
            name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        return tuple(sorted(matches, key=lambda belief: belief.sample_index))

    def get_sample_at(self, stream_id: str, *, timestamp_ns=None, sample_index=None):
        matches = [
            sample
            for sample in self.samples.values()
            if sample.stream_id == stream_id
            and (timestamp_ns is None or sample.timestamp_ns <= timestamp_ns)
            and (sample_index is None or sample.sample_index <= sample_index)
        ]
        if not matches:
            return None
        return sorted(matches, key=lambda sample: sample.sample_index)[-1]

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        return tuple(
            self.iter_samples(
                stream_id,
                start_time_ns=start_time_ns,
                end_time_ns=end_time_ns,
                start_sample_index=start_sample_index,
                end_sample_index=end_sample_index,
            )
        )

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
        del batch_size
        matches = [
            sample
            for sample in self.samples.values()
            if sample.stream_id == stream_id
            and (start_time_ns is None or sample.timestamp_ns >= start_time_ns)
            and (end_time_ns is None or sample.timestamp_ns <= end_time_ns)
            and (start_sample_index is None or sample.sample_index >= start_sample_index)
            and (end_sample_index is None or sample.sample_index <= end_sample_index)
        ]
        for sample in sorted(matches, key=lambda sample: sample.sample_index):
            yield sample

    def get_latest_opiec_point(self, run_id: str, series_id: str):
        matches = [
            point
            for point in self.opiec_points.values()
            if point.run_id == run_id and point.series_id == series_id
        ]
        if not matches:
            return None
        return sorted(matches, key=lambda point: point.sample_index)[-1]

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
        matches = [
            point
            for point in self.opiec_points.values()
            if point.run_id == run_id
            and (series_id is None or point.series_id == series_id)
            and (source_name is None or point.source_name == source_name)
            and (start_time_ns is None or point.timestamp_ns >= start_time_ns)
            and (end_time_ns is None or point.timestamp_ns <= end_time_ns)
            and (start_sample_index is None or point.sample_index >= start_sample_index)
            and (end_sample_index is None or point.sample_index <= end_sample_index)
        ]
        return tuple(sorted(matches, key=lambda point: (point.sample_index, point.series_id)))

    def get_latest_opiec_intervals(self, run_id: str, series_id: str):
        return tuple(
            sorted(
                (
                    interval
                    for interval in self.opiec_intervals.values()
                    if interval.run_id == run_id and interval.series_id == series_id
                ),
                key=lambda interval: interval.interval_start_sample_index,
            )
        )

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
        matches = [
            interval
            for interval in self.opiec_intervals.values()
            if interval.run_id == run_id
            and (series_id is None or interval.series_id == series_id)
            and (source_name is None or interval.source_name == source_name)
            and (
                start_time_ns is None
                or interval.updated_timestamp_ns >= start_time_ns
            )
            and (
                end_time_ns is None
                or interval.created_timestamp_ns <= end_time_ns
            )
            and (
                start_sample_index is None
                or interval.interval_end_sample_index_exclusive > start_sample_index
            )
            and (
                end_sample_index is None
                or interval.interval_start_sample_index <= end_sample_index
            )
        ]
        return tuple(
            sorted(
                matches,
                key=lambda interval: (
                    interval.series_id,
                    interval.interval_start_sample_index,
                    interval.interval_end_sample_index_exclusive,
                ),
            )
        )

    @staticmethod
    def _belief_matches(beliefs, run_id: str, name: str, *, timestamp_ns=None, sample_index=None):
        return [
            belief
            for belief in beliefs
            if belief.run_id == run_id
            and belief.name == name
            and (timestamp_ns is None or belief.timestamp_ns <= timestamp_ns)
            and (sample_index is None or belief.sample_index <= sample_index)
        ]

    @staticmethod
    def _belief_series_matches(
        beliefs,
        run_id: str,
        name: str,
        *,
        start_time_ns=None,
        end_time_ns=None,
        start_sample_index=None,
        end_sample_index=None,
    ):
        return [
            belief
            for belief in beliefs
            if belief.run_id == run_id
            and belief.name == name
            and (start_time_ns is None or belief.timestamp_ns >= start_time_ns)
            and (end_time_ns is None or belief.timestamp_ns <= end_time_ns)
            and (start_sample_index is None or belief.sample_index >= start_sample_index)
            and (end_sample_index is None or belief.sample_index <= end_sample_index)
        ]


class AsyncMonitorPersistenceTest(unittest.TestCase):
    def test_query_flushes_pending_batches(self):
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
            persistence.record_sample(
                PersistedSample(
                    stream_id="stream-1",
                    sample_index=0,
                    timestamp_ns=100,
                    origin=(0.0, 0.0, 0.0),
                    drone1=(1.0, 0.0, 0.0),
                    drone2=(2.0, 0.0, 0.0),
                )
            )
            persistence.record_evaluations(
                rule_beliefs=(
                    PersistedRuleBelief(
                        run_id="run-1",
                        sample_index=0,
                        timestamp_ns=100,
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
                        sample_index=0,
                        timestamp_ns=100,
                        name="distance",
                        rule_count=1,
                        window_robustness=1.5,
                        ok_now=True,
                        ok_window=True,
                    ),
                ),
            )

            latest = persistence.get_latest_belief("run-1", "safe_distance")
            self.assertIsNotNone(latest)
            self.assertEqual(latest.sample_index, 0)

            sample = persistence.get_sample_at("stream-1", sample_index=0)
            self.assertIsNotNone(sample)
            self.assertEqual(sample.origin, (0.0, 0.0, 0.0))
        finally:
            persistence.close()

    def test_step_queries_and_close_flush_all_pending_rows(self):
        backend = InMemoryBackend()
        persistence = AsyncMonitorPersistence(backend, batch_size=128, flush_interval_sec=10.0)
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
        persistence.record_sample(
            PersistedSample(
                stream_id="stream-1",
                sample_index=0,
                timestamp_ns=100,
                origin=(0.0, 0.0, 0.0),
                drone1=(1.0, 0.0, 0.0),
                drone2=(2.0, 0.0, 0.0),
            )
        )
        persistence.record_sample(
            PersistedSample(
                stream_id="stream-1",
                sample_index=1,
                timestamp_ns=200,
                origin=(0.5, 0.0, 0.0),
                drone1=(1.5, 0.0, 0.0),
                drone2=(2.5, 0.0, 0.0),
            )
        )
        persistence.record_evaluations(
            rule_beliefs=(
                PersistedRuleBelief(
                    run_id="run-1",
                    sample_index=0,
                    timestamp_ns=100,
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
                PersistedRuleBelief(
                    run_id="run-1",
                    sample_index=1,
                    timestamp_ns=200,
                    name="safe_distance",
                    label="safe distance",
                    threshold=10.0,
                    op=">",
                    temporal_op="always",
                    interval=(0, 4),
                    current_value=8.0,
                    instant_robustness=-2.0,
                    window_robustness=-1.0,
                    ok_now=False,
                    ok_window=False,
                ),
            ),
            group_beliefs=(),
        )

        series = persistence.get_belief_series(
            "run-1",
            "safe_distance",
            start_sample_index=0,
            end_sample_index=1,
        )
        self.assertEqual([belief.sample_index for belief in series], [0, 1])
        self.assertEqual([belief.ok_window for belief in series], [True, False])

        step_belief = persistence.get_belief_at(
            "run-1",
            "safe_distance",
            sample_index=1,
        )
        self.assertIsNotNone(step_belief)
        self.assertFalse(step_belief.ok_now)

        samples = tuple(persistence.iter_samples("stream-1"))
        self.assertEqual([sample.sample_index for sample in samples], [0, 1])

        persistence.close()
        self.assertEqual(len(backend.samples), 2)
        self.assertEqual(len(backend.rule_beliefs), 2)

    def test_opiec_interval_queries_flush_and_return_latest_snapshot(self):
        backend = InMemoryBackend()
        persistence = AsyncMonitorPersistence(backend, batch_size=128, flush_interval_sec=10.0)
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
                        interval_start_sample_index=173,
                        interval_end_sample_index_exclusive=174,
                        probability=0.9,
                        is_open=True,
                        created_sample_index=173,
                        created_timestamp_ns=1_730,
                        updated_sample_index=173,
                        updated_timestamp_ns=1_730,
                    ),
                    PersistedOpiecInterval(
                        run_id="run-1",
                        source_kind="rule",
                        source_name="safe_distance",
                        source_signal="instant",
                        series_id="rule_safe_distance(stream_1)=true",
                        fluent="rule_safe_distance",
                        arguments=("stream_1",),
                        value="true",
                        interval_start_sample_index=173,
                        interval_end_sample_index_exclusive=176,
                        probability=0.9,
                        is_open=True,
                        created_sample_index=173,
                        created_timestamp_ns=1_730,
                        updated_sample_index=175,
                        updated_timestamp_ns=1_750,
                    ),
                )
            )

            latest = persistence.get_latest_opiec_intervals(
                "run-1",
                "rule_safe_distance(stream_1)=true",
            )
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest[0].updated_sample_index, 175)
            self.assertEqual(latest[0].interval_end_sample_index_exclusive, 176)
            self.assertTrue(latest[0].is_open)

            interval_series = persistence.get_opiec_interval_series(
                "run-1",
                source_name="safe_distance",
            )
            self.assertEqual(len(interval_series), 1)
            self.assertEqual(interval_series[0].created_sample_index, 173)
            self.assertEqual(interval_series[0].updated_sample_index, 175)
        finally:
            persistence.close()


if __name__ == "__main__":
    unittest.main()
