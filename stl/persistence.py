from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
from queue import Empty, Queue
import threading
import time
from typing import Any, Iterable, Iterator, Optional, Protocol, Sequence

from nemo import NemoFactRecord, NemoScalar

try:
    import psycopg
except ImportError:  # pragma: no cover - optional dependency
    psycopg = None


SCHEMA_PATH = Path(__file__).with_name("sql").joinpath("stl_monitor_postgres.sql")


@dataclass(frozen=True)
class SampleStreamRecord:
    stream_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationRunRecord:
    run_id: str
    stream_id: str
    threshold_m: float
    window_steps: int
    history_limit: int
    rules_path: Optional[str]
    ruleset_hash: str
    ruleset_yaml: str
    source_run_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PersistedSample:
    stream_id: str
    sample_index: int
    timestamp_ns: int
    origin: tuple[float, float, float]
    drone1: tuple[float, float, float]
    drone2: tuple[float, float, float]


@dataclass(frozen=True)
class PersistedRuleBelief:
    run_id: str
    sample_index: int
    timestamp_ns: int
    name: str
    label: str
    threshold: float
    op: str
    temporal_op: str
    interval: tuple[int, int]
    current_value: float
    instant_robustness: float
    window_robustness: float
    ok_now: bool
    ok_window: bool


@dataclass(frozen=True)
class PersistedGroupBelief:
    run_id: str
    sample_index: int
    timestamp_ns: int
    name: str
    rule_count: int
    window_robustness: float
    ok_now: bool
    ok_window: bool


@dataclass(frozen=True)
class PersistedOpiecPoint:
    run_id: str
    sample_index: int
    timestamp_ns: int
    source_kind: str
    source_name: str
    source_signal: str
    series_id: str
    fluent: str
    arguments: tuple[str, ...]
    value: str
    robustness: float
    probability: float
    scale: float
    midpoint: float
    epsilon: float


@dataclass(frozen=True)
class PersistedOpiecInterval:
    run_id: str
    source_kind: str
    source_name: str
    source_signal: str
    series_id: str
    fluent: str
    arguments: tuple[str, ...]
    value: str
    interval_start_sample_index: int
    interval_end_sample_index_exclusive: int
    probability: float
    is_open: bool
    created_sample_index: int
    created_timestamp_ns: int
    updated_sample_index: int
    updated_timestamp_ns: int


@dataclass(frozen=True)
class DeletedOpiecInterval:
    run_id: str
    series_id: str
    interval_start_sample_index: int


def _as_nemo_scalar(value: object) -> NemoScalar:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    return json.dumps(value, sort_keys=True)


def _iter_metadata_entries(
    metadata: object,
    *,
    prefix: str = "",
) -> Iterator[tuple[str, NemoScalar]]:
    if isinstance(metadata, dict):
        if not metadata and prefix:
            yield prefix, "{}"
            return
        for key in sorted(metadata):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _iter_metadata_entries(metadata[key], prefix=child_prefix)
        return
    if isinstance(metadata, (list, tuple)):
        if not metadata and prefix:
            yield prefix, "[]"
            return
        for index, item in enumerate(metadata):
            child_prefix = f"{prefix}[{index}]" if prefix else f"[{index}]"
            yield from _iter_metadata_entries(item, prefix=child_prefix)
        return
    if prefix:
        yield prefix, _as_nemo_scalar(metadata)


def _nemo_fact(
    *,
    fact_id: str,
    source_table: str,
    predicate: str,
    arguments: Sequence[NemoScalar],
    stream_id: str | None = None,
    run_id: str | None = None,
    sample_index: int | None = None,
    timestamp_ns: int | None = None,
    sort_group: int,
) -> NemoFactRecord:
    return NemoFactRecord(
        fact_id=fact_id,
        source_table=source_table,
        predicate=predicate,
        arguments=tuple(arguments),
        stream_id=stream_id,
        run_id=run_id,
        sample_index=sample_index,
        timestamp_ns=timestamp_ns,
        sort_group=sort_group,
    )


def _stream_nemo_facts(stream: SampleStreamRecord) -> tuple[NemoFactRecord, ...]:
    facts = [
        _nemo_fact(
            fact_id=f"sample-stream:{stream.stream_id}",
            source_table="sample_streams",
            predicate="sample_stream",
            arguments=(stream.stream_id,),
            stream_id=stream.stream_id,
            sort_group=0,
        )
    ]
    for key_path, value in _iter_metadata_entries(stream.metadata):
        facts.append(
            _nemo_fact(
                fact_id=f"sample-stream-meta:{stream.stream_id}:{key_path}",
                source_table="sample_streams",
                predicate="sample_stream_metadata",
                arguments=(stream.stream_id, key_path, value),
                stream_id=stream.stream_id,
                sort_group=1,
            )
        )
    return tuple(facts)


def _run_nemo_facts(run: EvaluationRunRecord) -> tuple[NemoFactRecord, ...]:
    rules_path = run.rules_path if run.rules_path is not None else ""
    ruleset_yaml_base64 = base64.b64encode(
        run.ruleset_yaml.encode("utf-8")
    ).decode("ascii")
    facts = [
        _nemo_fact(
            fact_id=f"evaluation-run:{run.run_id}",
            source_table="evaluation_runs",
            predicate="evaluation_run",
            arguments=(
                run.run_id,
                run.stream_id,
                run.threshold_m,
                run.window_steps,
                run.history_limit,
                rules_path,
                run.ruleset_hash,
            ),
            stream_id=run.stream_id,
            run_id=run.run_id,
            sort_group=10,
        ),
        _nemo_fact(
            fact_id=f"evaluation-run-ruleset-base64:{run.run_id}",
            source_table="evaluation_runs",
            predicate="evaluation_run_ruleset_yaml_base64",
            arguments=(run.run_id, ruleset_yaml_base64),
            stream_id=run.stream_id,
            run_id=run.run_id,
            sort_group=11,
        ),
    ]
    if run.source_run_id is not None:
        facts.append(
            _nemo_fact(
                fact_id=f"evaluation-run-source:{run.run_id}",
                source_table="evaluation_runs",
                predicate="evaluation_run_source_run",
                arguments=(run.run_id, run.source_run_id),
                stream_id=run.stream_id,
                run_id=run.run_id,
                sort_group=12,
            )
        )
    for key_path, value in _iter_metadata_entries(run.metadata):
        facts.append(
            _nemo_fact(
                fact_id=f"evaluation-run-meta:{run.run_id}:{key_path}",
                source_table="evaluation_runs",
                predicate="evaluation_run_metadata",
                arguments=(run.run_id, key_path, value),
                stream_id=run.stream_id,
                run_id=run.run_id,
                sort_group=13,
            )
        )
    return tuple(facts)


def _sample_nemo_facts(sample: PersistedSample) -> tuple[NemoFactRecord, ...]:
    facts = [
        _nemo_fact(
            fact_id=f"monitor-sample:{sample.stream_id}:{sample.sample_index}",
            source_table="monitor_samples",
            predicate="monitor_sample",
            arguments=(sample.stream_id, sample.sample_index, sample.timestamp_ns),
            stream_id=sample.stream_id,
            sample_index=sample.sample_index,
            timestamp_ns=sample.timestamp_ns,
            sort_group=20,
        )
    ]
    for entity_name, position in (
        ("origin", sample.origin),
        ("drone1", sample.drone1),
        ("drone2", sample.drone2),
    ):
        facts.append(
            _nemo_fact(
                fact_id=f"monitor-sample-position:{sample.stream_id}:{sample.sample_index}:{entity_name}",
                source_table="monitor_samples",
                predicate="monitor_sample_position",
                arguments=(
                    sample.stream_id,
                    sample.sample_index,
                    sample.timestamp_ns,
                    entity_name,
                    position[0],
                    position[1],
                    position[2],
                ),
                stream_id=sample.stream_id,
                sample_index=sample.sample_index,
                timestamp_ns=sample.timestamp_ns,
                sort_group=21,
            )
        )
    return tuple(facts)


def _rule_belief_nemo_facts(belief: PersistedRuleBelief) -> tuple[NemoFactRecord, ...]:
    return (
        _nemo_fact(
            fact_id=f"stl-rule-evaluation:{belief.run_id}:{belief.sample_index}:{belief.name}",
            source_table="rule_evaluations",
            predicate="stl_rule_evaluation",
            arguments=(
                belief.run_id,
                belief.sample_index,
                belief.timestamp_ns,
                belief.name,
                belief.label,
                belief.threshold,
                belief.op,
                belief.temporal_op,
                belief.interval[0],
                belief.interval[1],
                belief.current_value,
                belief.instant_robustness,
                belief.window_robustness,
                belief.ok_now,
                belief.ok_window,
            ),
            run_id=belief.run_id,
            sample_index=belief.sample_index,
            timestamp_ns=belief.timestamp_ns,
            sort_group=30,
        ),
    )


def _group_belief_nemo_facts(belief: PersistedGroupBelief) -> tuple[NemoFactRecord, ...]:
    return (
        _nemo_fact(
            fact_id=f"stl-group-evaluation:{belief.run_id}:{belief.sample_index}:{belief.name}",
            source_table="group_evaluations",
            predicate="stl_group_evaluation",
            arguments=(
                belief.run_id,
                belief.sample_index,
                belief.timestamp_ns,
                belief.name,
                belief.rule_count,
                belief.window_robustness,
                belief.ok_now,
                belief.ok_window,
            ),
            run_id=belief.run_id,
            sample_index=belief.sample_index,
            timestamp_ns=belief.timestamp_ns,
            sort_group=40,
        ),
    )


def _opiec_point_nemo_facts(point: PersistedOpiecPoint) -> tuple[NemoFactRecord, ...]:
    facts = [
        _nemo_fact(
            fact_id=f"opiec-bridge-point:{point.run_id}:{point.sample_index}:{point.series_id}",
            source_table="opiec_bridge_points",
            predicate="opiec_bridge_point",
            arguments=(
                point.run_id,
                point.sample_index,
                point.timestamp_ns,
                point.source_kind,
                point.source_name,
                point.source_signal,
                point.series_id,
                point.fluent,
                point.value,
                point.robustness,
                point.probability,
                point.scale,
                point.midpoint,
                point.epsilon,
            ),
            run_id=point.run_id,
            sample_index=point.sample_index,
            timestamp_ns=point.timestamp_ns,
            sort_group=50,
        )
    ]
    for arg_index, argument in enumerate(point.arguments):
        facts.append(
            _nemo_fact(
                fact_id=f"opiec-bridge-point-arg:{point.run_id}:{point.sample_index}:{point.series_id}:{arg_index}",
                source_table="opiec_bridge_points",
                predicate="opiec_bridge_point_argument",
                arguments=(
                    point.run_id,
                    point.sample_index,
                    point.series_id,
                    arg_index,
                    argument,
                ),
                run_id=point.run_id,
                sample_index=point.sample_index,
                timestamp_ns=point.timestamp_ns,
                sort_group=51,
            )
        )
    return tuple(facts)


def _opiec_interval_nemo_facts(interval: PersistedOpiecInterval) -> tuple[NemoFactRecord, ...]:
    facts = [
        _nemo_fact(
            fact_id=f"opiec-interval-fact:{interval.run_id}:{interval.series_id}:{interval.interval_start_sample_index}",
            source_table="opiec_interval_facts",
            predicate="opiec_interval_fact",
            arguments=(
                interval.run_id,
                interval.source_kind,
                interval.source_name,
                interval.source_signal,
                interval.series_id,
                interval.fluent,
                interval.value,
                interval.interval_start_sample_index,
                interval.interval_end_sample_index_exclusive,
                interval.probability,
                interval.is_open,
                interval.created_sample_index,
                interval.created_timestamp_ns,
                interval.updated_sample_index,
                interval.updated_timestamp_ns,
            ),
            run_id=interval.run_id,
            sample_index=interval.updated_sample_index,
            timestamp_ns=interval.updated_timestamp_ns,
            sort_group=60,
        )
    ]
    for arg_index, argument in enumerate(interval.arguments):
        facts.append(
            _nemo_fact(
                fact_id=f"opiec-interval-arg:{interval.run_id}:{interval.series_id}:{interval.interval_start_sample_index}:{arg_index}",
                source_table="opiec_interval_facts",
                predicate="opiec_interval_argument",
                arguments=(
                    interval.run_id,
                    interval.series_id,
                    interval.interval_start_sample_index,
                    arg_index,
                    argument,
                ),
                run_id=interval.run_id,
                sample_index=interval.updated_sample_index,
                timestamp_ns=interval.updated_timestamp_ns,
                sort_group=61,
            )
        )
    return tuple(facts)


def _deleted_interval_nemo_fact_ids(interval: DeletedOpiecInterval) -> tuple[str, ...]:
    prefix = (
        f"opiec-interval-arg:{interval.run_id}:{interval.series_id}:{interval.interval_start_sample_index}:"
    )
    return (
        f"opiec-interval-fact:{interval.run_id}:{interval.series_id}:{interval.interval_start_sample_index}",
        prefix,
    )


class MonitorPersistenceBackend(Protocol):
    def ensure_schema(self) -> None:
        ...

    def upsert_stream(self, stream: SampleStreamRecord) -> None:
        ...

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        ...

    def write_batch(
        self,
        samples: Sequence[PersistedSample],
        rule_beliefs: Sequence[PersistedRuleBelief],
        group_beliefs: Sequence[PersistedGroupBelief],
        opiec_points: Sequence[PersistedOpiecPoint],
        opiec_intervals: Sequence[PersistedOpiecInterval],
        deleted_opiec_intervals: Sequence[DeletedOpiecInterval],
    ) -> None:
        ...

    def get_latest_belief(
        self,
        run_id: str,
        name: str,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        ...

    def get_belief_at(
        self,
        run_id: str,
        name: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        ...

    def get_belief_series(
        self,
        run_id: str,
        name: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedRuleBelief | PersistedGroupBelief, ...]:
        ...

    def get_sample_at(
        self,
        stream_id: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedSample]:
        ...

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedSample, ...]:
        ...

    def get_latest_opiec_point(
        self,
        run_id: str,
        series_id: str,
    ) -> Optional[PersistedOpiecPoint]:
        ...

    def get_opiec_point_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecPoint, ...]:
        ...

    def get_latest_opiec_intervals(
        self,
        run_id: str,
        series_id: str,
    ) -> tuple[PersistedOpiecInterval, ...]:
        ...

    def get_opiec_interval_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecInterval, ...]:
        ...

    def iter_samples(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
        batch_size: int = 1000,
    ) -> Iterable[PersistedSample]:
        ...

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[NemoFactRecord, ...]:
        ...


class MonitorPersistence(Protocol):
    def register_stream(self, stream: SampleStreamRecord) -> None:
        ...

    def register_run(self, run: EvaluationRunRecord) -> None:
        ...

    def record_sample(self, sample: PersistedSample) -> None:
        ...

    def record_evaluations(
        self,
        rule_beliefs: Sequence[PersistedRuleBelief],
        group_beliefs: Sequence[PersistedGroupBelief],
    ) -> None:
        ...

    def record_opiec_points(
        self,
        points: Sequence[PersistedOpiecPoint],
    ) -> None:
        ...

    def record_opiec_intervals(
        self,
        intervals: Sequence[PersistedOpiecInterval],
    ) -> None:
        ...

    def delete_opiec_intervals(
        self,
        intervals: Sequence[DeletedOpiecInterval],
    ) -> None:
        ...

    def get_latest_belief(
        self,
        run_id: str,
        name: str,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        ...

    def get_belief_at(
        self,
        run_id: str,
        name: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        ...

    def get_belief_series(
        self,
        run_id: str,
        name: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedRuleBelief | PersistedGroupBelief, ...]:
        ...

    def get_sample_at(
        self,
        stream_id: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedSample]:
        ...

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedSample, ...]:
        ...

    def get_latest_opiec_point(
        self,
        run_id: str,
        series_id: str,
    ) -> Optional[PersistedOpiecPoint]:
        ...

    def get_opiec_point_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecPoint, ...]:
        ...

    def get_latest_opiec_intervals(
        self,
        run_id: str,
        series_id: str,
    ) -> tuple[PersistedOpiecInterval, ...]:
        ...

    def get_opiec_interval_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecInterval, ...]:
        ...

    def iter_samples(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
        batch_size: int = 1000,
    ) -> Iterable[PersistedSample]:
        ...

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[NemoFactRecord, ...]:
        ...

    def flush(self) -> None:
        ...

    def close(self) -> None:
        ...


@dataclass(frozen=True)
class _FlushRequest:
    done: threading.Event


@dataclass(frozen=True)
class _CloseRequest:
    done: threading.Event


class AsyncMonitorPersistence:
    def __init__(
        self,
        backend: MonitorPersistenceBackend,
        *,
        batch_size: int = 256,
        flush_interval_sec: float = 0.1,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        if flush_interval_sec <= 0.0:
            raise ValueError("flush_interval_sec must be greater than 0.0")

        self.backend = backend
        self.batch_size = batch_size
        self.flush_interval_sec = flush_interval_sec

        self._queue: Queue[
            PersistedSample
            | PersistedRuleBelief
            | PersistedGroupBelief
            | PersistedOpiecPoint
            | PersistedOpiecInterval
            | DeletedOpiecInterval
            | _FlushRequest
            | _CloseRequest
        ] = Queue()
        self._worker_error: Optional[BaseException] = None
        self._worker_error_lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(
            target=self._run,
            name="stl-persistence-writer",
            daemon=True,
        )
        self._worker.start()

    @classmethod
    def from_postgres(
        cls,
        dsn: str,
        *,
        schema_path: str | Path = SCHEMA_PATH,
        batch_size: int = 256,
        flush_interval_sec: float = 0.1,
    ) -> AsyncMonitorPersistence:
        backend = PostgresMonitorBackend(dsn=dsn, schema_path=schema_path)
        return cls(
            backend,
            batch_size=batch_size,
            flush_interval_sec=flush_interval_sec,
        )

    def register_stream(self, stream: SampleStreamRecord) -> None:
        self._raise_if_failed()
        self.backend.upsert_stream(stream)

    def register_run(self, run: EvaluationRunRecord) -> None:
        self._raise_if_failed()
        self.backend.upsert_run(run)

    def record_sample(self, sample: PersistedSample) -> None:
        self._raise_if_failed()
        self._queue.put(sample)

    def record_evaluations(
        self,
        rule_beliefs: Sequence[PersistedRuleBelief],
        group_beliefs: Sequence[PersistedGroupBelief],
    ) -> None:
        self._raise_if_failed()
        for rule_belief in rule_beliefs:
            self._queue.put(rule_belief)
        for group_belief in group_beliefs:
            self._queue.put(group_belief)

    def record_opiec_points(
        self,
        points: Sequence[PersistedOpiecPoint],
    ) -> None:
        self._raise_if_failed()
        for point in points:
            self._queue.put(point)

    def record_opiec_intervals(
        self,
        intervals: Sequence[PersistedOpiecInterval],
    ) -> None:
        self._raise_if_failed()
        for interval in intervals:
            self._queue.put(interval)

    def delete_opiec_intervals(
        self,
        intervals: Sequence[DeletedOpiecInterval],
    ) -> None:
        self._raise_if_failed()
        for interval in intervals:
            self._queue.put(interval)

    def get_latest_belief(
        self,
        run_id: str,
        name: str,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        self.flush()
        return self.backend.get_latest_belief(run_id, name)

    def get_belief_at(
        self,
        run_id: str,
        name: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        self.flush()
        return self.backend.get_belief_at(
            run_id,
            name,
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )

    def get_belief_series(
        self,
        run_id: str,
        name: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedRuleBelief | PersistedGroupBelief, ...]:
        self.flush()
        return self.backend.get_belief_series(
            run_id,
            name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_sample_at(
        self,
        stream_id: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedSample]:
        self.flush()
        return self.backend.get_sample_at(
            stream_id,
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedSample, ...]:
        self.flush()
        return self.backend.get_sample_series(
            stream_id,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_latest_opiec_point(
        self,
        run_id: str,
        series_id: str,
    ) -> Optional[PersistedOpiecPoint]:
        self.flush()
        return self.backend.get_latest_opiec_point(run_id, series_id)

    def get_opiec_point_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecPoint, ...]:
        self.flush()
        return self.backend.get_opiec_point_series(
            run_id,
            series_id=series_id,
            source_name=source_name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_latest_opiec_intervals(
        self,
        run_id: str,
        series_id: str,
    ) -> tuple[PersistedOpiecInterval, ...]:
        self.flush()
        return self.backend.get_latest_opiec_intervals(run_id, series_id)

    def get_opiec_interval_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecInterval, ...]:
        self.flush()
        return self.backend.get_opiec_interval_series(
            run_id,
            series_id=series_id,
            source_name=source_name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def iter_samples(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
        batch_size: int = 1000,
    ) -> Iterable[PersistedSample]:
        self.flush()
        return self.backend.iter_samples(
            stream_id,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
            batch_size=batch_size,
        )

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[NemoFactRecord, ...]:
        self.flush()
        return self.backend.get_nemo_facts(stream_id=stream_id, run_id=run_id)

    def flush(self) -> None:
        if self._closed:
            self._raise_if_failed()
            return
        done = threading.Event()
        self._queue.put(_FlushRequest(done=done))
        while not done.wait(timeout=0.1):
            self._raise_if_failed()
            if not self._worker.is_alive():
                break
        self._raise_if_failed()

    def close(self) -> None:
        if self._closed:
            self._raise_if_failed()
            return
        done = threading.Event()
        self._queue.put(_CloseRequest(done=done))
        while not done.wait(timeout=0.1):
            self._raise_if_failed()
            if not self._worker.is_alive():
                break
        self._worker.join(timeout=1.0)
        self._closed = True
        self._raise_if_failed()

    def _raise_if_failed(self) -> None:
        with self._worker_error_lock:
            if self._worker_error is not None:
                raise RuntimeError("Persistence worker failed") from self._worker_error

    def _set_worker_error(self, exc: BaseException) -> None:
        with self._worker_error_lock:
            if self._worker_error is None:
                self._worker_error = exc

    def _run(self) -> None:
        samples: list[PersistedSample] = []
        rule_beliefs: list[PersistedRuleBelief] = []
        group_beliefs: list[PersistedGroupBelief] = []
        opiec_points: list[PersistedOpiecPoint] = []
        opiec_intervals: list[PersistedOpiecInterval] = []
        deleted_opiec_intervals: list[DeletedOpiecInterval] = []
        try:
            next_flush_at = time.monotonic() + self.flush_interval_sec
            while True:
                timeout = max(0.0, next_flush_at - time.monotonic())
                try:
                    message = self._queue.get(timeout=timeout)
                except Empty:
                    self._flush_batches(
                        samples,
                        rule_beliefs,
                        group_beliefs,
                        opiec_points,
                        opiec_intervals,
                        deleted_opiec_intervals,
                    )
                    next_flush_at = time.monotonic() + self.flush_interval_sec
                    continue

                if isinstance(message, PersistedSample):
                    samples.append(message)
                elif isinstance(message, PersistedRuleBelief):
                    rule_beliefs.append(message)
                elif isinstance(message, PersistedGroupBelief):
                    group_beliefs.append(message)
                elif isinstance(message, PersistedOpiecPoint):
                    opiec_points.append(message)
                elif isinstance(message, PersistedOpiecInterval):
                    opiec_intervals.append(message)
                elif isinstance(message, DeletedOpiecInterval):
                    deleted_opiec_intervals.append(message)
                elif isinstance(message, _FlushRequest):
                    try:
                        self._flush_batches(
                            samples,
                            rule_beliefs,
                            group_beliefs,
                            opiec_points,
                            opiec_intervals,
                            deleted_opiec_intervals,
                        )
                    finally:
                        message.done.set()
                    next_flush_at = time.monotonic() + self.flush_interval_sec
                    continue
                elif isinstance(message, _CloseRequest):
                    try:
                        self._flush_batches(
                            samples,
                            rule_beliefs,
                            group_beliefs,
                            opiec_points,
                            opiec_intervals,
                            deleted_opiec_intervals,
                        )
                    finally:
                        message.done.set()
                    return

                if (
                    len(samples)
                    + len(rule_beliefs)
                    + len(group_beliefs)
                    + len(opiec_points)
                    + len(opiec_intervals)
                    + len(deleted_opiec_intervals)
                    >= self.batch_size
                ):
                    self._flush_batches(
                        samples,
                        rule_beliefs,
                        group_beliefs,
                        opiec_points,
                        opiec_intervals,
                        deleted_opiec_intervals,
                    )
                    next_flush_at = time.monotonic() + self.flush_interval_sec
        except BaseException as exc:  # pragma: no cover - hard to trigger deterministically
            self._set_worker_error(exc)

    def _flush_batches(
        self,
        samples: list[PersistedSample],
        rule_beliefs: list[PersistedRuleBelief],
        group_beliefs: list[PersistedGroupBelief],
        opiec_points: list[PersistedOpiecPoint],
        opiec_intervals: list[PersistedOpiecInterval],
        deleted_opiec_intervals: list[DeletedOpiecInterval],
    ) -> None:
        if (
            not samples
            and not rule_beliefs
            and not group_beliefs
            and not opiec_points
            and not opiec_intervals
            and not deleted_opiec_intervals
        ):
            return
        self.backend.write_batch(
            samples,
            rule_beliefs,
            group_beliefs,
            opiec_points,
            opiec_intervals,
            deleted_opiec_intervals,
        )
        samples.clear()
        rule_beliefs.clear()
        group_beliefs.clear()
        opiec_points.clear()
        opiec_intervals.clear()
        deleted_opiec_intervals.clear()


class PostgresMonitorBackend:
    def __init__(
        self,
        *,
        dsn: str,
        schema_path: str | Path = SCHEMA_PATH,
    ):
        if psycopg is None:
            raise ImportError(
                "psycopg is required for Postgres persistence. "
                "Install `psycopg[binary]` in the active environment."
            )
        self.dsn = dsn
        self.schema_path = Path(schema_path)
        self.ensure_schema()

    def ensure_schema(self) -> None:
        schema_sql = self.schema_path.read_text(encoding="utf-8")
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(schema_sql)
            conn.commit()

    def upsert_stream(self, stream: SampleStreamRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    insert into sample_streams (stream_id, metadata)
                    values (%s, %s::jsonb)
                    on conflict (stream_id) do update
                    set metadata = excluded.metadata
                    """,
                    (stream.stream_id, json.dumps(stream.metadata)),
                )
                self._upsert_nemo_facts(cursor, _stream_nemo_facts(stream))
            conn.commit()

    def upsert_run(self, run: EvaluationRunRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    insert into evaluation_runs (
                        run_id,
                        stream_id,
                        threshold_m,
                        window_steps,
                        history_limit,
                        rules_path,
                        ruleset_hash,
                        ruleset_yaml,
                        source_run_id,
                        metadata
                    )
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    on conflict (run_id) do update
                    set stream_id = excluded.stream_id,
                        threshold_m = excluded.threshold_m,
                        window_steps = excluded.window_steps,
                        history_limit = excluded.history_limit,
                        rules_path = excluded.rules_path,
                        ruleset_hash = excluded.ruleset_hash,
                        ruleset_yaml = excluded.ruleset_yaml,
                        source_run_id = excluded.source_run_id,
                        metadata = excluded.metadata
                    """,
                    (
                        run.run_id,
                        run.stream_id,
                        run.threshold_m,
                        run.window_steps,
                        run.history_limit,
                        run.rules_path,
                        run.ruleset_hash,
                        run.ruleset_yaml,
                        run.source_run_id,
                        json.dumps(run.metadata),
                    ),
                )
                self._upsert_nemo_facts(cursor, _run_nemo_facts(run))
                cursor.execute(
                    """
                    delete from nemo_facts
                    where fact_id = %s
                    """,
                    (f"evaluation-run-ruleset:{run.run_id}",),
                )
            conn.commit()

    def write_batch(
        self,
        samples: Sequence[PersistedSample],
        rule_beliefs: Sequence[PersistedRuleBelief],
        group_beliefs: Sequence[PersistedGroupBelief],
        opiec_points: Sequence[PersistedOpiecPoint],
        opiec_intervals: Sequence[PersistedOpiecInterval],
        deleted_opiec_intervals: Sequence[DeletedOpiecInterval],
    ) -> None:
        with self._connect() as conn:
            with conn.cursor() as cursor:
                if samples:
                    cursor.executemany(
                        """
                        insert into monitor_samples (
                            stream_id,
                            sample_index,
                            timestamp_ns,
                            origin_x,
                            origin_y,
                            origin_z,
                            drone1_x,
                            drone1_y,
                            drone1_z,
                            drone2_x,
                            drone2_y,
                            drone2_z
                        )
                        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        on conflict (stream_id, sample_index) do update
                        set timestamp_ns = excluded.timestamp_ns,
                            origin_x = excluded.origin_x,
                            origin_y = excluded.origin_y,
                            origin_z = excluded.origin_z,
                            drone1_x = excluded.drone1_x,
                            drone1_y = excluded.drone1_y,
                            drone1_z = excluded.drone1_z,
                            drone2_x = excluded.drone2_x,
                            drone2_y = excluded.drone2_y,
                            drone2_z = excluded.drone2_z
                        """,
                        [
                            (
                                sample.stream_id,
                                sample.sample_index,
                                sample.timestamp_ns,
                                sample.origin[0],
                                sample.origin[1],
                                sample.origin[2],
                                sample.drone1[0],
                                sample.drone1[1],
                                sample.drone1[2],
                                sample.drone2[0],
                                sample.drone2[1],
                                sample.drone2[2],
                            )
                            for sample in samples
                        ],
                    )

                if rule_beliefs:
                    cursor.executemany(
                        """
                        insert into rule_evaluations (
                            run_id,
                            sample_index,
                            timestamp_ns,
                            name,
                            label,
                            threshold,
                            op,
                            temporal_op,
                            interval_start,
                            interval_end,
                            current_value,
                            instant_robustness,
                            window_robustness,
                            ok_now,
                            ok_window
                        )
                        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        on conflict (run_id, sample_index, name) do update
                        set timestamp_ns = excluded.timestamp_ns,
                            label = excluded.label,
                            threshold = excluded.threshold,
                            op = excluded.op,
                            temporal_op = excluded.temporal_op,
                            interval_start = excluded.interval_start,
                            interval_end = excluded.interval_end,
                            current_value = excluded.current_value,
                            instant_robustness = excluded.instant_robustness,
                            window_robustness = excluded.window_robustness,
                            ok_now = excluded.ok_now,
                            ok_window = excluded.ok_window
                        """,
                        [
                            (
                                belief.run_id,
                                belief.sample_index,
                                belief.timestamp_ns,
                                belief.name,
                                belief.label,
                                belief.threshold,
                                belief.op,
                                belief.temporal_op,
                                belief.interval[0],
                                belief.interval[1],
                                belief.current_value,
                                belief.instant_robustness,
                                belief.window_robustness,
                                belief.ok_now,
                                belief.ok_window,
                            )
                            for belief in rule_beliefs
                        ],
                    )

                if group_beliefs:
                    cursor.executemany(
                        """
                        insert into group_evaluations (
                            run_id,
                            sample_index,
                            timestamp_ns,
                            name,
                            rule_count,
                            window_robustness,
                            ok_now,
                            ok_window
                        )
                        values (%s, %s, %s, %s, %s, %s, %s, %s)
                        on conflict (run_id, sample_index, name) do update
                        set timestamp_ns = excluded.timestamp_ns,
                            rule_count = excluded.rule_count,
                            window_robustness = excluded.window_robustness,
                            ok_now = excluded.ok_now,
                            ok_window = excluded.ok_window
                        """,
                        [
                            (
                                belief.run_id,
                                belief.sample_index,
                                belief.timestamp_ns,
                                belief.name,
                                belief.rule_count,
                                belief.window_robustness,
                                belief.ok_now,
                                belief.ok_window,
                            )
                            for belief in group_beliefs
                        ],
                    )

                if opiec_points:
                    cursor.executemany(
                        """
                        insert into opiec_bridge_points (
                            run_id,
                            sample_index,
                            timestamp_ns,
                            source_kind,
                            source_name,
                            source_signal,
                            series_id,
                            fluent,
                            arguments,
                            value,
                            robustness,
                            probability,
                            scale,
                            midpoint,
                            epsilon
                        )
                        values (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
                        on conflict (run_id, sample_index, series_id) do update
                        set timestamp_ns = excluded.timestamp_ns,
                            source_kind = excluded.source_kind,
                            source_name = excluded.source_name,
                            source_signal = excluded.source_signal,
                            fluent = excluded.fluent,
                            arguments = excluded.arguments,
                            value = excluded.value,
                            robustness = excluded.robustness,
                            probability = excluded.probability,
                            scale = excluded.scale,
                            midpoint = excluded.midpoint,
                            epsilon = excluded.epsilon
                        """,
                        [
                            (
                                point.run_id,
                                point.sample_index,
                                point.timestamp_ns,
                                point.source_kind,
                                point.source_name,
                                point.source_signal,
                                point.series_id,
                                point.fluent,
                                json.dumps(point.arguments),
                                point.value,
                                point.robustness,
                                point.probability,
                                point.scale,
                                point.midpoint,
                                point.epsilon,
                            )
                            for point in opiec_points
                        ],
                    )

                if opiec_intervals:
                    cursor.executemany(
                        """
                        insert into opiec_interval_facts (
                            run_id,
                            source_kind,
                            source_name,
                            source_signal,
                            series_id,
                            fluent,
                            arguments,
                            value,
                            interval_start_sample_index,
                            interval_end_sample_index_exclusive,
                            probability,
                            is_open,
                            created_sample_index,
                            created_timestamp_ns,
                            updated_sample_index,
                            updated_timestamp_ns
                        )
                        values (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        on conflict (run_id, series_id, interval_start_sample_index) do update
                        set source_kind = excluded.source_kind,
                            source_name = excluded.source_name,
                            source_signal = excluded.source_signal,
                            fluent = excluded.fluent,
                            arguments = excluded.arguments,
                            value = excluded.value,
                            interval_end_sample_index_exclusive = excluded.interval_end_sample_index_exclusive,
                            probability = excluded.probability,
                            is_open = excluded.is_open,
                            updated_sample_index = excluded.updated_sample_index,
                            updated_timestamp_ns = excluded.updated_timestamp_ns
                        """,
                        [
                            (
                                interval.run_id,
                                interval.source_kind,
                                interval.source_name,
                                interval.source_signal,
                                interval.series_id,
                                interval.fluent,
                                json.dumps(interval.arguments),
                                interval.value,
                                interval.interval_start_sample_index,
                                interval.interval_end_sample_index_exclusive,
                                interval.probability,
                                interval.is_open,
                                interval.created_sample_index,
                                interval.created_timestamp_ns,
                                interval.updated_sample_index,
                                interval.updated_timestamp_ns,
                            )
                            for interval in opiec_intervals
                        ],
                    )
                if deleted_opiec_intervals:
                    cursor.executemany(
                        """
                        delete from opiec_interval_facts
                        where run_id = %s
                          and series_id = %s
                          and interval_start_sample_index = %s
                        """,
                        [
                            (
                                interval.run_id,
                                interval.series_id,
                                interval.interval_start_sample_index,
                            )
                            for interval in deleted_opiec_intervals
                        ],
                    )
                nemo_facts = [
                    *(
                        fact
                        for sample in samples
                        for fact in _sample_nemo_facts(sample)
                    ),
                    *(
                        fact
                        for belief in rule_beliefs
                        for fact in _rule_belief_nemo_facts(belief)
                    ),
                    *(
                        fact
                        for belief in group_beliefs
                        for fact in _group_belief_nemo_facts(belief)
                    ),
                    *(
                        fact
                        for point in opiec_points
                        for fact in _opiec_point_nemo_facts(point)
                    ),
                    *(
                        fact
                        for interval in opiec_intervals
                        for fact in _opiec_interval_nemo_facts(interval)
                    ),
                ]
                if nemo_facts:
                    self._upsert_nemo_facts(cursor, nemo_facts)
                for interval in deleted_opiec_intervals:
                    main_fact_id, arg_prefix = _deleted_interval_nemo_fact_ids(interval)
                    cursor.execute(
                        """
                        delete from nemo_facts
                        where fact_id = %s or fact_id like %s
                        """,
                        (main_fact_id, f"{arg_prefix}%"),
                    )
            conn.commit()

    def get_latest_belief(
        self,
        run_id: str,
        name: str,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        rule_belief = self.get_belief_at(run_id, name, sample_index=2**63 - 1)
        if rule_belief is not None:
            return rule_belief
        return self._fetch_group_belief(
            run_id,
            name,
            where_clause="",
            params=(),
            single=True,
        )

    def get_belief_at(
        self,
        run_id: str,
        name: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedRuleBelief | PersistedGroupBelief]:
        where_clause, params = self._single_bound_where_clause(
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )
        rule_belief = self._fetch_rule_belief(
            run_id,
            name,
            where_clause=where_clause,
            params=params,
            single=True,
        )
        if rule_belief is not None:
            return rule_belief
        return self._fetch_group_belief(
            run_id,
            name,
            where_clause=where_clause,
            params=params,
            single=True,
        )

    def get_belief_series(
        self,
        run_id: str,
        name: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedRuleBelief | PersistedGroupBelief, ...]:
        where_clause, params = self._range_where_clause(
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        rule_beliefs = self._fetch_rule_belief(
            run_id,
            name,
            where_clause=where_clause,
            params=params,
            single=False,
        )
        if rule_beliefs:
            return rule_beliefs
        return self._fetch_group_belief(
            run_id,
            name,
            where_clause=where_clause,
            params=params,
            single=False,
        )

    def get_sample_at(
        self,
        stream_id: str,
        *,
        timestamp_ns: Optional[int] = None,
        sample_index: Optional[int] = None,
    ) -> Optional[PersistedSample]:
        where_clause, params = self._single_bound_where_clause(
            timestamp_ns=timestamp_ns,
            sample_index=sample_index,
        )
        query = """
            select
                stream_id,
                sample_index,
                timestamp_ns,
                origin_x,
                origin_y,
                origin_z,
                drone1_x,
                drone1_y,
                drone1_z,
                drone2_x,
                drone2_y,
                drone2_z
            from monitor_samples
            where stream_id = %s
        """
        if where_clause:
            query += f" and {where_clause}"
        query += " order by sample_index desc limit 1"

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (stream_id, *params))
                row = cursor.fetchone()
        if row is None:
            return None
        return self._sample_from_row(row)

    def get_sample_series(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedSample, ...]:
        return tuple(
            self.iter_samples(
                stream_id,
                start_time_ns=start_time_ns,
                end_time_ns=end_time_ns,
                start_sample_index=start_sample_index,
                end_sample_index=end_sample_index,
            )
        )

    def get_latest_opiec_point(
        self,
        run_id: str,
        series_id: str,
    ) -> Optional[PersistedOpiecPoint]:
        points = self._fetch_opiec_points(
            run_id,
            series_id=series_id,
            source_name=None,
            where_clause="",
            params=(),
            single=True,
        )
        if points is None:
            return None
        return points

    def get_opiec_point_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecPoint, ...]:
        where_clause, params = self._range_where_clause(
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        points = self._fetch_opiec_points(
            run_id,
            series_id=series_id,
            source_name=source_name,
            where_clause=where_clause,
            params=params,
            single=False,
        )
        return points

    def get_latest_opiec_intervals(
        self,
        run_id: str,
        series_id: str,
    ) -> tuple[PersistedOpiecInterval, ...]:
        return self._fetch_opiec_intervals(
            run_id,
            series_id=series_id,
            source_name=None,
            where_clause="",
            params=(),
        )

    def get_opiec_interval_series(
        self,
        run_id: str,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecInterval, ...]:
        where_clause, params = self._interval_fact_where_clause(
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        intervals = self._fetch_opiec_intervals(
            run_id,
            series_id=series_id,
            source_name=source_name,
            where_clause=where_clause,
            params=params,
        )
        return intervals

    def iter_samples(
        self,
        stream_id: str,
        *,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
        batch_size: int = 1000,
    ) -> Iterator[PersistedSample]:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        where_clause, params = self._range_where_clause(
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        query = """
            select
                stream_id,
                sample_index,
                timestamp_ns,
                origin_x,
                origin_y,
                origin_z,
                drone1_x,
                drone1_y,
                drone1_z,
                drone2_x,
                drone2_y,
                drone2_z
            from monitor_samples
            where stream_id = %s
        """
        if where_clause:
            query += f" and {where_clause}"
        query += " order by sample_index asc"

        conn = self._connect()
        try:
            cursor = conn.cursor()
            cursor.execute(query, (stream_id, *params))
            while True:
                rows = cursor.fetchmany(batch_size)
                if not rows:
                    break
                for row in rows:
                    yield self._sample_from_row(row)
        finally:
            conn.close()

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[NemoFactRecord, ...]:
        query = """
            select
                fact_id,
                source_table,
                predicate,
                arguments,
                stream_id,
                run_id,
                sample_index,
                timestamp_ns,
                sort_group
            from nemo_facts
        """
        query_params: list[object] = []
        clauses: list[str] = []
        if stream_id is not None:
            clauses.append("stream_id = %s")
            query_params.append(stream_id)
        if run_id is not None:
            clauses.append("run_id = %s")
            query_params.append(run_id)
        if clauses:
            query += " where " + " or ".join(clauses)
        query += " order by coalesce(sample_index, -1) asc, sort_group asc, fact_id asc"

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, tuple(query_params))
                rows = cursor.fetchall()
        return tuple(self._nemo_fact_from_row(row) for row in rows)

    @staticmethod
    def _upsert_nemo_facts(
        cursor,
        facts: Sequence[NemoFactRecord],
    ) -> None:
        if not facts:
            return
        cursor.executemany(
            """
            insert into nemo_facts (
                fact_id,
                source_table,
                predicate,
                arguments,
                fact_text,
                stream_id,
                run_id,
                sample_index,
                timestamp_ns,
                sort_group
            )
            values (%s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
            on conflict (fact_id) do update
            set source_table = excluded.source_table,
                predicate = excluded.predicate,
                arguments = excluded.arguments,
                fact_text = excluded.fact_text,
                stream_id = excluded.stream_id,
                run_id = excluded.run_id,
                sample_index = excluded.sample_index,
                timestamp_ns = excluded.timestamp_ns,
                sort_group = excluded.sort_group
            """,
            [
                (
                    fact.fact_id,
                    fact.source_table,
                    fact.predicate,
                    json.dumps(fact.arguments),
                    fact.fact_text,
                    fact.stream_id,
                    fact.run_id,
                    fact.sample_index,
                    fact.timestamp_ns,
                    fact.sort_group,
                )
                for fact in facts
            ],
        )

    def _fetch_rule_belief(
        self,
        run_id: str,
        name: str,
        *,
        where_clause: str,
        params: Sequence[object],
        single: bool,
    ) -> Optional[PersistedRuleBelief] | tuple[PersistedRuleBelief, ...]:
        query = """
            select
                run_id,
                sample_index,
                timestamp_ns,
                name,
                label,
                threshold,
                op,
                temporal_op,
                interval_start,
                interval_end,
                current_value,
                instant_robustness,
                window_robustness,
                ok_now,
                ok_window
            from rule_evaluations
            where run_id = %s and name = %s
        """
        if where_clause:
            query += f" and {where_clause}"
        query += " order by sample_index desc" if single else " order by sample_index asc"
        if single:
            query += " limit 1"

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (run_id, name, *params))
                if single:
                    row = cursor.fetchone()
                    return None if row is None else self._rule_belief_from_row(row)
                rows = cursor.fetchall()
        return tuple(self._rule_belief_from_row(row) for row in rows)

    def _fetch_group_belief(
        self,
        run_id: str,
        name: str,
        *,
        where_clause: str,
        params: Sequence[object],
        single: bool,
    ) -> Optional[PersistedGroupBelief] | tuple[PersistedGroupBelief, ...]:
        query = """
            select
                run_id,
                sample_index,
                timestamp_ns,
                name,
                rule_count,
                window_robustness,
                ok_now,
                ok_window
            from group_evaluations
            where run_id = %s and name = %s
        """
        if where_clause:
            query += f" and {where_clause}"
        query += " order by sample_index desc" if single else " order by sample_index asc"
        if single:
            query += " limit 1"

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, (run_id, name, *params))
                if single:
                    row = cursor.fetchone()
                    return None if row is None else self._group_belief_from_row(row)
                rows = cursor.fetchall()
        return tuple(self._group_belief_from_row(row) for row in rows)

    def _fetch_opiec_points(
        self,
        run_id: str,
        *,
        series_id: Optional[str],
        source_name: Optional[str],
        where_clause: str,
        params: Sequence[object],
        single: bool,
    ) -> Optional[PersistedOpiecPoint] | tuple[PersistedOpiecPoint, ...]:
        query = """
            select
                run_id,
                sample_index,
                timestamp_ns,
                source_kind,
                source_name,
                source_signal,
                series_id,
                fluent,
                arguments,
                value,
                robustness,
                probability,
                scale,
                midpoint,
                epsilon
            from opiec_bridge_points
            where run_id = %s
        """
        query_params: list[object] = [run_id]
        if series_id is not None:
            query += " and series_id = %s"
            query_params.append(series_id)
        if source_name is not None:
            query += " and source_name = %s"
            query_params.append(source_name)
        if where_clause:
            query += f" and {where_clause}"
            query_params.extend(params)
        query += " order by sample_index desc, series_id asc" if single else " order by sample_index asc, series_id asc"
        if single:
            query += " limit 1"

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, tuple(query_params))
                if single:
                    row = cursor.fetchone()
                    return None if row is None else self._opiec_point_from_row(row)
                rows = cursor.fetchall()
        return tuple(self._opiec_point_from_row(row) for row in rows)

    def _fetch_opiec_intervals(
        self,
        run_id: str,
        *,
        series_id: Optional[str],
        source_name: Optional[str],
        where_clause: str,
        params: Sequence[object],
    ) -> tuple[PersistedOpiecInterval, ...]:
        query = """
            select
                run_id,
                source_kind,
                source_name,
                source_signal,
                series_id,
                fluent,
                arguments,
                value,
                interval_start_sample_index,
                interval_end_sample_index_exclusive,
                probability,
                is_open,
                created_sample_index,
                created_timestamp_ns,
                updated_sample_index,
                updated_timestamp_ns
            from opiec_interval_facts
            where run_id = %s
        """
        query_params: list[object] = [run_id]
        if series_id is not None:
            query += " and series_id = %s"
            query_params.append(series_id)
        if source_name is not None:
            query += " and source_name = %s"
            query_params.append(source_name)
        if where_clause:
            query += f" and {where_clause}"
            query_params.extend(params)
        query += (
            " order by series_id asc, interval_start_sample_index asc"
        )

        with self._connect() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, tuple(query_params))
                rows = cursor.fetchall()
        return tuple(self._opiec_interval_from_row(row) for row in rows)

    @staticmethod
    def _single_bound_where_clause(
        *,
        timestamp_ns: Optional[int],
        sample_index: Optional[int],
    ) -> tuple[str, tuple[object, ...]]:
        clauses = []
        params: list[object] = []
        if timestamp_ns is not None:
            clauses.append("timestamp_ns <= %s")
            params.append(timestamp_ns)
        if sample_index is not None:
            clauses.append("sample_index <= %s")
            params.append(sample_index)
        return " and ".join(clauses), tuple(params)

    @staticmethod
    def _range_where_clause(
        *,
        start_time_ns: Optional[int],
        end_time_ns: Optional[int],
        start_sample_index: Optional[int],
        end_sample_index: Optional[int],
    ) -> tuple[str, tuple[object, ...]]:
        clauses = []
        params: list[object] = []
        if start_time_ns is not None:
            clauses.append("timestamp_ns >= %s")
            params.append(start_time_ns)
        if end_time_ns is not None:
            clauses.append("timestamp_ns <= %s")
            params.append(end_time_ns)
        if start_sample_index is not None:
            clauses.append("sample_index >= %s")
            params.append(start_sample_index)
        if end_sample_index is not None:
            clauses.append("sample_index <= %s")
            params.append(end_sample_index)
        return " and ".join(clauses), tuple(params)

    @staticmethod
    def _interval_fact_where_clause(
        *,
        start_time_ns: Optional[int],
        end_time_ns: Optional[int],
        start_sample_index: Optional[int],
        end_sample_index: Optional[int],
    ) -> tuple[str, tuple[object, ...]]:
        clauses = []
        params: list[object] = []
        if start_time_ns is not None:
            clauses.append("updated_timestamp_ns >= %s")
            params.append(start_time_ns)
        if end_time_ns is not None:
            clauses.append("created_timestamp_ns <= %s")
            params.append(end_time_ns)
        if start_sample_index is not None:
            clauses.append("interval_end_sample_index_exclusive > %s")
            params.append(start_sample_index)
        if end_sample_index is not None:
            clauses.append("interval_start_sample_index <= %s")
            params.append(end_sample_index)
        return " and ".join(clauses), tuple(params)

    @staticmethod
    def _sample_from_row(row: Sequence[object]) -> PersistedSample:
        return PersistedSample(
            stream_id=str(row[0]),
            sample_index=int(row[1]),
            timestamp_ns=int(row[2]),
            origin=(float(row[3]), float(row[4]), float(row[5])),
            drone1=(float(row[6]), float(row[7]), float(row[8])),
            drone2=(float(row[9]), float(row[10]), float(row[11])),
        )

    @staticmethod
    def _rule_belief_from_row(row: Sequence[object]) -> PersistedRuleBelief:
        return PersistedRuleBelief(
            run_id=str(row[0]),
            sample_index=int(row[1]),
            timestamp_ns=int(row[2]),
            name=str(row[3]),
            label=str(row[4]),
            threshold=float(row[5]),
            op=str(row[6]),
            temporal_op=str(row[7]),
            interval=(int(row[8]), int(row[9])),
            current_value=float(row[10]),
            instant_robustness=float(row[11]),
            window_robustness=float(row[12]),
            ok_now=bool(row[13]),
            ok_window=bool(row[14]),
        )

    @staticmethod
    def _group_belief_from_row(row: Sequence[object]) -> PersistedGroupBelief:
        return PersistedGroupBelief(
            run_id=str(row[0]),
            sample_index=int(row[1]),
            timestamp_ns=int(row[2]),
            name=str(row[3]),
            rule_count=int(row[4]),
            window_robustness=float(row[5]),
            ok_now=bool(row[6]),
            ok_window=bool(row[7]),
        )

    @staticmethod
    def _opiec_point_from_row(row: Sequence[object]) -> PersistedOpiecPoint:
        arguments = row[8]
        if isinstance(arguments, str):
            parsed_arguments = json.loads(arguments)
        else:
            parsed_arguments = list(arguments)
        return PersistedOpiecPoint(
            run_id=str(row[0]),
            sample_index=int(row[1]),
            timestamp_ns=int(row[2]),
            source_kind=str(row[3]),
            source_name=str(row[4]),
            source_signal=str(row[5]),
            series_id=str(row[6]),
            fluent=str(row[7]),
            arguments=tuple(str(argument) for argument in parsed_arguments),
            value=str(row[9]),
            robustness=float(row[10]),
            probability=float(row[11]),
            scale=float(row[12]),
            midpoint=float(row[13]),
            epsilon=float(row[14]),
        )

    @staticmethod
    def _opiec_interval_from_row(row: Sequence[object]) -> PersistedOpiecInterval:
        arguments = row[6]
        if isinstance(arguments, str):
            parsed_arguments = json.loads(arguments)
        else:
            parsed_arguments = list(arguments)
        return PersistedOpiecInterval(
            run_id=str(row[0]),
            source_kind=str(row[1]),
            source_name=str(row[2]),
            source_signal=str(row[3]),
            series_id=str(row[4]),
            fluent=str(row[5]),
            arguments=tuple(str(argument) for argument in parsed_arguments),
            value=str(row[7]),
            interval_start_sample_index=int(row[8]),
            interval_end_sample_index_exclusive=int(row[9]),
            probability=float(row[10]),
            is_open=bool(row[11]),
            created_sample_index=int(row[12]),
            created_timestamp_ns=int(row[13]),
            updated_sample_index=int(row[14]),
            updated_timestamp_ns=int(row[15]),
        )

    @staticmethod
    def _nemo_fact_from_row(row: Sequence[object]) -> NemoFactRecord:
        arguments = row[3]
        if isinstance(arguments, str):
            parsed_arguments = json.loads(arguments)
        else:
            parsed_arguments = list(arguments)
        return NemoFactRecord(
            fact_id=str(row[0]),
            source_table=str(row[1]),
            predicate=str(row[2]),
            arguments=tuple(parsed_arguments),
            stream_id=None if row[4] is None else str(row[4]),
            run_id=None if row[5] is None else str(row[5]),
            sample_index=None if row[6] is None else int(row[6]),
            timestamp_ns=None if row[7] is None else int(row[7]),
            sort_group=int(row[8]),
        )

    def _connect(self):
        return psycopg.connect(self.dsn)
