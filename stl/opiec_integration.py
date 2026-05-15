from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, Sequence

from opiec.stl_bridge import OnlineOpiecBridge, ProbabilisticPoint, sanitize_atom

from .persistence import DeletedOpiecInterval, PersistedOpiecInterval, PersistedOpiecPoint

if TYPE_CHECKING:
    from .monitor import CompiledRule, MonitorResult

HUMAN_AUTHORED_MARKER = "HUMAN_AUTHORED_REQUIRED"

GENERATED_TIME_MODEL = """% Auto-generated shared time-model hook for bridge-generated packages.
% Override or extend it manually if your oPIEC application needs custom time setup.

%assertFirstTimepoint :-
%    assertz(firstTimepoint(0)).
firstTimepoint(0).
nextTimepoint(T, Tnext):-
    Tnext is T+1.
prevTimepoint(T, Tprev):-
    Tprev is T-1.
"""


@dataclass(frozen=True)
class OpiecDeclarationSpec:
    source_kind: str
    source_name: str
    source_signal: str
    fluent: str
    entity_kind: str = "bridge_stream"
    values: tuple[str, ...] = ("true",)
    is_statically_determined: bool = True
    member_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpiecPackageLayout:
    package_dir: Path
    auxiliary_dir: Path
    event_description_dir: Path
    loader_path: Path
    time_model_path: Path
    declarations_path: Path
    rules_path: Path
    hierarchy_path: Path
    prob_initially_path: Path
    query_facts_path: Path
    query_rules_path: Path


@dataclass(frozen=True)
class OpiecPackageStatus:
    layout: OpiecPackageLayout
    declaration_specs: tuple[OpiecDeclarationSpec, ...]
    is_ready: bool
    errors: tuple[str, ...] = ()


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
class OpiecDeclarationRecord:
    source_kind: str
    source_name: str
    source_signal: str
    series_id: str
    fluent: str
    arguments: tuple[str, ...]
    value: str
    robustness: float
    probability: float


@dataclass(frozen=True)
class OpiecBridgeUpdate:
    sample_index: int
    timestamp_ns: int
    points: tuple[ProbabilisticPoint, ...]
    declaration_records: tuple[OpiecDeclarationRecord, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class OpiecQueryRecord:
    source_kind: str
    source_name: str
    source_signal: str
    series_id: str
    fluent: str
    arguments: tuple[str, ...]
    value: str
    sample_index: int
    timestamp_ns: int
    robustness: float
    probability: float
    is_satisfied: bool
    label: str | None = None
    current_value: float | None = None
    threshold: float | None = None
    op: str | None = None
    member_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpiecStatusInterval:
    source_kind: str
    source_name: str
    is_satisfied: bool
    start_sample_index: int
    end_sample_index: int
    start_timestamp_ns: int
    end_timestamp_ns: int


@dataclass(frozen=True)
class OpiecFailureCause:
    source_kind: str
    source_name: str
    sample_index: int
    timestamp_ns: int
    robustness: float
    probability: float
    reason: str
    label: str | None = None
    current_value: float | None = None
    threshold: float | None = None
    op: str | None = None
    dependent_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class OpiecRangeExplanation:
    source_kind: str
    source_name: str
    start_sample_index: int
    end_sample_index: int
    records: tuple[OpiecQueryRecord, ...]
    intervals: tuple[OpiecStatusInterval, ...]
    failure_causes: tuple[OpiecFailureCause, ...]


@dataclass(frozen=True)
class OpiecGroupFailureExplanation:
    group_name: str
    sample_index: int
    timestamp_ns: int
    group_record: OpiecQueryRecord
    causes: tuple[OpiecFailureCause, ...]


class OpiecAuditSink(Protocol):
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


def build_declaration_specs(
    *,
    compiled_rules: Sequence[CompiledRule],
    grouped_rules: dict[str, Sequence[CompiledRule]] | Sequence[str],
    rule_signal: Literal["instant", "window"],
) -> tuple[OpiecDeclarationSpec, ...]:
    specs = [
        OpiecDeclarationSpec(
            source_kind="rule",
            source_name=rule.name,
            source_signal=rule_signal,
            fluent=f"rule_{sanitize_atom(rule.name)}",
        )
        for rule in compiled_rules
    ]

    if isinstance(grouped_rules, dict):
        group_names = sorted(grouped_rules)
    else:
        group_names = sorted(grouped_rules)

    specs.extend(
        OpiecDeclarationSpec(
            source_kind="group",
            source_name=group_name,
            source_signal="window",
            fluent=f"group_{sanitize_atom(group_name)}",
            member_sources=(
                tuple(rule.name for rule in grouped_rules[group_name])
                if isinstance(grouped_rules, dict)
                else ()
            ),
        )
        for group_name in group_names
    )

    return tuple(specs)


def prepare_opiec_package(
    *,
    output_root: str | Path,
    package_name: str,
    stream_id: str,
    declaration_specs: Sequence[OpiecDeclarationSpec],
) -> OpiecPackageStatus:
    output_root_path = Path(output_root)
    package_dir = output_root_path / package_name
    auxiliary_dir = package_dir / "auxiliary"
    event_description_dir = package_dir / "event_description"
    layout = OpiecPackageLayout(
        package_dir=package_dir,
        auxiliary_dir=auxiliary_dir,
        event_description_dir=event_description_dir,
        loader_path=package_dir / "loader.pl",
        time_model_path=auxiliary_dir / "timeModel.pl",
        declarations_path=event_description_dir / "declarations.pl",
        rules_path=event_description_dir / "rules.pl",
        hierarchy_path=event_description_dir / "hierarchy.pl",
        prob_initially_path=event_description_dir / "prob_initially.pl",
        query_facts_path=event_description_dir / "query_facts.pl",
        query_rules_path=event_description_dir / "query_rules.pl",
    )

    layout.auxiliary_dir.mkdir(parents=True, exist_ok=True)
    layout.event_description_dir.mkdir(parents=True, exist_ok=True)
    layout.loader_path.write_text(_render_loader_file(), encoding="utf-8")
    layout.time_model_path.write_text(GENERATED_TIME_MODEL, encoding="utf-8")
    layout.declarations_path.write_text(
        render_declarations_file(
            declaration_specs=declaration_specs,
            stream_ids=(stream_id,),
        ),
        encoding="utf-8",
    )
    layout.prob_initially_path.write_text(
        render_prob_initially_file(declaration_specs=declaration_specs),
        encoding="utf-8",
    )
    layout.query_facts_path.write_text(
        render_query_facts_file(declaration_specs=declaration_specs),
        encoding="utf-8",
    )
    layout.query_rules_path.write_text(render_query_rules_file(), encoding="utf-8")
    _ensure_human_authored_stub(
        layout.rules_path,
        "Describe how the generated bridge fluents drive oPIEC event rules here.",
    )
    _ensure_human_authored_stub(
        layout.hierarchy_path,
        "Describe the event-description hierarchy for the generated bridge fluents here.",
    )

    errors = _validate_package(layout)
    return OpiecPackageStatus(
        layout=layout,
        declaration_specs=tuple(declaration_specs),
        is_ready=not errors,
        errors=tuple(errors),
    )


def render_declarations_file(
    *,
    declaration_specs: Sequence[OpiecDeclarationSpec],
    stream_ids: Sequence[str] = (),
) -> str:
    lines = [
        "% Auto-generated by the STL-to-oPIEC bridge.",
        "% This file is derived from the STL rule set and should stay machine-generated.",
        "% rules.pl and hierarchy.pl stay human-authored.",
        "% prob_initially.pl is auto-generated with zero-probability bridge defaults.",
        "",
        "%--------- dynamic entities -----------------%",
        "dynamicEntity(bridge_stream, 1).",
        "initEntity(bridge_stream, 1).",
        "",
    ]

    normalized_stream_ids = sorted({sanitize_atom(stream_id) for stream_id in stream_ids})
    if normalized_stream_ids:
        lines.append("%--------- bridge stream ids -----------------%")
        lines.extend(f"bridge_stream({stream_id})." for stream_id in normalized_stream_ids)
        lines.append("")

    for spec in sorted(declaration_specs, key=lambda item: item.fluent):
        value_list = ", ".join(sorted(set(spec.values)))
        lines.extend(
            [
                f"%---------------- {spec.fluent} -----------------%",
                f"% source: {spec.source_kind}:{spec.source_name} ({spec.source_signal})",
                f"fluent({spec.fluent}, [{spec.entity_kind}], [{value_list}]).",
                "",
            ]
        )

    statically_determined_specs = tuple(
        spec
        for spec in sorted(declaration_specs, key=lambda item: item.fluent)
        if spec.is_statically_determined
    )
    if statically_determined_specs:
        lines.extend(
            [
                "%--------- statically determined fluents -----------------%",
                "% These bridge fluents are recomputed from STL satisfaction facts.",
                "% They are not inertial Event Calculus fluents.",
                "",
            ]
        )
        lines.extend(
            f"sdFluent({spec.fluent})." for spec in statically_determined_specs
        )
        lines.append("")

    for spec in sorted(declaration_specs, key=lambda item: item.fluent):
        lines.append(
            f"groundFluent({spec.fluent}, {spec.fluent}(Stream)):- {spec.entity_kind}(Stream)."
        )

    lines.append("")
    return "\n".join(lines)


def render_prob_initially_file(
    *,
    declaration_specs: Sequence[OpiecDeclarationSpec],
) -> str:
    lines = [
        "% Auto-generated default initial probabilities for bridge-produced STL fluents.",
        "% The convention here is to start every translated bridge fluent at probability 0.",
        "",
        "assertInitialProbabilities:-",
    ]

    specs = sorted(declaration_specs, key=lambda item: item.fluent)
    if not specs:
        lines.append("    true.")
        lines.append("")
        return "\n".join(lines)

    statements: list[str] = []
    for spec in specs:
        for value in sorted(set(spec.values)):
            statements.append(
                f"    assertz((0::cached(holdsAt({spec.fluent}(_Stream)={value}))))"
            )

    for index, statement in enumerate(statements):
        suffix = "." if index == len(statements) - 1 else ","
        lines.append(f"{statement}{suffix}")

    lines.append("")
    return "\n".join(lines)


def render_query_facts_file(
    *,
    declaration_specs: Sequence[OpiecDeclarationSpec],
) -> str:
    lines = [
        "% Auto-generated query metadata for bridge-produced STL sources.",
        "% Runtime bridge facts can be materialized separately without editing this file.",
        "",
        ":- dynamic bridge_point/11.",
        ":- dynamic bridge_metric/5.",
        ":- dynamic credible_interval/4.",
        ":- dynamic bridge_source/4.",
        ":- dynamic source_member/2.",
        "",
    ]

    for spec in sorted(declaration_specs, key=lambda item: (item.source_kind, item.source_name)):
        lines.append(
            "bridge_source("
            f"{_render_prolog_atom(spec.source_kind)}, "
            f"{_render_prolog_atom(spec.source_name)}, "
            f"{_render_prolog_atom(spec.source_signal)}, "
            f"{_render_prolog_atom(spec.fluent)})."
        )
        for member_source in spec.member_sources:
            lines.append(
                "source_member("
                f"{_render_prolog_atom(spec.source_name)}, "
                f"{_render_prolog_atom(member_source)})."
            )

    lines.append("")
    return "\n".join(lines)


def render_query_rules_file() -> str:
    return "\n".join(
        [
            "% Auto-generated query predicates for bridge-produced STL sources.",
            "",
            "satisfied_at(Source, T):-",
            "    bridge_point(Source, T, _Timestamp, _Kind, _Signal, _SeriesId, _Fluent, _Arguments, _Value, Robustness, _Probability),",
            "    Robustness > 0.",
            "",
            "violated_at(Source, T):-",
            "    bridge_point(Source, T, _Timestamp, _Kind, _Signal, _SeriesId, _Fluent, _Arguments, _Value, Robustness, _Probability),",
            "    Robustness =< 0.",
            "",
            "group_failure_cause(Group, T, Rule):-",
            "    violated_at(Group, T),",
            "    source_member(Group, Rule),",
            "    violated_at(Rule, T).",
            "",
            "threshold_failure(Source, T, CurrentValue, Threshold, Op):-",
            "    bridge_metric(Source, T, CurrentValue, Threshold, Op),",
            "    violated_at(Source, T).",
            "",
            "satisfied_interval(Source, Start, End):-",
            "    credible_interval(Source, Start, End, _Probability).",
            "",
        ]
    )


class StlOpiecIntegration:
    def __init__(
        self,
        config: OpiecBridgeConfig,
        *,
        audit_sink: OpiecAuditSink | None = None,
        run_id: str | None = None,
        package_output_root: str | Path | None = None,
        package_name: str = "drone_rules",
        stream_id: str | None = None,
        declaration_specs: Sequence[OpiecDeclarationSpec] = (),
    ):
        if audit_sink is not None and run_id is None:
            raise ValueError("run_id is required when audit_sink is configured.")
        self.config = config
        self.audit_sink = audit_sink
        self.run_id = run_id
        self.package_status = (
            prepare_opiec_package(
                output_root=package_output_root,
                package_name=package_name,
                stream_id=stream_id,
                declaration_specs=declaration_specs,
            )
            if package_output_root is not None and stream_id is not None
            else None
        )
        self.declarations_output_path = (
            self.package_status.layout.declarations_path
            if self.package_status is not None
            else None
        )
        self._bridge = OnlineOpiecBridge(
            threshold=config.threshold,
            batch_size=config.batch_size,
            working_memory_size=config.working_memory_size,
            resolver=None,
            verbose=config.verbose,
        )
        self._latest_update: OpiecBridgeUpdate | None = None
        self._declaration_records_by_series: dict[str, OpiecDeclarationRecord] = {}
        self._query_records_by_source: dict[str, list[OpiecQueryRecord]] = {}
        self._persisted_interval_facts_by_series: dict[
            str, dict[int, PersistedOpiecInterval]
        ] = {}
        self._group_members_by_name = {
            spec.source_name: spec.member_sources
            for spec in declaration_specs
            if spec.source_kind == "group" and spec.member_sources
        }

    def feed_monitor_result(
        self,
        result: MonitorResult,
        *,
        stream_id: str,
    ) -> OpiecBridgeUpdate | None:
        if self.package_status is not None and not self.package_status.is_ready:
            return None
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
        declaration_records = self._build_declaration_records(result=result, points=points)
        update = OpiecBridgeUpdate(
            sample_index=result.sample_index,
            timestamp_ns=result.timestamp_ns,
            points=points,
            declaration_records=declaration_records,
        )
        query_records = self._build_query_records(
            result=result,
            declaration_records=declaration_records,
        )
        persisted_intervals, deleted_intervals = self._build_persisted_intervals(
            result=result,
            declaration_records=declaration_records,
        )
        if self.audit_sink is not None and self.run_id is not None:
            self.audit_sink.record_opiec_points(
                self._build_persisted_points(
                    result=result,
                    declaration_records=declaration_records,
                )
            )
            self.audit_sink.record_opiec_intervals(persisted_intervals)
            self.audit_sink.delete_opiec_intervals(deleted_intervals)
        for record in declaration_records:
            self._declaration_records_by_series[record.series_id] = record
        for record in query_records:
            self._query_records_by_source.setdefault(record.source_name, []).append(record)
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

    def get_declaration_records(self) -> tuple[OpiecDeclarationRecord, ...]:
        return tuple(
            self._declaration_records_by_series[series_id]
            for series_id in sorted(self._declaration_records_by_series)
        )

    def get_query_records(
        self,
        source_name: str,
        *,
        start_sample_index: int | None = None,
        end_sample_index: int | None = None,
    ) -> tuple[OpiecQueryRecord, ...]:
        return tuple(
            record
            for record in self._query_records_by_source.get(source_name, ())
            if (start_sample_index is None or record.sample_index >= start_sample_index)
            and (end_sample_index is None or record.sample_index <= end_sample_index)
        )

    def get_satisfaction_intervals(
        self,
        source_name: str,
        *,
        start_sample_index: int | None = None,
        end_sample_index: int | None = None,
        is_satisfied: bool | None = None,
    ) -> tuple[OpiecStatusInterval, ...]:
        records = self.get_query_records(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        if not records:
            return ()

        intervals: list[OpiecStatusInterval] = []
        current_records = [records[0]]
        for record in records[1:]:
            previous = current_records[-1]
            if (
                record.is_satisfied == previous.is_satisfied
                and record.sample_index == previous.sample_index + 1
            ):
                current_records.append(record)
                continue
            intervals.append(self._interval_from_records(tuple(current_records)))
            current_records = [record]
        intervals.append(self._interval_from_records(tuple(current_records)))

        if is_satisfied is None:
            return tuple(intervals)
        return tuple(interval for interval in intervals if interval.is_satisfied == is_satisfied)

    def get_credible_intervals_for_source(
        self,
        source_name: str,
    ) -> tuple[tuple[int, int], ...]:
        records = self._query_records_by_source.get(source_name)
        if not records:
            return ()
        return self.get_credible_intervals(records[-1].series_id)

    def explain_source_range(
        self,
        source_name: str,
        *,
        start_sample_index: int,
        end_sample_index: int,
    ) -> OpiecRangeExplanation | None:
        if end_sample_index < start_sample_index:
            raise ValueError("end_sample_index must be greater than or equal to start_sample_index.")

        records = self.get_query_records(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        if not records:
            return None

        return OpiecRangeExplanation(
            source_kind=records[0].source_kind,
            source_name=source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
            records=records,
            intervals=self.get_satisfaction_intervals(
                source_name,
                start_sample_index=start_sample_index,
                end_sample_index=end_sample_index,
            ),
            failure_causes=tuple(
                self._failure_cause_from_record(record)
                for record in records
                if not record.is_satisfied
            ),
        )

    def explain_group_failure(
        self,
        group_name: str,
        *,
        sample_index: int,
    ) -> OpiecGroupFailureExplanation | None:
        group_record = self._get_query_record_at(group_name, sample_index)
        if group_record is None or group_record.source_kind != "group" or group_record.is_satisfied:
            return None

        causes = tuple(
            self._failure_cause_from_record(member_record)
            for member_name in self._group_members_by_name.get(group_name, ())
            if (member_record := self._get_query_record_at(member_name, sample_index)) is not None
            and not member_record.is_satisfied
        )
        return OpiecGroupFailureExplanation(
            group_name=group_name,
            sample_index=sample_index,
            timestamp_ns=group_record.timestamp_ns,
            group_record=group_record,
            causes=causes,
        )

    def get_package_status(self) -> OpiecPackageStatus | None:
        return self.package_status

    def _build_persisted_points(
        self,
        *,
        result: MonitorResult,
        declaration_records: tuple[OpiecDeclarationRecord, ...],
    ) -> tuple[PersistedOpiecPoint, ...]:
        return tuple(
            PersistedOpiecPoint(
                run_id=self.run_id,
                sample_index=result.sample_index,
                timestamp_ns=result.timestamp_ns,
                source_kind=record.source_kind,
                source_name=record.source_name,
                source_signal=record.source_signal,
                series_id=record.series_id,
                fluent=record.fluent,
                arguments=record.arguments,
                value=record.value,
                robustness=record.robustness,
                probability=record.probability,
                scale=self.config.scale,
                midpoint=self.config.midpoint,
                epsilon=self.config.epsilon,
            )
            for record in declaration_records
        )

    def _build_declaration_records(
        self,
        *,
        result: MonitorResult,
        points: tuple[ProbabilisticPoint, ...],
    ) -> tuple[OpiecDeclarationRecord, ...]:
        rule_points = points[: len(result.rule_evaluations)]
        group_points = points[len(result.rule_evaluations) :]
        records: list[OpiecDeclarationRecord] = []

        for rule_evaluation, point in zip(result.rule_evaluations, rule_points):
            records.append(
                OpiecDeclarationRecord(
                    source_kind="rule",
                    source_name=rule_evaluation.name,
                    source_signal=self.config.rule_signal,
                    series_id=point.series_id,
                    fluent=point.fluent,
                    arguments=point.arguments,
                    value=point.value,
                    robustness=(
                        rule_evaluation.instant_robustness
                        if self.config.rule_signal == "instant"
                        else rule_evaluation.window_robustness
                    ),
                    probability=point.probability,
                )
            )

        for group_evaluation, point in zip(result.group_evaluations, group_points):
            records.append(
                OpiecDeclarationRecord(
                    source_kind="group",
                    source_name=group_evaluation.name,
                    source_signal="window",
                    series_id=point.series_id,
                    fluent=point.fluent,
                    arguments=point.arguments,
                    value=point.value,
                    robustness=group_evaluation.window_robustness,
                    probability=point.probability,
                )
            )

        return tuple(records)

    def _build_persisted_intervals(
        self,
        *,
        result: MonitorResult,
        declaration_records: tuple[OpiecDeclarationRecord, ...],
    ) -> tuple[tuple[PersistedOpiecInterval, ...], tuple[DeletedOpiecInterval, ...]]:
        emitted_facts: list[PersistedOpiecInterval] = []
        deleted_facts: list[DeletedOpiecInterval] = []
        for record in declaration_records:
            known_facts = self._persisted_interval_facts_by_series.setdefault(
                record.series_id,
                {},
            )
            current_starts: set[int] = set()
            for (
                interval_start,
                interval_end_sample_index_exclusive,
            ), probability in self._bridge.get_scored_credible_intervals(record.series_id):
                current_starts.add(interval_start)
                is_open = interval_end_sample_index_exclusive == result.sample_index + 1
                existing_fact = known_facts.get(interval_start)
                if existing_fact is None:
                    fact = PersistedOpiecInterval(
                        run_id=self.run_id,
                        source_kind=record.source_kind,
                        source_name=record.source_name,
                        source_signal=record.source_signal,
                        series_id=record.series_id,
                        fluent=record.fluent,
                        arguments=record.arguments,
                        value=record.value,
                        interval_start_sample_index=interval_start,
                        interval_end_sample_index_exclusive=interval_end_sample_index_exclusive,
                        probability=probability,
                        is_open=is_open,
                        created_sample_index=result.sample_index,
                        created_timestamp_ns=result.timestamp_ns,
                        updated_sample_index=result.sample_index,
                        updated_timestamp_ns=result.timestamp_ns,
                    )
                    known_facts[interval_start] = fact
                    emitted_facts.append(fact)
                    continue

                updated_fact = replace(
                    existing_fact,
                    source_kind=record.source_kind,
                    source_name=record.source_name,
                    source_signal=record.source_signal,
                    fluent=record.fluent,
                    arguments=record.arguments,
                    value=record.value,
                    interval_end_sample_index_exclusive=interval_end_sample_index_exclusive,
                    probability=probability,
                    is_open=is_open,
                )
                if updated_fact != existing_fact:
                    updated_fact = replace(
                        updated_fact,
                        updated_sample_index=result.sample_index,
                        updated_timestamp_ns=result.timestamp_ns,
                    )
                    known_facts[interval_start] = updated_fact
                    emitted_facts.append(updated_fact)

            stale_starts = tuple(
                interval_start
                for interval_start in known_facts
                if interval_start not in current_starts
            )
            for interval_start in stale_starts:
                deleted_facts.append(
                    DeletedOpiecInterval(
                        run_id=self.run_id,
                        series_id=record.series_id,
                        interval_start_sample_index=interval_start,
                    )
                )
                del known_facts[interval_start]
            if not known_facts:
                self._persisted_interval_facts_by_series.pop(record.series_id, None)
        return tuple(emitted_facts), tuple(deleted_facts)

    def _build_query_records(
        self,
        *,
        result: MonitorResult,
        declaration_records: tuple[OpiecDeclarationRecord, ...],
    ) -> tuple[OpiecQueryRecord, ...]:
        declaration_record_by_source = {
            record.source_name: record for record in declaration_records
        }
        query_records: list[OpiecQueryRecord] = []

        for rule_evaluation in result.rule_evaluations:
            declaration_record = declaration_record_by_source[rule_evaluation.name]
            query_records.append(
                OpiecQueryRecord(
                    source_kind="rule",
                    source_name=rule_evaluation.name,
                    source_signal=declaration_record.source_signal,
                    series_id=declaration_record.series_id,
                    fluent=declaration_record.fluent,
                    arguments=declaration_record.arguments,
                    value=declaration_record.value,
                    sample_index=result.sample_index,
                    timestamp_ns=result.timestamp_ns,
                    robustness=declaration_record.robustness,
                    probability=declaration_record.probability,
                    is_satisfied=declaration_record.robustness > 0.0,
                    label=getattr(rule_evaluation, "label", None),
                    current_value=getattr(rule_evaluation, "current_value", None),
                    threshold=getattr(rule_evaluation, "threshold", None),
                    op=getattr(rule_evaluation, "op", None),
                )
            )

        for group_evaluation in result.group_evaluations:
            declaration_record = declaration_record_by_source[group_evaluation.name]
            query_records.append(
                OpiecQueryRecord(
                    source_kind="group",
                    source_name=group_evaluation.name,
                    source_signal=declaration_record.source_signal,
                    series_id=declaration_record.series_id,
                    fluent=declaration_record.fluent,
                    arguments=declaration_record.arguments,
                    value=declaration_record.value,
                    sample_index=result.sample_index,
                    timestamp_ns=result.timestamp_ns,
                    robustness=declaration_record.robustness,
                    probability=declaration_record.probability,
                    is_satisfied=declaration_record.robustness > 0.0,
                    member_sources=self._group_members_by_name.get(group_evaluation.name, ()),
                )
            )

        return tuple(query_records)

    @staticmethod
    def _interval_from_records(records: tuple[OpiecQueryRecord, ...]) -> OpiecStatusInterval:
        first_record = records[0]
        last_record = records[-1]
        return OpiecStatusInterval(
            source_kind=first_record.source_kind,
            source_name=first_record.source_name,
            is_satisfied=first_record.is_satisfied,
            start_sample_index=first_record.sample_index,
            end_sample_index=last_record.sample_index,
            start_timestamp_ns=first_record.timestamp_ns,
            end_timestamp_ns=last_record.timestamp_ns,
        )

    def _get_query_record_at(
        self,
        source_name: str,
        sample_index: int,
    ) -> OpiecQueryRecord | None:
        for record in reversed(self._query_records_by_source.get(source_name, ())):
            if record.sample_index == sample_index:
                return record
            if record.sample_index < sample_index:
                break
        return None

    def _failure_cause_from_record(self, record: OpiecQueryRecord) -> OpiecFailureCause:
        dependent_sources: tuple[str, ...] = ()
        if record.source_kind == "group":
            dependent_sources = tuple(
                member_name
                for member_name in record.member_sources
                if (member_record := self._get_query_record_at(member_name, record.sample_index))
                is not None
                and not member_record.is_satisfied
            )

        return OpiecFailureCause(
            source_kind=record.source_kind,
            source_name=record.source_name,
            sample_index=record.sample_index,
            timestamp_ns=record.timestamp_ns,
            robustness=record.robustness,
            probability=record.probability,
            reason=self._build_failure_reason(record, dependent_sources),
            label=record.label,
            current_value=record.current_value,
            threshold=record.threshold,
            op=record.op,
            dependent_sources=dependent_sources,
        )

    @staticmethod
    def _build_failure_reason(
        record: OpiecQueryRecord,
        dependent_sources: tuple[str, ...],
    ) -> str:
        if record.source_kind == "group" and dependent_sources:
            joined_sources = ", ".join(dependent_sources)
            return f"member sources not satisfied at this step: {joined_sources}"

        if (
            record.current_value is not None
            and record.threshold is not None
            and record.op is not None
        ):
            return (
                f"condition failed: value {record.current_value:.6g} "
                f"{record.op} {record.threshold:.6g} was not satisfied"
            )

        return "robustness was non-positive at this step"


def _ensure_human_authored_stub(path: Path, guidance: str) -> None:
    if path.exists():
        return
    path.write_text(
        "\n".join(
            [
                "% Human-authored oPIEC package file.",
                f"% {HUMAN_AUTHORED_MARKER}: replace this placeholder before enabling the live bridge.",
                f"% {guidance}",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _render_loader_file() -> str:
    return "\n".join(
        [
            "% Auto-generated loader for bridge-produced STL declarations.",
            "load_event_description:-",
            "    ['auxiliary/timeModel'],",
            "    ['event_description/declarations'],",
            "    ['event_description/query_facts'],",
            "    ['event_description/query_rules'],",
            "    ['event_description/rules'],",
            "    ['event_description/hierarchy'],",
            "    ['event_description/prob_initially'],",
            "    ( current_predicate(assertFirstTimepoint/0) -> assertFirstTimepoint ; true ),",
            "    ( current_predicate(assertInitialProbabilities/0) -> assertInitialProbabilities ; true ).",
            "",
        ]
    )


def _render_prolog_atom(value: str) -> str:
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def _validate_package(layout: OpiecPackageLayout) -> list[str]:
    errors: list[str] = []
    required_paths = (
        layout.loader_path,
        layout.time_model_path,
        layout.declarations_path,
        layout.rules_path,
        layout.hierarchy_path,
        layout.prob_initially_path,
        layout.query_facts_path,
        layout.query_rules_path,
    )

    for required_path in required_paths:
        if not required_path.is_file():
            errors.append(f"Missing required oPIEC file: {required_path}")

    for human_path in (layout.rules_path, layout.hierarchy_path):
        if not human_path.is_file():
            continue
        contents = human_path.read_text(encoding="utf-8")
        if HUMAN_AUTHORED_MARKER in contents:
            errors.append(
                f"Fill in the human-authored oPIEC file before starting the bridge: {human_path}"
            )
        elif not contents.strip():
            errors.append(f"Human-authored oPIEC file is empty: {human_path}")

    return errors
