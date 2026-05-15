from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, Sequence

from opiec.stl_bridge import OnlineOpiecBridge, ProbabilisticPoint, sanitize_atom

from .monitor import CompiledRule, MonitorResult
from .persistence import PersistedOpiecPoint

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


class OpiecAuditSink(Protocol):
    def record_opiec_points(
        self,
        points: Sequence[PersistedOpiecPoint],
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
        if self.audit_sink is not None and self.run_id is not None:
            self.audit_sink.record_opiec_points(
                self._build_persisted_points(
                    result=result,
                    declaration_records=declaration_records,
                )
            )
        for record in declaration_records:
            self._declaration_records_by_series[record.series_id] = record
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
            "    ['event_description/rules'],",
            "    ['event_description/declarations'],",
            "    ['event_description/hierarchy'],",
            "    ['event_description/prob_initially'],",
            "    ( current_predicate(assertFirstTimepoint/0) -> assertFirstTimepoint ; true ),",
            "    ( current_predicate(assertInitialProbabilities/0) -> assertInitialProbabilities ; true ).",
            "",
        ]
    )


def _validate_package(layout: OpiecPackageLayout) -> list[str]:
    errors: list[str] = []
    required_paths = (
        layout.loader_path,
        layout.time_model_path,
        layout.declarations_path,
        layout.rules_path,
        layout.hierarchy_path,
        layout.prob_initially_path,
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
