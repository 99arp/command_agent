from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import operator
from functools import reduce
from pathlib import Path
from typing import Callable, Deque, Optional, Protocol
import uuid

import jax.numpy as jnp
from .formula import Always, Predicate
from .persistence import (
    EvaluationRunRecord,
    MonitorPersistence,
    PersistedGroupBelief,
    PersistedRuleBelief,
    PersistedSample,
    SampleStreamRecord,
)

try:
    import yaml
except ImportError:  # pragma: no cover - optional dependency
    yaml = None


ENTITY_SLICES = {
    "origin": slice(0, 3),
    "drone1": slice(3, 6),
    "drone2": slice(6, 9),
}


@dataclass(frozen=True)
class RuleEvaluation:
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
class GroupEvaluation:
    name: str
    rule_count: int
    window_robustness: float
    ok_now: bool
    ok_window: bool


@dataclass(frozen=True)
class RuleBeliefSnapshot:
    sample_index: int
    timestamp_ns: int
    name: str
    label: str
    current_value: float
    instant_robustness: float
    window_robustness: float
    ok_now: bool
    ok_window: bool


@dataclass(frozen=True)
class GroupBeliefSnapshot:
    sample_index: int
    timestamp_ns: int
    name: str
    rule_count: int
    window_robustness: float
    ok_now: bool
    ok_window: bool


@dataclass(frozen=True)
class MonitorResult:
    is_ready: bool
    sample_index: int
    timestamp_ns: int
    collected_samples: int
    window_steps: int
    rule_evaluations: tuple[RuleEvaluation, ...] = ()
    group_evaluations: tuple[GroupEvaluation, ...] = ()
    ok_now: Optional[bool] = None
    ok_window: Optional[bool] = None


@dataclass(frozen=True)
class CompiledRule:
    name: str
    kind: str
    label: str
    lhs: str
    rhs: Optional[str]
    threshold: float
    op: str
    temporal_op: str
    interval: tuple[int, int]
    metric_function: Callable[[jnp.ndarray], jnp.ndarray]
    formula: object


class DistanceMonitor(Protocol):
    window_steps: int
    combine_operator: str
    compiled_rules: tuple[CompiledRule, ...]
    grouped_rules: dict[str, tuple[CompiledRule, ...]]
    stream_id: str
    run_id: str

    def add_sample(
        self,
        origin: jnp.ndarray,
        drone1: jnp.ndarray,
        drone2: jnp.ndarray,
        sample_time_ns: Optional[int] = None,
    ) -> MonitorResult:
        ...

    def get_latest_belief(
        self,
        name: str,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        ...

    def get_belief_at(
        self,
        name: str,
        timestamp_ns: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        ...

    def get_belief_series(
        self,
        name: str,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        ...

    def get_belief_at_step(
        self,
        name: str,
        sample_index: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        ...

    def get_belief_series_by_step(
        self,
        name: str,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        ...

    def get_sample_at_step(
        self,
        sample_index: int,
    ) -> Optional[PersistedSample]:
        ...

    def close(self) -> None:
        ...


class STLDistanceMonitor:
    """
    Pure STL monitor with no ROS dependency.

    Rules are loaded from YAML so the monitored constraints can be changed
    without editing Python code.
    """

    def __init__(
        self,
        threshold_m: float,
        window_steps: int,
        rules_path: Optional[str | Path] = None,
        history_limit: int = 10000,
        persistence: Optional[MonitorPersistence] = None,
        stream_id: Optional[str] = None,
        run_id: Optional[str] = None,
        source_run_id: Optional[str] = None,
        persist_samples: bool = True,
        stream_metadata: Optional[dict[str, object]] = None,
        run_metadata: Optional[dict[str, object]] = None,
    ):
        if history_limit <= 0:
            raise ValueError("history_limit must be greater than 0")
        self.threshold_m = threshold_m
        self.window_steps = window_steps
        self.history_limit = history_limit
        self.persistence = persistence
        self.persist_samples = persist_samples
        self.stream_id = stream_id or f"stream-{uuid.uuid4().hex}"
        self.run_id = run_id or f"run-{uuid.uuid4().hex}"
        self.source_run_id = source_run_id
        self.sample_index = -1
        self.trace_buffer: Deque[jnp.ndarray] = deque(maxlen=window_steps)
        self.rules_path = Path(rules_path) if rules_path is not None else self._default_rules_path()
        self.rules_text = self._load_rules_text()
        self.ruleset_hash = hashlib.sha256(self.rules_text.encode("utf-8")).hexdigest()
        self.combine_operator = "and"
        self.compiled_rules = self._load_and_compile_rules()
        self.grouped_rules = self._group_rules_by_kind()
        self.group_formulas = self._build_group_formulas()
        self.rule_belief_history = {
            rule.name: deque(maxlen=history_limit) for rule in self.compiled_rules
        }
        self.group_belief_history = {
            group_name: deque(maxlen=history_limit) for group_name in self.grouped_rules
        }
        if self.persistence is not None:
            self.persistence.register_stream(
                SampleStreamRecord(
                    stream_id=self.stream_id,
                    metadata=dict(stream_metadata or {}),
                )
            )
            self.persistence.register_run(
                EvaluationRunRecord(
                    run_id=self.run_id,
                    stream_id=self.stream_id,
                    threshold_m=self.threshold_m,
                    window_steps=self.window_steps,
                    history_limit=self.history_limit,
                    rules_path=str(self.rules_path),
                    ruleset_hash=self.ruleset_hash,
                    ruleset_yaml=self.rules_text,
                    source_run_id=self.source_run_id,
                    metadata={
                        "combine_operator": self.combine_operator,
                        **dict(run_metadata or {}),
                    },
                )
            )

    def add_sample(
        self,
        origin: jnp.ndarray,
        drone1: jnp.ndarray,
        drone2: jnp.ndarray,
        sample_time_ns: Optional[int] = None,
    ) -> MonitorResult:
        self.sample_index += 1
        resolved_timestamp_ns = (
            int(sample_time_ns) if sample_time_ns is not None else self.sample_index
        )
        row = jnp.concatenate([origin, drone1, drone2], axis=0)
        self.trace_buffer.append(row)
        positions = {
            "origin": self._vector_to_tuple(origin),
            "drone1": self._vector_to_tuple(drone1),
            "drone2": self._vector_to_tuple(drone2),
        }
        if self.persistence is not None and self.persist_samples:
            self.persistence.record_sample(
                PersistedSample(
                    stream_id=self.stream_id,
                    sample_index=self.sample_index,
                    timestamp_ns=resolved_timestamp_ns,
                    origin=positions["origin"],
                    drone1=positions["drone1"],
                    drone2=positions["drone2"],
                )
            )

        if len(self.trace_buffer) < self.window_steps:
            return MonitorResult(
                is_ready=False,
                sample_index=self.sample_index,
                timestamp_ns=resolved_timestamp_ns,
                collected_samples=len(self.trace_buffer),
                window_steps=self.window_steps,
            )

        trace = jnp.stack(list(self.trace_buffer), axis=0)
        rule_evaluations = []

        for rule in self.compiled_rules:
            signal = rule.metric_function(trace)
            current_value = float(signal[-1])
            instant_robustness = self._instant_robustness(
                current_value=current_value,
                threshold=rule.threshold,
                op=rule.op,
            )
            window_robustness = self._robustness_value(rule.formula, trace)

            rule_evaluations.append(
                RuleEvaluation(
                    name=rule.name,
                    label=rule.label,
                    threshold=rule.threshold,
                    op=rule.op,
                    temporal_op=rule.temporal_op,
                    interval=rule.interval,
                    current_value=current_value,
                    instant_robustness=instant_robustness,
                    window_robustness=window_robustness,
                    ok_now=instant_robustness > 0.0,
                    ok_window=window_robustness > 0.0,
                )
            )

        rule_eval_by_name = {rule.name: rule for rule in rule_evaluations}
        group_evaluations = []
        for group_name, grouped_rules in self.grouped_rules.items():
            group_robustness = self._robustness_value(self.group_formulas[group_name], trace)
            current_group_rules = [rule_eval_by_name[rule.name] for rule in grouped_rules]
            group_evaluations.append(
                GroupEvaluation(
                    name=group_name,
                    rule_count=len(grouped_rules),
                    window_robustness=group_robustness,
                    ok_now=all(rule.ok_now for rule in current_group_rules),
                    ok_window=group_robustness > 0.0,
                )
            )

        ok_now = all(group.ok_now for group in group_evaluations)
        ok_window = all(group.ok_window for group in group_evaluations)

        self._record_belief_history(
            sample_index=self.sample_index,
            timestamp_ns=resolved_timestamp_ns,
            rule_evaluations=tuple(rule_evaluations),
            group_evaluations=tuple(group_evaluations),
        )
        if self.persistence is not None:
            self.persistence.record_evaluations(
                rule_beliefs=tuple(
                    PersistedRuleBelief(
                        run_id=self.run_id,
                        sample_index=self.sample_index,
                        timestamp_ns=resolved_timestamp_ns,
                        name=rule_eval.name,
                        label=rule_eval.label,
                        threshold=rule_eval.threshold,
                        op=rule_eval.op,
                        temporal_op=rule_eval.temporal_op,
                        interval=rule_eval.interval,
                        current_value=rule_eval.current_value,
                        instant_robustness=rule_eval.instant_robustness,
                        window_robustness=rule_eval.window_robustness,
                        ok_now=rule_eval.ok_now,
                        ok_window=rule_eval.ok_window,
                    )
                    for rule_eval in rule_evaluations
                ),
                group_beliefs=tuple(
                    PersistedGroupBelief(
                        run_id=self.run_id,
                        sample_index=self.sample_index,
                        timestamp_ns=resolved_timestamp_ns,
                        name=group_eval.name,
                        rule_count=group_eval.rule_count,
                        window_robustness=group_eval.window_robustness,
                        ok_now=group_eval.ok_now,
                        ok_window=group_eval.ok_window,
                    )
                    for group_eval in group_evaluations
                ),
            )
        result = MonitorResult(
            is_ready=True,
            sample_index=self.sample_index,
            timestamp_ns=resolved_timestamp_ns,
            collected_samples=len(self.trace_buffer),
            window_steps=self.window_steps,
            rule_evaluations=tuple(rule_evaluations),
            group_evaluations=tuple(group_evaluations),
            ok_now=ok_now,
            ok_window=ok_window,
        )

        return result

    def get_latest_belief(
        self,
        name: str,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        if self.persistence is not None:
            persisted = self.persistence.get_latest_belief(self.run_id, name)
            if persisted is not None:
                return self._snapshot_from_persisted_belief(persisted)
        history = self._get_named_history(name)
        if history is None or not history:
            return None
        return history[-1]

    def get_belief_at(
        self,
        name: str,
        timestamp_ns: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        if self.persistence is not None:
            persisted = self.persistence.get_belief_at(
                self.run_id,
                name,
                timestamp_ns=timestamp_ns,
            )
            if persisted is not None:
                return self._snapshot_from_persisted_belief(persisted)
        history = self._get_named_history(name)
        if history is None:
            return None

        for snapshot in reversed(history):
            if snapshot.timestamp_ns <= timestamp_ns:
                return snapshot
        return None

    def get_belief_at_step(
        self,
        name: str,
        sample_index: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        if self.persistence is not None:
            persisted = self.persistence.get_belief_at(
                self.run_id,
                name,
                sample_index=sample_index,
            )
            if persisted is not None:
                return self._snapshot_from_persisted_belief(persisted)

        history = self._get_named_history(name)
        if history is None:
            return None

        for snapshot in reversed(history):
            if snapshot.sample_index <= sample_index:
                return snapshot
        return None

    def get_belief_series(
        self,
        name: str,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        if self.persistence is not None:
            return tuple(
                self._snapshot_from_persisted_belief(belief)
                for belief in self.persistence.get_belief_series(
                    self.run_id,
                    name,
                    start_time_ns=start_time_ns,
                    end_time_ns=end_time_ns,
                )
            )
        history = self._get_named_history(name)
        if history is None:
            return ()

        return tuple(
            snapshot
            for snapshot in history
            if (start_time_ns is None or snapshot.timestamp_ns >= start_time_ns)
            and (end_time_ns is None or snapshot.timestamp_ns <= end_time_ns)
        )

    def get_belief_series_by_step(
        self,
        name: str,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        if self.persistence is not None:
            return tuple(
                self._snapshot_from_persisted_belief(belief)
                for belief in self.persistence.get_belief_series(
                    self.run_id,
                    name,
                    start_sample_index=start_sample_index,
                    end_sample_index=end_sample_index,
                )
            )

        history = self._get_named_history(name)
        if history is None:
            return ()

        return tuple(
            snapshot
            for snapshot in history
            if (start_sample_index is None or snapshot.sample_index >= start_sample_index)
            and (end_sample_index is None or snapshot.sample_index <= end_sample_index)
        )

    def get_sample_at(
        self,
        timestamp_ns: int,
    ) -> Optional[PersistedSample]:
        if self.persistence is None:
            return None
        return self.persistence.get_sample_at(
            self.stream_id,
            timestamp_ns=timestamp_ns,
        )

    def get_sample_at_step(
        self,
        sample_index: int,
    ) -> Optional[PersistedSample]:
        if self.persistence is None:
            return None
        return self.persistence.get_sample_at(
            self.stream_id,
            sample_index=sample_index,
        )

    def get_sample_series(
        self,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        *,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedSample, ...]:
        if self.persistence is None:
            return ()
        return self.persistence.get_sample_series(
            self.stream_id,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def flush_persistence(self) -> None:
        if self.persistence is not None:
            self.persistence.flush()

    def close(self) -> None:
        self.flush_persistence()

    @classmethod
    def reprocess_stream(
        cls,
        persistence: MonitorPersistence,
        stream_id: str,
        *,
        threshold_m: float,
        window_steps: int,
        rules_path: Optional[str | Path] = None,
        history_limit: int = 10000,
        source_run_id: Optional[str] = None,
        run_metadata: Optional[dict[str, object]] = None,
    ) -> STLDistanceMonitor:
        replay_monitor = cls(
            threshold_m=threshold_m,
            window_steps=window_steps,
            rules_path=rules_path,
            history_limit=history_limit,
            persistence=persistence,
            stream_id=stream_id,
            source_run_id=source_run_id,
            persist_samples=False,
            run_metadata={"replay": True, **dict(run_metadata or {})},
        )
        for sample in persistence.iter_samples(stream_id):
            replay_monitor.add_sample(
                jnp.array(sample.origin, dtype=jnp.float32),
                jnp.array(sample.drone1, dtype=jnp.float32),
                jnp.array(sample.drone2, dtype=jnp.float32),
                sample_time_ns=sample.timestamp_ns,
            )
        replay_monitor.flush_persistence()
        return replay_monitor

    @staticmethod
    def _default_rules_path() -> Path:
        repo_rules_path = Path(__file__).resolve().parents[1] / "stl_rules" / "drone_rules.yaml"
        if repo_rules_path.is_file():
            return repo_rules_path
        return Path(__file__).with_name("stl_rules.yaml")

    def _load_rules_text(self) -> str:
        if not self.rules_path.is_file():
            raise FileNotFoundError(f"STL rules file not found: {self.rules_path}")
        return self.rules_path.read_text(encoding="utf-8")

    def _load_and_compile_rules(self) -> tuple[CompiledRule, ...]:
        config = self._load_rules_config()
        combine_operator = config.get("combined_operator", "and")
        if not isinstance(combine_operator, str) or not combine_operator:
            raise ValueError("`combined_operator` must be a non-empty string when provided.")
        self.combine_operator = combine_operator

        rules = config.get("rules")
        if not isinstance(rules, list) or not rules:
            raise ValueError("The STL rules YAML must contain a non-empty `rules` list.")

        defaults = config.get("defaults", {})
        if defaults is None:
            defaults = {}
        if not isinstance(defaults, dict):
            raise ValueError("`defaults` must be a mapping when provided.")

        compiled_rules = []
        for rule_config in rules:
            compiled_rules.append(self._compile_rule(rule_config, defaults))

        return tuple(compiled_rules)

    def _compile_rule(self, rule_config: object, defaults: dict) -> CompiledRule:
        if not isinstance(rule_config, dict):
            raise ValueError("Each STL rule must be a mapping.")

        name = self._require_string(rule_config, "name")
        kind = self._string_or_default(rule_config, "kind", "distance")
        if kind == "distance":
            lhs = self._require_string(rule_config, "lhs")
            rhs = self._require_string(rule_config, "rhs")
            self._validate_entity_name(lhs, name)
            self._validate_entity_name(rhs, name)
            metric_function = self._build_distance_metric(lhs=lhs, rhs=rhs)
            default_label = f"distance({lhs}, {rhs})"
        elif kind == "height":
            entity = self._require_string(rule_config, "entity")
            self._validate_entity_name(entity, name)
            lhs = entity
            rhs = None
            metric_function = self._build_height_metric(entity=entity)
            default_label = f"height({entity})"
        else:
            raise ValueError(f"Unsupported rule kind `{kind}` for rule `{name}`.")

        op = self._string_or_default(rule_config, "op", ">")
        if op not in {">", "<"}:
            raise ValueError(
                f"Unsupported operator `{op}` for rule `{name}`. Only `>` and `<` are supported."
            )

        threshold_ref = rule_config.get("threshold", defaults.get("threshold", "threshold_m"))
        threshold = self._resolve_numeric_reference(threshold_ref)

        temporal_defaults = defaults.get("temporal", {})
        if temporal_defaults is None:
            temporal_defaults = {}
        if not isinstance(temporal_defaults, dict):
            raise ValueError("`defaults.temporal` must be a mapping when provided.")

        temporal_config = rule_config.get("temporal", {})
        if temporal_config is None:
            temporal_config = {}
        if not isinstance(temporal_config, dict):
            raise ValueError(f"`temporal` must be a mapping for rule `{name}`.")

        temporal_op = str(temporal_config.get("op", temporal_defaults.get("op", "always")))
        if temporal_op != "always":
            raise ValueError(
                f"Unsupported temporal operator `{temporal_op}` for rule `{name}`."
            )

        interval_ref = temporal_config.get(
            "interval",
            temporal_defaults.get("interval", [0, "window_end"]),
        )
        interval = self._resolve_interval(interval_ref, rule_name=name)

        label = str(
            rule_config.get(
                "label",
                f"{default_label} {op} {threshold:.2f}",
            )
        )

        predicate = Predicate(name, predicate_function=metric_function)
        if op == ">":
            atomic_formula = predicate > threshold
        else:
            atomic_formula = predicate < threshold
        formula = Always(atomic_formula, interval=list(interval))

        return CompiledRule(
            name=name,
            kind=kind,
            label=label,
            lhs=lhs,
            rhs=rhs,
            threshold=threshold,
            op=op,
            temporal_op=temporal_op,
            interval=interval,
            metric_function=metric_function,
            formula=formula,
        )

    def _group_rules_by_kind(self) -> dict[str, tuple[CompiledRule, ...]]:
        grouped_rules: dict[str, list[CompiledRule]] = {}
        for compiled_rule in self.compiled_rules:
            grouped_rules.setdefault(compiled_rule.kind, []).append(compiled_rule)
        return {kind: tuple(rules) for kind, rules in grouped_rules.items()}

    def _build_group_formulas(self) -> dict[str, object]:
        if self.combine_operator != "and":
            raise ValueError("Only `and` is supported for combining STL rules.")
        group_formulas = {}
        for group_name, grouped_rules in self.grouped_rules.items():
            if len(grouped_rules) == 1:
                group_formulas[group_name] = grouped_rules[0].formula
            else:
                group_formulas[group_name] = reduce(
                    operator.and_,
                    (rule.formula for rule in grouped_rules),
                )
        return group_formulas

    def _record_belief_history(
        self,
        sample_index: int,
        timestamp_ns: int,
        rule_evaluations: tuple[RuleEvaluation, ...],
        group_evaluations: tuple[GroupEvaluation, ...],
    ) -> None:
        for rule_eval in rule_evaluations:
            self.rule_belief_history[rule_eval.name].append(
                RuleBeliefSnapshot(
                    sample_index=sample_index,
                    timestamp_ns=timestamp_ns,
                    name=rule_eval.name,
                    label=rule_eval.label,
                    current_value=rule_eval.current_value,
                    instant_robustness=rule_eval.instant_robustness,
                    window_robustness=rule_eval.window_robustness,
                    ok_now=rule_eval.ok_now,
                    ok_window=rule_eval.ok_window,
                )
            )

        for group_eval in group_evaluations:
            self.group_belief_history[group_eval.name].append(
                GroupBeliefSnapshot(
                    sample_index=sample_index,
                    timestamp_ns=timestamp_ns,
                    name=group_eval.name,
                    rule_count=group_eval.rule_count,
                    window_robustness=group_eval.window_robustness,
                    ok_now=group_eval.ok_now,
                    ok_window=group_eval.ok_window,
                )
            )

    def _get_named_history(
        self,
        name: str,
    ) -> Optional[Deque[RuleBeliefSnapshot] | Deque[GroupBeliefSnapshot]]:
        if name in self.rule_belief_history:
            return self.rule_belief_history[name]
        if name in self.group_belief_history:
            return self.group_belief_history[name]
        return None

    def _load_rules_config(self) -> dict:
        if yaml is None:
            raise ImportError(
                "PyYAML is required to parse the STL rules YAML now that the rules file uses full YAML syntax."
            )
        try:
            config = yaml.safe_load(self.rules_text)
        except Exception as exc:
            raise ValueError("Unable to parse the STL rules YAML.") from exc

        if not isinstance(config, dict):
            raise ValueError("The STL rules YAML must contain a top-level mapping.")

        return config

    @staticmethod
    def _require_string(config: dict, key: str) -> str:
        value = config.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"`{key}` is required and must be a non-empty string.")
        return value

    @staticmethod
    def _string_or_default(config: dict, key: str, default: str) -> str:
        value = config.get(key, default)
        if not isinstance(value, str) or not value:
            raise ValueError(f"`{key}` must be a non-empty string.")
        return value

    @staticmethod
    def _validate_entity_name(entity_name: str, rule_name: str) -> None:
        if entity_name not in ENTITY_SLICES:
            available_entities = ", ".join(sorted(ENTITY_SLICES))
            raise ValueError(
                f"Unknown entity `{entity_name}` in rule `{rule_name}`. "
                f"Available entities: {available_entities}."
            )

    def _resolve_numeric_reference(self, value: object) -> float:
        if isinstance(value, (int, float)):
            return float(value)
        if value == "threshold_m":
            return self.threshold_m
        raise ValueError(
            "Numeric fields in the STL rules YAML must be numbers or the `threshold_m` reference."
        )

    def _resolve_interval(
        self,
        interval_ref: object,
        rule_name: str,
    ) -> tuple[int, int]:
        if not isinstance(interval_ref, list) or len(interval_ref) != 2:
            raise ValueError(
                f"`temporal.interval` must be a two-element list for rule `{rule_name}`."
            )

        start = self._resolve_interval_value(interval_ref[0], rule_name=rule_name)
        end = self._resolve_interval_value(interval_ref[1], rule_name=rule_name)

        if start < 0 or end < start:
            raise ValueError(
                f"Invalid interval [{start}, {end}] for rule `{rule_name}`."
            )

        return start, end

    def _resolve_interval_value(self, value: object, rule_name: str) -> int:
        if isinstance(value, int):
            return value
        if value == "window_end":
            return self.window_steps - 1
        raise ValueError(
            f"Unsupported interval value `{value}` in rule `{rule_name}`. "
            "Use integers or `window_end`."
        )

    @staticmethod
    def _instant_robustness(current_value: float, threshold: float, op: str) -> float:
        if op == ">":
            return current_value - threshold
        if op == "<":
            return threshold - current_value
        raise ValueError(f"Unsupported operator `{op}`.")

    @staticmethod
    def _build_distance_metric(lhs: str, rhs: str) -> Callable[[jnp.ndarray], jnp.ndarray]:
        lhs_slice = ENTITY_SLICES[lhs]
        rhs_slice = ENTITY_SLICES[rhs]

        def distance_metric(trace: jnp.ndarray) -> jnp.ndarray:
            lhs_points = trace[:, lhs_slice]
            rhs_points = trace[:, rhs_slice]
            return jnp.linalg.norm(rhs_points - lhs_points, axis=1)

        return distance_metric

    @staticmethod
    def _build_height_metric(entity: str) -> Callable[[jnp.ndarray], jnp.ndarray]:
        entity_slice = ENTITY_SLICES[entity]
        z_index = entity_slice.stop - 1

        def height_metric(trace: jnp.ndarray) -> jnp.ndarray:
            return trace[:, z_index]

        return height_metric

    @staticmethod
    def _vector_to_tuple(value: jnp.ndarray) -> tuple[float, float, float]:
        values = tuple(float(component) for component in value.tolist())
        if len(values) != 3:
            raise ValueError(f"Expected a 3D pose vector, got {len(values)} values.")
        return values

    @staticmethod
    def _snapshot_from_persisted_belief(
        belief: PersistedRuleBelief | PersistedGroupBelief,
    ) -> RuleBeliefSnapshot | GroupBeliefSnapshot:
        if isinstance(belief, PersistedRuleBelief):
            return RuleBeliefSnapshot(
                sample_index=belief.sample_index,
                timestamp_ns=belief.timestamp_ns,
                name=belief.name,
                label=belief.label,
                current_value=belief.current_value,
                instant_robustness=belief.instant_robustness,
                window_robustness=belief.window_robustness,
                ok_now=belief.ok_now,
                ok_window=belief.ok_window,
            )
        return GroupBeliefSnapshot(
            sample_index=belief.sample_index,
            timestamp_ns=belief.timestamp_ns,
            name=belief.name,
            rule_count=belief.rule_count,
            window_robustness=belief.window_robustness,
            ok_now=belief.ok_now,
            ok_window=belief.ok_window,
        )

    @staticmethod
    def _robustness_value(formula, trace: jnp.ndarray) -> float:
        rho = formula.robustness(trace)
        return float(rho)
