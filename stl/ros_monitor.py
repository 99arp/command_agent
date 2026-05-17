from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Callable, Optional

import jax.numpy as jnp
from geometry_msgs.msg import PoseStamped
from nemo import NemoWorkspaceExporter
from opiec.stl_bridge import ProbabilisticPoint
from rclpy.node import Node
from std_srvs.srv import Trigger

from .monitor import (
    DistanceMonitor,
    GroupBeliefSnapshot,
    MonitorResult,
    RuleBeliefSnapshot,
    STLDistanceMonitor,
)
from .opiec_integration import (
    OpiecBridgeConfig,
    OpiecBridgeUpdate,
    StlOpiecIntegration,
    build_declaration_specs,
)
from .persistence import (
    AsyncMonitorPersistence,
    PersistedOpiecInterval,
    PersistedOpiecPoint,
    PersistedSample,
)
from .visualizer import STLRuntimeVisualizer

DistanceMonitorFactory = Callable[..., DistanceMonitor]


class STLCGDistanceMonitor(Node):
    """
    ROS2 adapter for the STL distance monitor.

    The node handles ROS parameters, subscriptions, and timer-based sampling.
    STL evaluation is delegated to the injected monitor dependency.
    """

    def __init__(
        self,
        monitor_factory: DistanceMonitorFactory = STLDistanceMonitor,
        visualizer: Optional[STLRuntimeVisualizer] = None,
    ):
        super().__init__("stlcg_distance_monitor")

        self.declare_parameter("threshold_m", 100.0)
        self.declare_parameter("window_sec", 5.0)
        self.declare_parameter("sample_rate_hz", 10.0)
        self.declare_parameter("persist_to_postgres", False)
        self.declare_parameter("postgres_dsn", "")
        self.declare_parameter("postgres_batch_size", 256)
        self.declare_parameter("postgres_flush_interval_sec", 0.1)
        self.declare_parameter("stream_id", "")
        self.declare_parameter("monitor_run_id", "run1")
        self.declare_parameter("export_to_nemo", False)
        self.declare_parameter(
            "nemo_output_root",
            str(Path(__file__).resolve().parents[1] / "nemo" / "outputs"),
        )
        self.declare_parameter("nemo_package_name", "drone_rules")
        self.declare_parameter("nemo_export_interval_sec", 0.25)
        self.declare_parameter("bridge_to_opiec", False)
        self.declare_parameter("opiec_threshold", 0.5)
        self.declare_parameter("opiec_batch_size", 1)
        self.declare_parameter("opiec_working_memory_size", 2)
        self.declare_parameter("opiec_rule_signal", "instant")
        self.declare_parameter("opiec_probability_scale", 1.0)
        self.declare_parameter("opiec_probability_midpoint", 0.0)
        self.declare_parameter("opiec_probability_epsilon", 1e-6)
        self.declare_parameter("opiec_verbose", False)
        self.declare_parameter("opiec_output_root", str(Path(__file__).resolve().parents[1] / "opiec_outputs"))
        self.declare_parameter("opiec_package_name", "drone_rules")
        self.declare_parameter("opiec_query_source_name", "")
        self.declare_parameter("opiec_query_group_name", "")
        self.declare_parameter("opiec_query_start_sample_index", -1)
        self.declare_parameter("opiec_query_end_sample_index", -1)
        self.declare_parameter("opiec_query_sample_index", -1)
        self.declare_parameter("opiec_query_is_satisfied_filter", "all")

        self.threshold_m = float(self.get_parameter("threshold_m").value)
        self.window_sec = float(self.get_parameter("window_sec").value)
        self.sample_rate_hz = float(self.get_parameter("sample_rate_hz").value)
        self.persist_to_postgres = bool(self.get_parameter("persist_to_postgres").value)
        self.postgres_dsn = str(self.get_parameter("postgres_dsn").value)
        self.postgres_batch_size = int(self.get_parameter("postgres_batch_size").value)
        self.postgres_flush_interval_sec = float(
            self.get_parameter("postgres_flush_interval_sec").value
        )
        self.configured_stream_id = str(self.get_parameter("stream_id").value).strip()
        self.configured_run_id = str(
            self.get_parameter("monitor_run_id").value
        ).strip()
        self.export_to_nemo = bool(self.get_parameter("export_to_nemo").value)
        self.nemo_output_root = Path(str(self.get_parameter("nemo_output_root").value))
        self.nemo_package_name = str(self.get_parameter("nemo_package_name").value)
        self.nemo_export_interval_sec = float(
            self.get_parameter("nemo_export_interval_sec").value
        )
        self.bridge_to_opiec = bool(self.get_parameter("bridge_to_opiec").value)
        self.opiec_threshold = float(self.get_parameter("opiec_threshold").value)
        self.opiec_batch_size = int(self.get_parameter("opiec_batch_size").value)
        self.opiec_working_memory_size = int(
            self.get_parameter("opiec_working_memory_size").value
        )
        self.opiec_rule_signal = str(self.get_parameter("opiec_rule_signal").value)
        self.opiec_probability_scale = float(
            self.get_parameter("opiec_probability_scale").value
        )
        self.opiec_probability_midpoint = float(
            self.get_parameter("opiec_probability_midpoint").value
        )
        self.opiec_probability_epsilon = float(
            self.get_parameter("opiec_probability_epsilon").value
        )
        self.opiec_verbose = bool(self.get_parameter("opiec_verbose").value)
        self.opiec_output_root = Path(str(self.get_parameter("opiec_output_root").value))
        self.opiec_package_name = str(self.get_parameter("opiec_package_name").value)

        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be greater than 0.0")
        if self.persist_to_postgres and not self.postgres_dsn:
            raise ValueError("postgres_dsn must be set when persist_to_postgres is true")
        if self.export_to_nemo and not self.persist_to_postgres:
            raise ValueError("persist_to_postgres must be true when export_to_nemo is true")
        if not self.nemo_package_name.strip():
            raise ValueError("nemo_package_name must be a non-empty string")
        if self.nemo_export_interval_sec <= 0.0:
            raise ValueError("nemo_export_interval_sec must be greater than 0.0")

        self.sample_period_sec = 1.0 / self.sample_rate_hz
        self.window_steps = max(2, int(self.window_sec * self.sample_rate_hz))

        self.origin: Optional[jnp.ndarray] = None
        self.drone1: Optional[jnp.ndarray] = None
        self.drone2: Optional[jnp.ndarray] = None
        self._origin_received = False
        self._drone1_received = False
        self._drone2_received = False

        self.persistence = (
            AsyncMonitorPersistence.from_postgres(
                self.postgres_dsn,
                batch_size=self.postgres_batch_size,
                flush_interval_sec=self.postgres_flush_interval_sec,
            )
            if self.persist_to_postgres
            else None
        )
        monitor_kwargs = {}
        if self.configured_stream_id:
            monitor_kwargs["stream_id"] = self.configured_stream_id
        if self.configured_run_id:
            monitor_kwargs["run_id"] = self.configured_run_id
        if self.persistence is None:
            self.monitor = monitor_factory(
                self.threshold_m,
                self.window_steps,
                **monitor_kwargs,
            )
        else:
            self.monitor = monitor_factory(
                self.threshold_m,
                self.window_steps,
                persistence=self.persistence,
                **monitor_kwargs,
            )
        self.nemo_exporter = (
            NemoWorkspaceExporter(
                fact_source=self.persistence,
                output_root=self.nemo_output_root,
                package_name=self.nemo_package_name,
                stream_id=self.monitor.stream_id,
                run_id=self.monitor.run_id,
                export_interval_sec=self.nemo_export_interval_sec,
            )
            if self.export_to_nemo and self.persistence is not None
            else None
        )
        declaration_specs = build_declaration_specs(
            compiled_rules=self.monitor.compiled_rules,
            grouped_rules=self.monitor.grouped_rules,
            rule_signal=self.opiec_rule_signal,
        )
        self.opiec_integration = (
            StlOpiecIntegration(
                OpiecBridgeConfig(
                    threshold=self.opiec_threshold,
                    batch_size=self.opiec_batch_size,
                    working_memory_size=self.opiec_working_memory_size,
                    rule_signal=self.opiec_rule_signal,
                    scale=self.opiec_probability_scale,
                    midpoint=self.opiec_probability_midpoint,
                    epsilon=self.opiec_probability_epsilon,
                    verbose=self.opiec_verbose,
                ),
                audit_sink=self.persistence,
                run_id=self.monitor.run_id,
                package_output_root=self.opiec_output_root,
                package_name=self.opiec_package_name,
                stream_id=self.monitor.stream_id,
                declaration_specs=declaration_specs,
            )
            if self.bridge_to_opiec
            else None
        )
        self.opiec_package_status = (
            self.opiec_integration.get_package_status()
            if self.opiec_integration is not None
            else None
        )
        self.visualizer = visualizer

        self.origin_subscription = self.create_subscription(
            PoseStamped,
            "/origin/pose",
            self.origin_callback,
            10,
        )
        self.drone1_subscription = self.create_subscription(
            PoseStamped,
            "/Drone_1/pose",
            self.drone1_callback,
            10,
        )
        self.drone2_subscription = self.create_subscription(
            PoseStamped,
            "/Drone_2/pose",
            self.drone2_callback,
            10,
        )
        self.sample_timer = self.create_timer(self.sample_period_sec, self.sample_and_monitor)
        self.opiec_query_records_service = self.create_service(
            Trigger,
            "~/opiec_query_records",
            self._handle_opiec_query_records_service,
        )
        self.opiec_satisfaction_intervals_service = self.create_service(
            Trigger,
            "~/opiec_satisfaction_intervals",
            self._handle_opiec_satisfaction_intervals_service,
        )
        self.opiec_credible_intervals_service = self.create_service(
            Trigger,
            "~/opiec_credible_intervals_for_source",
            self._handle_opiec_credible_intervals_for_source_service,
        )
        self.opiec_explain_source_range_service = self.create_service(
            Trigger,
            "~/opiec_explain_source_range",
            self._handle_opiec_explain_source_range_service,
        )
        self.opiec_explain_group_failure_service = self.create_service(
            Trigger,
            "~/opiec_explain_group_failure",
            self._handle_opiec_explain_group_failure_service,
        )

        self.get_logger().info("STLCG++ / STLJAX distance monitor started.")
        self.get_logger().info(f"threshold_m={self.threshold_m}")
        self.get_logger().info(f"window_sec={self.window_sec}")
        self.get_logger().info(f"sample_rate_hz={self.sample_rate_hz}")
        self.get_logger().info(f"window_steps={self.window_steps}")
        self.get_logger().info(f"stream_id={self.monitor.stream_id}")
        self.get_logger().info(f"run_id={self.monitor.run_id}")
        self.get_logger().info("opiec_query_services=true")
        if self.persistence is not None:
            self.get_logger().info(
                "postgres_persistence=true "
                f"batch_size={self.postgres_batch_size} "
                f"flush_interval_sec={self.postgres_flush_interval_sec}"
            )
        if self.nemo_exporter is not None:
            self.get_logger().info(
                f"nemo_package_dir={self.nemo_exporter.layout.package_dir}"
            )
            self.get_logger().info(
                f"nemo_generated_facts_path={self.nemo_exporter.layout.generated_facts_path}"
            )
            self.get_logger().info(
                f"nemo_rules_path={self.nemo_exporter.layout.rules_path}"
            )
            self.get_logger().info(
                f"nemo_program_path={self.nemo_exporter.layout.program_path}"
            )
        if self.opiec_integration is not None:
            self.get_logger().info(
                "opiec_bridge=true "
                f"threshold={self.opiec_threshold} "
                f"batch_size={self.opiec_batch_size} "
                f"working_memory_size={self.opiec_working_memory_size} "
                f"rule_signal={self.opiec_rule_signal}"
            )
            if self.opiec_package_status is not None:
                self.get_logger().info(
                    f"opiec_package_dir={self.opiec_package_status.layout.package_dir}"
                )
                self.get_logger().info(
                    f"opiec_declarations_path={self.opiec_package_status.layout.declarations_path}"
                )
                if self.opiec_package_status.is_ready:
                    self.get_logger().info("opiec_package_ready=true")
                else:
                    for error in self.opiec_package_status.errors:
                        self.get_logger().error(error)
                    self.get_logger().error(
                        "oPIEC bridge startup blocked until the generated package is completed."
                    )
            if self.persistence is not None:
                self.get_logger().info("opiec_bridge_audit=true")
        if self.visualizer is not None:
            self.visualizer.render(
                compiled_rules=self.monitor.compiled_rules,
                combine_operator=self.monitor.combine_operator,
                result=None,
                status_message="waiting for pose topics",
                opiec_status_message=self._current_opiec_status_message(
                    collecting_message="waiting for pose topics"
                ),
            )
            self.get_logger().info(
                f"visualization_html={self.visualizer.artifacts.html_path}"
            )
            self.get_logger().info(
                f"visualization_svg={self.visualizer.artifacts.svg_path}"
            )

    @staticmethod
    def _pose_to_array(msg: PoseStamped) -> jnp.ndarray:
        p = msg.pose.position
        return jnp.array([p.x, p.y, p.z], dtype=jnp.float32)

    def origin_callback(self, msg: PoseStamped) -> None:
        self.origin = self._pose_to_array(msg)
        if not self._origin_received:
            self._origin_received = True
            self.get_logger().info("Received first pose on /Carter_1/pose")

    def drone1_callback(self, msg: PoseStamped) -> None:
        self.drone1 = self._pose_to_array(msg)
        if not self._drone1_received:
            self._drone1_received = True
            self.get_logger().info("Received first pose on /Drone_1/pose")

    def drone2_callback(self, msg: PoseStamped) -> None:
        self.drone2 = self._pose_to_array(msg)
        if not self._drone2_received:
            self._drone2_received = True
            self.get_logger().info("Received first pose on /Drone_2/pose")

    def sample_and_monitor(self) -> None:
        origin = self.origin
        drone1 = self.drone1
        drone2 = self.drone2

        if origin is None or drone1 is None or drone2 is None:
            self.get_logger().debug("Waiting for all configured pose topics...")
            return

        sample_time_ns = self.get_clock().now().nanoseconds
        result = self.monitor.add_sample(
            origin,
            drone1,
            drone2,
            sample_time_ns=sample_time_ns,
        )
        if self.nemo_exporter is not None:
            self.nemo_exporter.request_export()
        bridge_update = None
        opiec_credible_intervals = {}
        opiec_status_message = self._current_opiec_status_message()

        if not result.is_ready:
            if self.opiec_integration is not None:
                opiec_status_message = self._current_opiec_status_message(
                    collecting_message=(
                        f"collecting samples {result.collected_samples}/{result.window_steps}"
                    )
                )
            if self.visualizer is not None:
                self.visualizer.render(
                    compiled_rules=self.monitor.compiled_rules,
                    combine_operator=self.monitor.combine_operator,
                    result=result,
                    opiec_status_message=opiec_status_message,
                )
            self.get_logger().info(
                f"Collecting samples: {result.collected_samples}/{result.window_steps}"
            )
            return

        if self.opiec_integration is not None:
            bridge_update = self.opiec_integration.feed_monitor_result(
                result,
                stream_id=self.monitor.stream_id,
            )
            if bridge_update is not None:
                opiec_credible_intervals = self.get_all_opiec_credible_intervals()
            elif self.opiec_package_status is not None and not self.opiec_package_status.is_ready:
                opiec_status_message = self._current_opiec_status_message()
        if self.visualizer is not None:
            self.visualizer.render(
                compiled_rules=self.monitor.compiled_rules,
                combine_operator=self.monitor.combine_operator,
                result=result,
                opiec_update=bridge_update,
                opiec_credible_intervals=opiec_credible_intervals,
                opiec_status_message=opiec_status_message,
            )
        self._log_result(result, bridge_update=bridge_update)

    def _log_result(
        self,
        result: MonitorResult,
        *,
        bridge_update: Optional[OpiecBridgeUpdate] = None,
    ) -> None:
        lines = ["", "Instantaneous rule evaluations:"]

        for rule in result.rule_evaluations:
            lines.append(
                f"  {rule.label}: value={rule.current_value:.2f} m, "
                f"rho_now={rule.instant_robustness:.2f}"
            )

        lines.append("STLCG++ window robustness:")
        for rule in result.rule_evaluations:
            start, end = rule.interval
            lines.append(
                f"  {rule.label}, {rule.temporal_op}[{start},{end}]: "
                f"rho={rule.window_robustness:.2f}"
            )

        lines.append("Grouped formulas:")
        for group in result.group_evaluations:
            lines.append(
                f"  {group.name}: rules={group.rule_count}, "
                f"rho={group.window_robustness:.2f}, "
                f"ok_now={group.ok_now}, ok_window={group.ok_window}"
            )
        lines.append(
            f"sample_index={result.sample_index}, timestamp_ns={result.timestamp_ns}"
        )
        lines.append(f"ok_now={result.ok_now}, ok_window={result.ok_window}")
        if bridge_update is not None:
            lines.append("oPIEC bridge output:")
            for point in bridge_update.points:
                credible_intervals = self.get_opiec_credible_intervals(point.series_id)
                latest_interval_text = (
                    credible_intervals[-1] if credible_intervals else None
                )
                lines.append(
                    f"  {point.series_id}: p={point.probability:.4f}, "
                    f"latest_credible_interval={latest_interval_text}, "
                    f"credible_intervals={credible_intervals if credible_intervals else None}"
                )

        self.get_logger().info("\n".join(lines))

    def get_latest_belief(
        self,
        name: str,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        return self.monitor.get_latest_belief(name)

    def get_belief_at(
        self,
        name: str,
        timestamp_ns: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        return self.monitor.get_belief_at(name, timestamp_ns)

    def get_belief_series(
        self,
        name: str,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        return self.monitor.get_belief_series(
            name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
        )

    def get_belief_at_step(
        self,
        name: str,
        sample_index: int,
    ) -> Optional[RuleBeliefSnapshot | GroupBeliefSnapshot]:
        return self.monitor.get_belief_at_step(name, sample_index)

    def get_belief_series_by_step(
        self,
        name: str,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[RuleBeliefSnapshot | GroupBeliefSnapshot, ...]:
        return self.monitor.get_belief_series_by_step(
            name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_sample_at_step(self, sample_index: int) -> Optional[PersistedSample]:
        return self.monitor.get_sample_at_step(sample_index)

    def get_latest_opiec_update(self) -> Optional[OpiecBridgeUpdate]:
        if self.opiec_integration is None:
            return None
        return self.opiec_integration.get_latest_update()

    def get_latest_opiec_points(self) -> tuple[ProbabilisticPoint, ...]:
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_latest_points()

    def get_opiec_credible_intervals(self, series_id: str) -> tuple[tuple[int, int], ...]:
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_credible_intervals(series_id)

    def get_opiec_credible_intervals_for_source(
        self,
        source_name: str,
    ) -> tuple[tuple[int, int], ...]:
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_credible_intervals_for_source(source_name)

    def get_all_opiec_credible_intervals(self) -> dict[str, tuple[tuple[int, int], ...]]:
        if self.opiec_integration is None:
            return {}
        return self.opiec_integration.get_all_credible_intervals()

    def get_opiec_declaration_records(self):
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_declaration_records()

    def get_opiec_query_records(
        self,
        source_name: str,
        *,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ):
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_query_records(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_opiec_satisfaction_intervals(
        self,
        source_name: str,
        *,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
        is_satisfied: Optional[bool] = None,
    ):
        if self.opiec_integration is None:
            return ()
        return self.opiec_integration.get_satisfaction_intervals(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
            is_satisfied=is_satisfied,
        )

    def explain_opiec_source_range(
        self,
        source_name: str,
        *,
        start_sample_index: int,
        end_sample_index: int,
    ):
        if self.opiec_integration is None:
            return None
        return self.opiec_integration.explain_source_range(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def explain_opiec_group_failure(
        self,
        group_name: str,
        *,
        sample_index: int,
    ):
        if self.opiec_integration is None:
            return None
        return self.opiec_integration.explain_group_failure(
            group_name,
            sample_index=sample_index,
        )

    def get_opiec_package_status(self):
        return self.opiec_package_status

    def get_latest_persisted_opiec_point(
        self,
        series_id: str,
    ) -> Optional[PersistedOpiecPoint]:
        if self.persistence is None:
            return None
        return self.persistence.get_latest_opiec_point(self.monitor.run_id, series_id)

    def get_persisted_opiec_point_series(
        self,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecPoint, ...]:
        if self.persistence is None:
            return ()
        return self.persistence.get_opiec_point_series(
            self.monitor.run_id,
            series_id=series_id,
            source_name=source_name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def get_latest_persisted_opiec_intervals(
        self,
        series_id: str,
    ) -> tuple[PersistedOpiecInterval, ...]:
        if self.persistence is None:
            return ()
        return self.persistence.get_latest_opiec_intervals(self.monitor.run_id, series_id)

    def get_persisted_opiec_interval_series(
        self,
        *,
        series_id: Optional[str] = None,
        source_name: Optional[str] = None,
        start_time_ns: Optional[int] = None,
        end_time_ns: Optional[int] = None,
        start_sample_index: Optional[int] = None,
        end_sample_index: Optional[int] = None,
    ) -> tuple[PersistedOpiecInterval, ...]:
        if self.persistence is None:
            return ()
        return self.persistence.get_opiec_interval_series(
            self.monitor.run_id,
            series_id=series_id,
            source_name=source_name,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )

    def _current_opiec_status_message(
        self,
        *,
        collecting_message: str | None = None,
    ) -> str:
        if self.opiec_integration is None:
            return "oPIEC bridge disabled"
        if self.opiec_package_status is not None and not self.opiec_package_status.is_ready:
            return (
                "oPIEC bridge blocked: complete "
                f"{self.opiec_output_root.name}/{self.opiec_package_name} package files"
            )
        if collecting_message is not None:
            return collecting_message
        return "oPIEC bridge ready"

    def _handle_opiec_query_records_service(
        self,
        _request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        source_name = self._required_query_string_parameter(
            "opiec_query_source_name",
            response,
            label="source name",
        )
        if source_name is None:
            return response
        if not self._ensure_opiec_query_available(response):
            return response
        is_satisfied_valid, is_satisfied = self._query_is_satisfied_filter(response)
        if not is_satisfied_valid:
            return response

        payload = {
            "run_id": self.monitor.run_id,
            "stream_id": self.monitor.stream_id,
            "source_name": source_name,
            "records": self.get_opiec_query_records(
                source_name,
                start_sample_index=self._optional_query_int_parameter(
                    "opiec_query_start_sample_index"
                ),
                end_sample_index=self._optional_query_int_parameter(
                    "opiec_query_end_sample_index"
                ),
            ),
        }
        return self._set_json_response(response, payload)

    def _handle_opiec_satisfaction_intervals_service(
        self,
        _request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        source_name = self._required_query_string_parameter(
            "opiec_query_source_name",
            response,
            label="source name",
        )
        if source_name is None:
            return response
        if not self._ensure_opiec_query_available(response):
            return response

        payload = {
            "run_id": self.monitor.run_id,
            "stream_id": self.monitor.stream_id,
            "source_name": source_name,
            "intervals": self.get_opiec_satisfaction_intervals(
                source_name,
                start_sample_index=self._optional_query_int_parameter(
                    "opiec_query_start_sample_index"
                ),
                end_sample_index=self._optional_query_int_parameter(
                    "opiec_query_end_sample_index"
                ),
                is_satisfied=is_satisfied,
            ),
        }
        return self._set_json_response(response, payload)

    def _handle_opiec_credible_intervals_for_source_service(
        self,
        _request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        source_name = self._required_query_string_parameter(
            "opiec_query_source_name",
            response,
            label="source name",
        )
        if source_name is None:
            return response
        if not self._ensure_opiec_query_available(response):
            return response

        payload = {
            "run_id": self.monitor.run_id,
            "stream_id": self.monitor.stream_id,
            "source_name": source_name,
            "credible_intervals": self.get_opiec_credible_intervals_for_source(source_name),
        }
        return self._set_json_response(response, payload)

    def _handle_opiec_explain_source_range_service(
        self,
        _request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        source_name = self._required_query_string_parameter(
            "opiec_query_source_name",
            response,
            label="source name",
        )
        if source_name is None:
            return response
        if not self._ensure_opiec_query_available(response):
            return response

        start_sample_index = self._required_non_negative_query_int_parameter(
            "opiec_query_start_sample_index",
            response,
            label="start sample index",
        )
        if start_sample_index is None:
            return response
        end_sample_index = self._required_non_negative_query_int_parameter(
            "opiec_query_end_sample_index",
            response,
            label="end sample index",
        )
        if end_sample_index is None:
            return response

        explanation = self.explain_opiec_source_range(
            source_name,
            start_sample_index=start_sample_index,
            end_sample_index=end_sample_index,
        )
        if explanation is None:
            response.success = False
            response.message = (
                f'No oPIEC source-range explanation available for "{source_name}" '
                f"in [{start_sample_index}, {end_sample_index}]"
            )
            return response
        return self._set_json_response(
            response,
            {
                "run_id": self.monitor.run_id,
                "stream_id": self.monitor.stream_id,
                "explanation": explanation,
            },
        )

    def _handle_opiec_explain_group_failure_service(
        self,
        _request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        group_name = self._required_query_string_parameter(
            "opiec_query_group_name",
            response,
            label="group name",
        )
        if group_name is None:
            return response
        if not self._ensure_opiec_query_available(response):
            return response

        sample_index = self._required_non_negative_query_int_parameter(
            "opiec_query_sample_index",
            response,
            label="sample index",
        )
        if sample_index is None:
            return response

        explanation = self.explain_opiec_group_failure(
            group_name,
            sample_index=sample_index,
        )
        if explanation is None:
            response.success = False
            response.message = (
                f'No oPIEC group-failure explanation available for "{group_name}" '
                f"at sample_index={sample_index}"
            )
            return response
        return self._set_json_response(
            response,
            {
                "run_id": self.monitor.run_id,
                "stream_id": self.monitor.stream_id,
                "explanation": explanation,
            },
        )

    def _ensure_opiec_query_available(self, response: Trigger.Response) -> bool:
        if self.opiec_integration is None:
            response.success = False
            response.message = "oPIEC bridge is disabled"
            return False
        return True

    def _required_query_string_parameter(
        self,
        parameter_name: str,
        response: Trigger.Response,
        *,
        label: str,
    ) -> str | None:
        value = str(self.get_parameter(parameter_name).value).strip()
        if value:
            return value
        response.success = False
        response.message = f'Set ROS parameter "{parameter_name}" to the {label} before calling this service'
        return None

    def _optional_query_int_parameter(self, parameter_name: str) -> Optional[int]:
        value = int(self.get_parameter(parameter_name).value)
        return None if value < 0 else value

    def _required_non_negative_query_int_parameter(
        self,
        parameter_name: str,
        response: Trigger.Response,
        *,
        label: str,
    ) -> int | None:
        value = int(self.get_parameter(parameter_name).value)
        if value >= 0:
            return value
        response.success = False
        response.message = f'Set ROS parameter "{parameter_name}" to a non-negative {label} before calling this service'
        return None

    def _query_is_satisfied_filter(
        self,
        response: Trigger.Response,
    ) -> tuple[bool, Optional[bool]]:
        raw_value = str(self.get_parameter("opiec_query_is_satisfied_filter").value).strip().lower()
        if raw_value in {"", "all"}:
            return True, None
        if raw_value in {"true", "satisfied", "yes", "1"}:
            return True, True
        if raw_value in {"false", "unsatisfied", "no", "0"}:
            return True, False
        response.success = False
        response.message = (
            'ROS parameter "opiec_query_is_satisfied_filter" must be one of: '
            "all, true, false"
        )
        return False, None

    def _set_json_response(
        self,
        response: Trigger.Response,
        payload: object,
    ) -> Trigger.Response:
        response.success = True
        response.message = json.dumps(
            self._json_ready(payload),
            indent=2,
            sort_keys=True,
        )
        return response

    @classmethod
    def _json_ready(cls, value: object) -> object:
        if is_dataclass(value):
            return {key: cls._json_ready(item) for key, item in asdict(value).items()}
        if isinstance(value, dict):
            return {str(key): cls._json_ready(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls._json_ready(item) for item in value]
        return value

    def destroy_node(self):
        self.monitor.close()
        if self.nemo_exporter is not None:
            self.nemo_exporter.request_export()
            self.nemo_exporter.close()
        if self.persistence is not None:
            self.persistence.close()
        return super().destroy_node()
