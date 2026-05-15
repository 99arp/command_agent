from __future__ import annotations

from typing import Callable, Optional

import jax.numpy as jnp
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node

from stl_monitor import (
    DistanceMonitor,
    GroupBeliefSnapshot,
    MonitorResult,
    RuleBeliefSnapshot,
    STLDistanceMonitor,
)
from stl_persistence import AsyncMonitorPersistence, PersistedSample
from stl_visualizer import STLRuntimeVisualizer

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

        self.threshold_m = float(self.get_parameter("threshold_m").value)
        self.window_sec = float(self.get_parameter("window_sec").value)
        self.sample_rate_hz = float(self.get_parameter("sample_rate_hz").value)
        self.persist_to_postgres = bool(self.get_parameter("persist_to_postgres").value)
        self.postgres_dsn = str(self.get_parameter("postgres_dsn").value)
        self.postgres_batch_size = int(self.get_parameter("postgres_batch_size").value)
        self.postgres_flush_interval_sec = float(
            self.get_parameter("postgres_flush_interval_sec").value
        )

        if self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be greater than 0.0")
        if self.persist_to_postgres and not self.postgres_dsn:
            raise ValueError("postgres_dsn must be set when persist_to_postgres is true")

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
        if self.persistence is None:
            self.monitor = monitor_factory(self.threshold_m, self.window_steps)
        else:
            self.monitor = monitor_factory(
                self.threshold_m,
                self.window_steps,
                persistence=self.persistence,
            )
        self.visualizer = visualizer

        self.origin_subscription = self.create_subscription(
            PoseStamped,
            "/Carter_1/pose",
            self.origin_callback,
            10,
        )
        self.drone1_subscription = self.create_subscription(
            PoseStamped,
            "/Person_1/pose",
            self.drone1_callback,
            10,
        )
        self.drone2_subscription = self.create_subscription(
            PoseStamped,
            "/Person_2/pose",
            self.drone2_callback,
            10,
        )
        self.sample_timer = self.create_timer(self.sample_period_sec, self.sample_and_monitor)

        self.get_logger().info("STLCG++ / STLJAX distance monitor started.")
        self.get_logger().info(f"threshold_m={self.threshold_m}")
        self.get_logger().info(f"window_sec={self.window_sec}")
        self.get_logger().info(f"sample_rate_hz={self.sample_rate_hz}")
        self.get_logger().info(f"window_steps={self.window_steps}")
        self.get_logger().info(f"stream_id={self.monitor.stream_id}")
        self.get_logger().info(f"run_id={self.monitor.run_id}")
        if self.persistence is not None:
            self.get_logger().info(
                "postgres_persistence=true "
                f"batch_size={self.postgres_batch_size} "
                f"flush_interval_sec={self.postgres_flush_interval_sec}"
            )
        if self.visualizer is not None:
            self.visualizer.render(
                compiled_rules=self.monitor.compiled_rules,
                combine_operator=self.monitor.combine_operator,
                result=None,
                status_message="waiting for pose topics",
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
        if self.visualizer is not None:
            self.visualizer.render(
                compiled_rules=self.monitor.compiled_rules,
                combine_operator=self.monitor.combine_operator,
                result=result,
            )

        if not result.is_ready:
            self.get_logger().info(
                f"Collecting samples: {result.collected_samples}/{result.window_steps}"
            )
            return

        self._log_result(result)

    def _log_result(self, result: MonitorResult) -> None:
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

    def destroy_node(self):
        self.monitor.close()
        if self.persistence is not None:
            self.persistence.close()
        return super().destroy_node()
