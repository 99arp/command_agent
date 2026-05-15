from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Sequence

from .monitor import STLDistanceMonitor


@dataclass(frozen=True)
class ScenarioSegment:
    height_m: float
    duration_sec: float


@dataclass(frozen=True)
class ScenarioConfig:
    sample_rate_hz: float
    frame_id: str
    origin_topic: str
    drone1_topic: str
    drone2_topic: str
    human_topic: str
    sar_detection_topic: str
    sar_command_topic: str
    origin_position: tuple[float, float, float]
    drone1_offset_xy: tuple[float, float]
    drone2_offset_xy: tuple[float, float]
    drone2_height_offset_m: float
    human_start_position: tuple[float, float, float]
    sar_enabled: bool
    sar_candidate_id: str
    sar_candidate_label: str
    sar_candidate_position: tuple[float, float, float]
    sar_initial_detection_segment_index: int
    sar_initial_detection_confidence: float
    sar_verification_detection_confidence: float
    sar_verify_speed_mps: float
    sar_human_speed_mps: float
    sar_position_tolerance_m: float
    repeat: bool
    segments: tuple[ScenarioSegment, ...]

    @property
    def publish_period_sec(self) -> float:
        return 1.0 / self.sample_rate_hz


@dataclass(frozen=True)
class DetectionEvent:
    drone_id: str
    candidate_id: str
    confidence: float
    position: tuple[float, float, float]
    label: str


@dataclass(frozen=True)
class ScenarioFrame:
    origin_position: tuple[float, float, float]
    drone1_position: tuple[float, float, float]
    drone2_position: tuple[float, float, float]
    human_position: tuple[float, float, float]
    detections: tuple[DetectionEvent, ...] = ()


@dataclass(frozen=True)
class ScenarioStepResult:
    frame: ScenarioFrame
    completed: bool
    restarted: bool = False


def _parse_vector(text: str, *, expected_size: int) -> tuple[float, ...]:
    parts = tuple(part.strip() for part in text.split(","))
    if len(parts) != expected_size:
        raise argparse.ArgumentTypeError(
            f"expected {expected_size} comma-separated values, got `{text}`"
        )
    try:
        return tuple(float(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"unable to parse `{text}` as {expected_size} floats"
        ) from exc


def parse_segment(text: str) -> ScenarioSegment:
    parts = tuple(part.strip() for part in text.split(":", maxsplit=1))
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            "segment values must use HEIGHT:DURATION format, for example `15:3`"
        )
    try:
        height_m = float(parts[0])
        duration_sec = float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"unable to parse `{text}` as HEIGHT:DURATION"
        ) from exc
    if duration_sec <= 0.0:
        raise argparse.ArgumentTypeError("segment durations must be greater than 0.0")
    return ScenarioSegment(height_m=height_m, duration_sec=duration_sec)


def _parse_vector2(text: str) -> tuple[float, float]:
    return tuple(_parse_vector(text, expected_size=2))  # type: ignore[return-value]


def _parse_vector3(text: str) -> tuple[float, float, float]:
    return tuple(_parse_vector(text, expected_size=3))  # type: ignore[return-value]


def _move_towards(
    current: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    max_distance: float,
) -> tuple[float, float, float]:
    if max_distance <= 0.0:
        return current
    delta = tuple(target_item - current_item for current_item, target_item in zip(current, target))
    distance = math.sqrt(sum(component * component for component in delta))
    if distance <= max_distance or distance == 0.0:
        return target
    scale = max_distance / distance
    return tuple(current_item + component * scale for current_item, component in zip(current, delta))


def _distance(
    lhs: tuple[float, float, float],
    rhs: tuple[float, float, float],
) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(lhs, rhs)))


def _select_hover_height(lower_bound_m: float, upper_bound_m: float | None) -> float:
    if upper_bound_m is None or upper_bound_m <= lower_bound_m:
        return round(lower_bound_m + 5.0, 3)
    return round((lower_bound_m + upper_bound_m) / 2.0, 3)


def _select_peak_height(
    primary_ceiling_m: float | None,
    relaxed_ceiling_m: float | None,
    hover_height_m: float,
) -> float:
    if primary_ceiling_m is None:
        return round(max(hover_height_m + 10.0, 20.0), 3)
    if relaxed_ceiling_m is not None and relaxed_ceiling_m > primary_ceiling_m:
        candidate = (primary_ceiling_m + relaxed_ceiling_m) / 2.0
    else:
        candidate = max(primary_ceiling_m + 5.0, hover_height_m + 5.0)
    if candidate <= primary_ceiling_m:
        candidate = primary_ceiling_m + 1.0
    return round(candidate, 3)


def derive_default_heights(
    *,
    threshold_m: float = 100.0,
    rules_path: str | Path | None = None,
) -> tuple[float, float]:
    monitor = STLDistanceMonitor(
        threshold_m=threshold_m,
        window_steps=2,
        rules_path=rules_path,
    )
    try:
        height_rules = tuple(
            rule for rule in monitor.compiled_rules if rule.kind == "height"
        )
    finally:
        monitor.close()

    lower_bounds = sorted({rule.threshold for rule in height_rules if rule.op == ">"})
    upper_bounds = sorted({rule.threshold for rule in height_rules if rule.op == "<"})

    lower_bound_m = lower_bounds[-1] if lower_bounds else 0.0
    primary_ceiling_m = upper_bounds[0] if upper_bounds else None
    relaxed_ceiling_m = next(
        (
            threshold
            for threshold in upper_bounds
            if primary_ceiling_m is not None and threshold > primary_ceiling_m
        ),
        None,
    )

    hover_height_m = _select_hover_height(lower_bound_m, primary_ceiling_m)
    peak_height_m = _select_peak_height(
        primary_ceiling_m=primary_ceiling_m,
        relaxed_ceiling_m=relaxed_ceiling_m,
        hover_height_m=hover_height_m,
    )
    return hover_height_m, peak_height_m


def build_default_segments(
    *,
    threshold_m: float = 100.0,
    rules_path: str | Path | None = None,
    ground_height_m: float = 0.0,
    ground_duration_sec: float = 2.0,
    hover_duration_sec: float = 6.0,
    peak_duration_sec: float = 3.0,
    recovery_duration_sec: float | None = None,
    return_duration_sec: float = 2.0,
    hover_height_m: float | None = None,
    peak_height_m: float | None = None,
    recovery_height_m: float | None = None,
) -> tuple[ScenarioSegment, ...]:
    derived_hover_height_m, derived_peak_height_m = derive_default_heights(
        threshold_m=threshold_m,
        rules_path=rules_path,
    )
    resolved_hover_height_m = (
        derived_hover_height_m if hover_height_m is None else hover_height_m
    )
    resolved_recovery_height_m = (
        resolved_hover_height_m if recovery_height_m is None else recovery_height_m
    )
    resolved_recovery_duration_sec = (
        hover_duration_sec if recovery_duration_sec is None else recovery_duration_sec
    )
    return (
        ScenarioSegment(height_m=ground_height_m, duration_sec=ground_duration_sec),
        ScenarioSegment(
            height_m=resolved_hover_height_m,
            duration_sec=hover_duration_sec,
        ),
        ScenarioSegment(
            height_m=derived_peak_height_m if peak_height_m is None else peak_height_m,
            duration_sec=peak_duration_sec,
        ),
        ScenarioSegment(
            height_m=resolved_recovery_height_m,
            duration_sec=resolved_recovery_duration_sec,
        ),
        ScenarioSegment(height_m=ground_height_m, duration_sec=return_duration_sec),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Publish a configurable end-to-end scenario for the STL monitor. "
            "By default the height profile is derived from stl_rules/drone_rules.yaml, "
            "and the publisher also simulates the human pose and SAR detections."
        )
    )
    parser.add_argument("--sample-rate-hz", type=float, default=10.0)
    parser.add_argument("--threshold-m", type=float, default=100.0)
    parser.add_argument("--distance-margin-m", type=float, default=20.0)
    parser.add_argument("--rules-path", type=Path, default=None)
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--origin-topic", default="/origin/pose")
    parser.add_argument("--drone1-topic", default="/Drone_1/pose")
    parser.add_argument("--drone2-topic", default="/Drone_2/pose")
    parser.add_argument("--human-topic", default="/human/pose")
    parser.add_argument(
        "--sar-detection-topic",
        default="/stlcg_distance_monitor/sar_detections",
    )
    parser.add_argument(
        "--sar-command-topic",
        default="/stlcg_distance_monitor/sar_commands",
    )
    parser.add_argument("--origin", type=_parse_vector3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--drone1-offset", type=_parse_vector2, default=None)
    parser.add_argument("--drone2-offset", type=_parse_vector2, default=None)
    parser.add_argument("--drone2-height-offset-m", type=float, default=0.0)
    parser.add_argument("--human-start", type=_parse_vector3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--disable-sar", action="store_true")
    parser.add_argument("--sar-candidate-id", default="target-alpha")
    parser.add_argument("--sar-candidate-label", default="target")
    parser.add_argument(
        "--sar-candidate-position",
        type=_parse_vector3,
        default=(60.0, 10.0, 0.0),
    )
    parser.add_argument("--sar-initial-detection-segment-index", type=int, default=1)
    parser.add_argument("--sar-initial-detection-confidence", type=float, default=0.65)
    parser.add_argument(
        "--sar-verification-detection-confidence",
        type=float,
        default=0.85,
    )
    parser.add_argument("--sar-verify-speed-mps", type=float, default=40.0)
    parser.add_argument("--sar-human-speed-mps", type=float, default=15.0)
    parser.add_argument("--sar-position-tolerance-m", type=float, default=3.0)
    parser.add_argument("--ground-height-m", type=float, default=0.0)
    parser.add_argument("--hover-height-m", type=float, default=None)
    parser.add_argument("--peak-height-m", type=float, default=None)
    parser.add_argument("--ground-duration-sec", type=float, default=2.0)
    parser.add_argument("--hover-duration-sec", type=float, default=6.0)
    parser.add_argument("--peak-duration-sec", type=float, default=3.0)
    parser.add_argument("--recovery-duration-sec", type=float, default=None)
    parser.add_argument("--return-duration-sec", type=float, default=2.0)
    parser.add_argument("--recovery-height-m", type=float, default=None)
    parser.add_argument(
        "--segment",
        action="append",
        type=parse_segment,
        default=None,
        help=(
            "Override the default sequence with repeated HEIGHT:DURATION values, "
            "for example `--segment 0:2 --segment 15:3 --segment 35:3 --segment 0:2`."
        ),
    )
    parser.add_argument("--repeat", action="store_true")
    return parser


def build_config_from_args(args: argparse.Namespace) -> ScenarioConfig:
    if args.sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be greater than 0.0")
    if args.distance_margin_m < 0.0:
        raise ValueError("distance_margin_m must be greater than or equal to 0.0")
    if args.sar_initial_detection_confidence < 0.0 or args.sar_initial_detection_confidence > 1.0:
        raise ValueError("sar_initial_detection_confidence must be between 0.0 and 1.0")
    if (
        args.sar_verification_detection_confidence < 0.0
        or args.sar_verification_detection_confidence > 1.0
    ):
        raise ValueError(
            "sar_verification_detection_confidence must be between 0.0 and 1.0"
        )
    if args.sar_verify_speed_mps <= 0.0:
        raise ValueError("sar_verify_speed_mps must be greater than 0.0")
    if args.sar_human_speed_mps <= 0.0:
        raise ValueError("sar_human_speed_mps must be greater than 0.0")
    if args.sar_position_tolerance_m <= 0.0:
        raise ValueError("sar_position_tolerance_m must be greater than 0.0")

    if args.segment:
        segments = tuple(args.segment)
    else:
        durations = (
            args.ground_duration_sec,
            args.hover_duration_sec,
            args.peak_duration_sec,
            args.recovery_duration_sec,
            args.return_duration_sec,
        )
        if any(duration is not None and duration <= 0.0 for duration in durations):
            raise ValueError("all default segment durations must be greater than 0.0")
        segments = build_default_segments(
            threshold_m=args.threshold_m,
            rules_path=args.rules_path,
            ground_height_m=args.ground_height_m,
            ground_duration_sec=args.ground_duration_sec,
            hover_duration_sec=args.hover_duration_sec,
            peak_duration_sec=args.peak_duration_sec,
            recovery_duration_sec=args.recovery_duration_sec,
            return_duration_sec=args.return_duration_sec,
            hover_height_m=args.hover_height_m,
            peak_height_m=args.peak_height_m,
            recovery_height_m=args.recovery_height_m,
        )
    if (
        args.sar_initial_detection_segment_index < 0
        or args.sar_initial_detection_segment_index >= len(segments)
    ):
        raise ValueError(
            "sar_initial_detection_segment_index must refer to an existing segment"
        )

    lateral_distance_m = args.threshold_m + args.distance_margin_m
    drone1_offset_xy = (
        args.drone1_offset if args.drone1_offset is not None else (lateral_distance_m, 0.0)
    )
    drone2_offset_xy = (
        args.drone2_offset
        if args.drone2_offset is not None
        else (-lateral_distance_m, 0.0)
    )

    return ScenarioConfig(
        sample_rate_hz=args.sample_rate_hz,
        frame_id=args.frame_id,
        origin_topic=args.origin_topic,
        drone1_topic=args.drone1_topic,
        drone2_topic=args.drone2_topic,
        human_topic=args.human_topic,
        sar_detection_topic=args.sar_detection_topic,
        sar_command_topic=args.sar_command_topic,
        origin_position=args.origin,
        drone1_offset_xy=drone1_offset_xy,
        drone2_offset_xy=drone2_offset_xy,
        drone2_height_offset_m=args.drone2_height_offset_m,
        human_start_position=args.human_start,
        sar_enabled=not args.disable_sar,
        sar_candidate_id=args.sar_candidate_id,
        sar_candidate_label=args.sar_candidate_label,
        sar_candidate_position=args.sar_candidate_position,
        sar_initial_detection_segment_index=args.sar_initial_detection_segment_index,
        sar_initial_detection_confidence=args.sar_initial_detection_confidence,
        sar_verification_detection_confidence=args.sar_verification_detection_confidence,
        sar_verify_speed_mps=args.sar_verify_speed_mps,
        sar_human_speed_mps=args.sar_human_speed_mps,
        sar_position_tolerance_m=args.sar_position_tolerance_m,
        repeat=args.repeat,
        segments=segments,
    )


class ScenarioController:
    def __init__(self, config: ScenarioConfig):
        self.config = config
        self.segment_index = 0
        self.segment_step = 0
        self.segment_sample_counts = tuple(
            max(1, int(round(segment.duration_sec * config.sample_rate_hz)))
            for segment in config.segments
        )
        self.drone2_target_position: tuple[float, float, float] | None = None
        self.drone2_xy_position = self._base_drone2_xy()
        self.human_position = config.human_start_position
        self.human_target_position: tuple[float, float, float] | None = None
        self.initial_detection_sent = False
        self.verification_detection_sent = False

    def current_segment(self) -> ScenarioSegment:
        return self.config.segments[self.segment_index]

    def current_frame(self) -> ScenarioFrame:
        segment = self.current_segment()
        origin_x_m, origin_y_m, origin_z_m = self.config.origin_position
        drone1_position = (
            origin_x_m + self.config.drone1_offset_xy[0],
            origin_y_m + self.config.drone1_offset_xy[1],
            segment.height_m,
        )
        default_drone2_position = (
            origin_x_m + self.config.drone2_offset_xy[0],
            origin_y_m + self.config.drone2_offset_xy[1],
            segment.height_m + self.config.drone2_height_offset_m,
        )
        if self.drone2_target_position is not None:
            target_position = (
                self.drone2_target_position[0],
                self.drone2_target_position[1],
                default_drone2_position[2],
            )
            drone2_position = _move_towards(
                (
                    self.drone2_xy_position[0],
                    self.drone2_xy_position[1],
                    default_drone2_position[2],
                ),
                target_position,
                max_distance=self.config.sar_verify_speed_mps / self.config.sample_rate_hz,
            )
            self.drone2_xy_position = (
                drone2_position[0],
                drone2_position[1],
            )
        else:
            self.drone2_xy_position = self._base_drone2_xy()
            drone2_position = (
                self.drone2_xy_position[0],
                self.drone2_xy_position[1],
                default_drone2_position[2],
            )
        if self.human_target_position is not None:
            self.human_position = _move_towards(
                self.human_position,
                self.human_target_position,
                max_distance=self.config.sar_human_speed_mps / self.config.sample_rate_hz,
            )

        detections: list[DetectionEvent] = []
        if (
            self.config.sar_enabled
            and not self.initial_detection_sent
            and self.segment_index == self.config.sar_initial_detection_segment_index
        ):
            detections.append(
                DetectionEvent(
                    drone_id="drone1",
                    candidate_id=self.config.sar_candidate_id,
                    confidence=self.config.sar_initial_detection_confidence,
                    position=self.config.sar_candidate_position,
                    label=self.config.sar_candidate_label,
                )
            )
            self.initial_detection_sent = True
        if (
            self.config.sar_enabled
            and self.drone2_target_position is not None
            and not self.verification_detection_sent
            and _distance(drone2_position, self._candidate_flight_position(default_drone2_position[2]))
            <= self.config.sar_position_tolerance_m
        ):
            detections.append(
                DetectionEvent(
                    drone_id="drone2",
                    candidate_id=self.config.sar_candidate_id,
                    confidence=self.config.sar_verification_detection_confidence,
                    position=self.config.sar_candidate_position,
                    label=self.config.sar_candidate_label,
                )
            )
            self.verification_detection_sent = True

        return ScenarioFrame(
            origin_position=(origin_x_m, origin_y_m, origin_z_m),
            drone1_position=drone1_position,
            drone2_position=drone2_position,
            human_position=self.human_position,
            detections=tuple(detections),
        )

    def step(self) -> ScenarioStepResult:
        frame = self.current_frame()
        self.segment_step += 1
        if self.segment_step < self.segment_sample_counts[self.segment_index]:
            return ScenarioStepResult(frame=frame, completed=False)

        self.segment_step = 0
        self.segment_index += 1
        if self.segment_index < len(self.config.segments):
            return ScenarioStepResult(frame=frame, completed=False)
        if self.config.repeat:
            self._reset_for_repeat()
            return ScenarioStepResult(frame=frame, completed=False, restarted=True)
        return ScenarioStepResult(frame=frame, completed=True)

    def apply_command_json(self, payload: str) -> None:
        if not self.config.sar_enabled:
            return
        decoded = json.loads(payload)
        if not isinstance(decoded, dict):
            raise ValueError("SAR command payload must decode to a JSON object.")
        position_value = decoded.get("position")
        if not isinstance(position_value, (list, tuple)) or len(position_value) != 3:
            raise ValueError("SAR command payload requires a 3-element `position` array.")
        position = (
            float(position_value[0]),
            float(position_value[1]),
            float(position_value[2]),
        )
        actor_id = str(decoded.get("actor_id", ""))
        action = str(decoded.get("action", ""))
        if actor_id == "drone2" and action == "verify_candidate":
            self.drone2_target_position = position
        elif action == "dispatch_human":
            self.human_target_position = position

    def _reset_for_repeat(self) -> None:
        self.segment_index = 0
        self.segment_step = 0
        self.drone2_target_position = None
        self.drone2_xy_position = self._base_drone2_xy()
        self.human_position = self.config.human_start_position
        self.human_target_position = None
        self.initial_detection_sent = False
        self.verification_detection_sent = False

    def _candidate_flight_position(
        self,
        drone_altitude_m: float,
    ) -> tuple[float, float, float]:
        return (
            self.config.sar_candidate_position[0],
            self.config.sar_candidate_position[1],
            drone_altitude_m,
        )

    def _base_drone2_xy(self) -> tuple[float, float]:
        origin_x_m, origin_y_m, _ = self.config.origin_position
        return (
            origin_x_m + self.config.drone2_offset_xy[0],
            origin_y_m + self.config.drone2_offset_xy[1],
        )


def _run_ros_publisher(config: ScenarioConfig) -> int:
    try:
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from std_msgs.msg import String
    except ImportError as exc:  # pragma: no cover - depends on ROS runtime
        raise ImportError(
            "ROS2 Python dependencies are required to run the scenario publisher."
        ) from exc

    class ScenarioPosePublisher(Node):  # pragma: no cover - exercised in ROS
        def __init__(self) -> None:
            super().__init__("stl_e2e_pose_publisher")
            self.controller = ScenarioController(config)
            self.origin_publisher = self.create_publisher(
                PoseStamped,
                config.origin_topic,
                10,
            )
            self.drone1_publisher = self.create_publisher(
                PoseStamped,
                config.drone1_topic,
                10,
            )
            self.drone2_publisher = self.create_publisher(
                PoseStamped,
                config.drone2_topic,
                10,
            )
            self.human_publisher = self.create_publisher(
                PoseStamped,
                config.human_topic,
                10,
            )
            self.sar_detection_publisher = self.create_publisher(
                String,
                config.sar_detection_topic,
                10,
            )
            self.sar_command_subscription = self.create_subscription(
                String,
                config.sar_command_topic,
                self.command_callback,
                10,
            )
            self.timer = self.create_timer(
                config.publish_period_sec,
                self.publish_current_segment,
            )
            self.get_logger().info(
                "starting end-to-end scenario with segments=%s"
                % [
                    {
                        "height_m": segment.height_m,
                        "duration_sec": segment.duration_sec,
                    }
                    for segment in config.segments
                ]
            )
            self.get_logger().info(
                "topics origin=%s drone1=%s drone2=%s human=%s sar_detections=%s sar_commands=%s"
                % (
                    config.origin_topic,
                    config.drone1_topic,
                    config.drone2_topic,
                    config.human_topic,
                    config.sar_detection_topic,
                    config.sar_command_topic,
                )
            )
            self._log_segment_start()

        def _build_pose(self, x_m: float, y_m: float, z_m: float) -> PoseStamped:
            msg = PoseStamped()
            msg.header.frame_id = config.frame_id
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x = float(x_m)
            msg.pose.position.y = float(y_m)
            msg.pose.position.z = float(z_m)
            msg.pose.orientation.w = 1.0
            return msg

        def _log_segment_start(self) -> None:
            segment = config.segments[self.controller.segment_index]
            self.get_logger().info(
                "segment %d/%d height=%.2f duration=%.2fs"
                % (
                    self.controller.segment_index + 1,
                    len(config.segments),
                    segment.height_m,
                    segment.duration_sec,
                )
            )

        def command_callback(self, msg: String) -> None:
            try:
                self.controller.apply_command_json(msg.data)
            except (ValueError, json.JSONDecodeError) as exc:
                self.get_logger().error(f"invalid SAR command payload: {exc}")

        def publish_current_segment(self) -> None:
            step_result = self.controller.step()
            frame = step_result.frame
            self.origin_publisher.publish(
                self._build_pose(*frame.origin_position)
            )
            self.drone1_publisher.publish(
                self._build_pose(*frame.drone1_position)
            )
            self.drone2_publisher.publish(
                self._build_pose(*frame.drone2_position)
            )
            self.human_publisher.publish(
                self._build_pose(*frame.human_position)
            )
            for detection in frame.detections:
                message = String()
                message.data = json.dumps(
                    {
                        "drone_id": detection.drone_id,
                        "candidate_id": detection.candidate_id,
                        "confidence": detection.confidence,
                        "position": list(detection.position),
                        "label": detection.label,
                    },
                    sort_keys=True,
                )
                self.sar_detection_publisher.publish(message)
                self.get_logger().info(
                    "published detection drone=%s candidate=%s confidence=%.2f"
                    % (
                        detection.drone_id,
                        detection.candidate_id,
                        detection.confidence,
                    )
                )

            if not step_result.completed and not step_result.restarted:
                if self.controller.segment_step == 0:
                    self._log_segment_start()
                return

            if step_result.restarted:
                self.get_logger().info("scenario complete; restarting from segment 1")
                self._log_segment_start()
                return

            self.get_logger().info("scenario complete; shutting down publisher")
            self.timer.cancel()
            rclpy.shutdown()

    rclpy.init()
    node = ScenarioPosePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = build_config_from_args(args)
    return _run_ros_publisher(config)


if __name__ == "__main__":
    raise SystemExit(main())
