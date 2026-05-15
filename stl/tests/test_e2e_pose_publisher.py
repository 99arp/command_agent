from __future__ import annotations

import json
import unittest

import jax.numpy as jnp

from stl.e2e_pose_publisher import (
    ScenarioController,
    build_arg_parser,
    build_config_from_args,
    build_default_segments,
)
from stl.monitor import STLDistanceMonitor


class EndToEndPosePublisherTests(unittest.TestCase):
    def test_default_segments_follow_height_rule_bands(self) -> None:
        segments = build_default_segments()
        monitor = STLDistanceMonitor(threshold_m=100.0, window_steps=2)
        try:
            height_rules = {
                rule.name: rule
                for rule in monitor.compiled_rules
                if rule.kind == "height"
            }
        finally:
            monitor.close()

        self.assertEqual(len(segments), 5)
        self.assertEqual(segments[0].height_m, 0.0)
        self.assertEqual(segments[4].height_m, 0.0)
        self.assertGreater(
            segments[1].height_m,
            height_rules["drone1_height_min"].threshold,
        )
        self.assertLess(
            segments[1].height_m,
            height_rules["drone1_height_max"].threshold,
        )
        self.assertGreater(
            segments[2].height_m,
            height_rules["drone1_height_max"].threshold,
        )
        self.assertLess(
            segments[2].height_m,
            height_rules["drone1_height_max_50"].threshold,
        )
        self.assertGreater(
            segments[3].height_m,
            height_rules["drone1_height_min"].threshold,
        )
        self.assertLess(
            segments[3].height_m,
            height_rules["drone1_height_max"].threshold,
        )

    def test_default_segments_make_windowed_height_group_true(self) -> None:
        sample_rate_hz = 10.0
        window_sec = 5.0
        segments = build_default_segments()
        monitor = STLDistanceMonitor(
            threshold_m=100.0,
            window_steps=int(window_sec * sample_rate_hz),
        )
        recovery_start_step = int(
            sample_rate_hz
            * sum(segment.duration_sec for segment in segments[:3])
        )
        height_ok_steps = []

        try:
            for segment in segments:
                step_count = int(round(segment.duration_sec * sample_rate_hz))
                for _ in range(step_count):
                    result = monitor.add_sample(
                        jnp.array((0.0, 0.0, 0.0), dtype=jnp.float32),
                        jnp.array((120.0, 0.0, segment.height_m), dtype=jnp.float32),
                        jnp.array((-120.0, 0.0, segment.height_m), dtype=jnp.float32),
                    )
                    if not result.is_ready:
                        continue
                    if any(
                        group.name == "height" and group.ok_window
                        for group in result.group_evaluations
                    ):
                        height_ok_steps.append(result.sample_index)
        finally:
            monitor.close()

        self.assertTrue(height_ok_steps)
        self.assertTrue(
            any(sample_index >= recovery_start_step for sample_index in height_ok_steps)
        )

    def test_segment_override_preserves_explicit_sequence(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--sample-rate-hz",
                "5",
                "--threshold-m",
                "80",
                "--distance-margin-m",
                "10",
                "--segment",
                "0:1",
                "--segment",
                "12:3",
                "--segment",
                "0:1",
            ]
        )

        config = build_config_from_args(args)

        self.assertEqual(config.sample_rate_hz, 5.0)
        self.assertEqual(
            tuple((segment.height_m, segment.duration_sec) for segment in config.segments),
            ((0.0, 1.0), (12.0, 3.0), (0.0, 1.0)),
        )
        self.assertEqual(config.drone1_offset_xy, (90.0, 0.0))
        self.assertEqual(config.drone2_offset_xy, (-90.0, 0.0))

    def test_explicit_hover_and_peak_heights_override_rule_defaults(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--hover-height-m",
                "12.5",
                "--peak-height-m",
                "30.0",
            ]
        )

        config = build_config_from_args(args)

        self.assertEqual(
            tuple(segment.height_m for segment in config.segments),
            (0.0, 12.5, 30.0, 12.5, 0.0),
        )

    def test_default_config_enables_human_and_sar_topics(self) -> None:
        parser = build_arg_parser()
        config = build_config_from_args(parser.parse_args([]))

        self.assertEqual(config.human_topic, "/human/pose")
        self.assertEqual(
            config.sar_detection_topic,
            "/stlcg_distance_monitor/sar_detections",
        )
        self.assertEqual(
            config.sar_command_topic,
            "/stlcg_distance_monitor/sar_commands",
        )
        self.assertTrue(config.sar_enabled)
        self.assertEqual(config.sar_initial_detection_segment_index, 1)

    def test_invalid_detection_segment_index_is_rejected(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--segment",
                "0:1",
                "--sar-initial-detection-segment-index",
                "2",
            ]
        )

        with self.assertRaises(ValueError):
            build_config_from_args(args)

    def test_controller_publishes_detection_and_reacts_to_commands(self) -> None:
        parser = build_arg_parser()
        config = build_config_from_args(
            parser.parse_args(
                [
                    "--sample-rate-hz",
                    "1",
                    "--segment",
                    "0:1",
                    "--segment",
                    "12:1",
                    "--segment",
                    "12:1",
                    "--segment",
                    "12:1",
                    "--sar-candidate-position",
                    "10,0,0",
                    "--drone2-offset=-20,0",
                    "--sar-verify-speed-mps",
                    "50",
                    "--sar-human-speed-mps",
                    "50",
                    "--human-start",
                    "0,0,0",
                ]
            )
        )
        controller = ScenarioController(config)

        first_step = controller.step()
        self.assertEqual(first_step.frame.detections, ())

        second_step = controller.step()
        self.assertEqual(len(second_step.frame.detections), 1)
        self.assertEqual(second_step.frame.detections[0].drone_id, "drone1")

        controller.apply_command_json(
            json.dumps(
                {
                    "actor_id": "drone2",
                    "action": "verify_candidate",
                    "position": [10.0, 0.0, 0.0],
                }
            )
        )
        third_step = controller.step()
        self.assertEqual(len(third_step.frame.detections), 1)
        self.assertEqual(third_step.frame.detections[0].drone_id, "drone2")
        self.assertAlmostEqual(third_step.frame.drone2_position[0], 10.0)

        controller.apply_command_json(
            json.dumps(
                {
                    "actor_id": "human1",
                    "action": "dispatch_human",
                    "position": [10.0, 0.0, 0.0],
                }
            )
        )
        fourth_step = controller.step()
        self.assertAlmostEqual(fourth_step.frame.human_position[0], 10.0)
        self.assertEqual(fourth_step.frame.human_position[1], 0.0)


if __name__ == "__main__":
    unittest.main()
