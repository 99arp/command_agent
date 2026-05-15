from __future__ import annotations

import unittest

from stl.sar_mission import SearchAndRescueMissionCoordinator, SearchDetection, SearchSector


class SearchAndRescueMissionCoordinatorTests(unittest.TestCase):
    def _coordinator(self) -> SearchAndRescueMissionCoordinator:
        return SearchAndRescueMissionCoordinator(
            sectors=(
                SearchSector(
                    name="west_sector",
                    min_x=-200.0,
                    max_x=0.0,
                    min_y=-200.0,
                    max_y=200.0,
                ),
                SearchSector(
                    name="east_sector",
                    min_x=0.0,
                    max_x=200.0,
                    min_y=-200.0,
                    max_y=200.0,
                ),
            ),
            drone_ids=("drone1", "drone2"),
            human_id="rescuer1",
            verification_threshold=0.6,
            confirmation_threshold=0.8,
            dispatch_radius_m=5.0,
        )

    def test_candidate_verification_and_human_dispatch_flow(self) -> None:
        coordinator = self._coordinator()

        commands = coordinator.process_step(
            sample_index=10,
            timestamp_ns=10_000,
            drone_positions={
                "drone1": (-50.0, 0.0, 20.0),
                "drone2": (50.0, 0.0, 20.0),
            },
            human_position=(0.0, 0.0, 0.0),
            detections=(
                SearchDetection(
                    drone_id="drone1",
                    candidate_id="target-alpha",
                    confidence=0.65,
                    position=(30.0, 10.0, 0.0),
                ),
            ),
            safety_clear=True,
        )

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].actor_id, "drone2")
        self.assertEqual(commands[0].action, "verify_candidate")

        commands = coordinator.process_step(
            sample_index=11,
            timestamp_ns=11_000,
            drone_positions={
                "drone1": (-40.0, 0.0, 20.0),
                "drone2": (30.0, 10.0, 20.0),
            },
            human_position=(0.0, 0.0, 0.0),
            detections=(
                SearchDetection(
                    drone_id="drone2",
                    candidate_id="target-alpha",
                    confidence=0.85,
                    position=(30.0, 10.0, 0.0),
                ),
            ),
            safety_clear=True,
        )

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].actor_id, "rescuer1")
        self.assertEqual(commands[0].action, "dispatch_human")

        coordinator.process_step(
            sample_index=12,
            timestamp_ns=12_000,
            drone_positions={
                "drone1": (-20.0, 0.0, 20.0),
                "drone2": (20.0, 10.0, 20.0),
            },
            human_position=(31.0, 10.0, 0.0),
            detections=(),
            safety_clear=True,
        )

        explanation = coordinator.explain_candidate("target-alpha")
        assert explanation is not None
        self.assertEqual(explanation.status, "human_on_site")
        self.assertIn("human responder reached", explanation.reason)

        snapshot = coordinator.get_snapshot()
        self.assertTrue(snapshot.coverage_complete)
        self.assertTrue(snapshot.candidates[0].human_arrived)

    def test_safety_blockers_defer_dispatch_until_clear(self) -> None:
        coordinator = self._coordinator()

        commands = coordinator.process_step(
            sample_index=20,
            timestamp_ns=20_000,
            drone_positions={
                "drone1": (-50.0, 0.0, 20.0),
                "drone2": (50.0, 0.0, 20.0),
            },
            human_position=(0.0, 0.0, 0.0),
            detections=(
                SearchDetection(
                    drone_id="drone1",
                    candidate_id="target-beta",
                    confidence=0.7,
                    position=(80.0, -10.0, 0.0),
                ),
            ),
            safety_clear=False,
            safety_blockers=("height",),
        )

        self.assertEqual(commands, ())
        blocked = coordinator.explain_candidate("target-beta")
        assert blocked is not None
        self.assertEqual(blocked.status, "awaiting_verification")
        self.assertEqual(blocked.blocked_by, ("height",))
        self.assertIn("height", blocked.reason)

        commands = coordinator.process_step(
            sample_index=21,
            timestamp_ns=21_000,
            drone_positions={
                "drone1": (-40.0, 0.0, 20.0),
                "drone2": (50.0, -10.0, 20.0),
            },
            human_position=(0.0, 0.0, 0.0),
            detections=(),
            safety_clear=True,
        )

        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].action, "verify_candidate")
        self.assertEqual(commands[0].actor_id, "drone2")


if __name__ == "__main__":
    unittest.main()
