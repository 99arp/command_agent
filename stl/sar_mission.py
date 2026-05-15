from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Sequence


Position3D = tuple[float, float, float]


@dataclass(frozen=True)
class SearchSector:
    name: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float

    def contains(self, position: Position3D) -> bool:
        x_coord, y_coord, _ = position
        return self.min_x <= x_coord <= self.max_x and self.min_y <= y_coord <= self.max_y

    @classmethod
    def from_mapping(cls, value: dict[str, object]) -> SearchSector:
        return cls(
            name=str(value["name"]),
            min_x=float(value["min_x"]),
            max_x=float(value["max_x"]),
            min_y=float(value["min_y"]),
            max_y=float(value["max_y"]),
        )


@dataclass(frozen=True)
class SearchDetection:
    drone_id: str
    candidate_id: str
    confidence: float
    position: Position3D
    label: str = "target"

    @classmethod
    def from_json(cls, payload: str) -> SearchDetection:
        decoded = json.loads(payload)
        if not isinstance(decoded, dict):
            raise ValueError("Detection payload must decode to a JSON object.")

        position_value = decoded.get("position")
        if not isinstance(position_value, (list, tuple)) or len(position_value) != 3:
            raise ValueError("Detection payload requires a 3-element `position` array.")

        return cls(
            drone_id=str(decoded["drone_id"]),
            candidate_id=str(decoded["candidate_id"]),
            confidence=float(decoded["confidence"]),
            position=(
                float(position_value[0]),
                float(position_value[1]),
                float(position_value[2]),
            ),
            label=str(decoded.get("label", "target")),
        )


@dataclass(frozen=True)
class MissionCommand:
    actor_id: str
    action: str
    candidate_id: str
    position: Position3D
    sample_index: int
    timestamp_ns: int
    reason: str


@dataclass(frozen=True)
class SectorCoverageState:
    name: str
    covered: bool
    covered_by: str | None = None
    sample_index: int | None = None


@dataclass(frozen=True)
class CandidateMissionState:
    candidate_id: str
    label: str
    status: str
    position: Position3D
    sector_name: str | None
    first_detected_by: str
    first_confidence: float
    verification_drone_id: str | None
    verified_by: str | None
    verification_confidence: float | None
    human_dispatched: bool
    human_arrived: bool
    created_sample_index: int
    updated_sample_index: int
    blocked_by: tuple[str, ...]


@dataclass(frozen=True)
class CandidateMissionExplanation:
    candidate_id: str
    status: str
    reason: str
    blocked_by: tuple[str, ...]
    commands: tuple[MissionCommand, ...]
    state: CandidateMissionState


@dataclass(frozen=True)
class MissionSnapshot:
    sample_index: int
    timestamp_ns: int
    coverage_complete: bool
    safety_clear: bool
    safety_blockers: tuple[str, ...]
    sectors: tuple[SectorCoverageState, ...]
    candidates: tuple[CandidateMissionState, ...]
    latest_commands: tuple[MissionCommand, ...]


@dataclass
class _MutableCandidateState:
    candidate_id: str
    label: str
    position: Position3D
    sector_name: str | None
    first_detected_by: str
    first_confidence: float
    created_sample_index: int
    updated_sample_index: int
    verification_drone_id: str | None = None
    verified_by: str | None = None
    verification_confidence: float | None = None
    verification_command_sent: bool = False
    human_dispatched: bool = False
    human_arrived: bool = False
    blocked_by: tuple[str, ...] = ()
    status: str = "candidate_detected"


class SearchAndRescueMissionCoordinator:
    def __init__(
        self,
        *,
        sectors: Sequence[SearchSector],
        drone_ids: Sequence[str] = ("drone1", "drone2"),
        human_id: str = "human1",
        verification_threshold: float = 0.6,
        confirmation_threshold: float = 0.8,
        dispatch_radius_m: float = 5.0,
    ):
        if verification_threshold <= 0.0 or verification_threshold > 1.0:
            raise ValueError("verification_threshold must be in (0, 1].")
        if confirmation_threshold <= 0.0 or confirmation_threshold > 1.0:
            raise ValueError("confirmation_threshold must be in (0, 1].")
        if confirmation_threshold < verification_threshold:
            raise ValueError("confirmation_threshold must be greater than or equal to verification_threshold.")
        if dispatch_radius_m <= 0.0:
            raise ValueError("dispatch_radius_m must be positive.")

        self.sectors = tuple(sectors)
        self.drone_ids = tuple(drone_ids)
        self.human_id = human_id
        self.verification_threshold = verification_threshold
        self.confirmation_threshold = confirmation_threshold
        self.dispatch_radius_m = dispatch_radius_m

        self._sector_state = {
            sector.name: SectorCoverageState(name=sector.name, covered=False)
            for sector in self.sectors
        }
        self._candidates: dict[str, _MutableCandidateState] = {}
        self._drone_positions: dict[str, Position3D] = {}
        self._human_position: Position3D | None = None
        self._command_history: list[MissionCommand] = []
        self._latest_commands: tuple[MissionCommand, ...] = ()
        self._latest_sample_index = -1
        self._latest_timestamp_ns = -1
        self._latest_safety_clear = False
        self._latest_safety_blockers: tuple[str, ...] = ()

    @classmethod
    def from_sectors_json(
        cls,
        payload: str,
        *,
        drone_ids: Sequence[str] = ("drone1", "drone2"),
        human_id: str = "human1",
        verification_threshold: float = 0.6,
        confirmation_threshold: float = 0.8,
        dispatch_radius_m: float = 5.0,
    ) -> SearchAndRescueMissionCoordinator:
        decoded = json.loads(payload)
        if not isinstance(decoded, list) or not decoded:
            raise ValueError("SAR sectors JSON must decode to a non-empty array.")
        return cls(
            sectors=tuple(SearchSector.from_mapping(item) for item in decoded),
            drone_ids=drone_ids,
            human_id=human_id,
            verification_threshold=verification_threshold,
            confirmation_threshold=confirmation_threshold,
            dispatch_radius_m=dispatch_radius_m,
        )

    def process_step(
        self,
        *,
        sample_index: int,
        timestamp_ns: int,
        drone_positions: dict[str, Position3D],
        human_position: Position3D | None,
        detections: Sequence[SearchDetection],
        safety_clear: bool,
        safety_blockers: Sequence[str] = (),
    ) -> tuple[MissionCommand, ...]:
        self._latest_sample_index = sample_index
        self._latest_timestamp_ns = timestamp_ns
        self._latest_safety_clear = safety_clear
        self._latest_safety_blockers = tuple(safety_blockers)
        self._latest_commands = ()

        for drone_id, position in drone_positions.items():
            self._drone_positions[drone_id] = position
            self._mark_sector_coverage(drone_id, position, sample_index)

        self._human_position = human_position

        for detection in detections:
            self._record_detection(
                detection,
                sample_index=sample_index,
                safety_clear=safety_clear,
                safety_blockers=self._latest_safety_blockers,
            )

        commands = self._issue_pending_commands(
            sample_index=sample_index,
            timestamp_ns=timestamp_ns,
            safety_clear=safety_clear,
            safety_blockers=self._latest_safety_blockers,
        )
        self._update_human_arrivals(sample_index)
        self._latest_commands = tuple(commands)
        self._command_history.extend(commands)
        return tuple(commands)

    def get_snapshot(self) -> MissionSnapshot:
        return MissionSnapshot(
            sample_index=self._latest_sample_index,
            timestamp_ns=self._latest_timestamp_ns,
            coverage_complete=all(state.covered for state in self._sector_state.values()),
            safety_clear=self._latest_safety_clear,
            safety_blockers=self._latest_safety_blockers,
            sectors=tuple(self._sector_state[name] for name in sorted(self._sector_state)),
            candidates=tuple(
                self._freeze_candidate_state(candidate)
                for candidate in sorted(
                    self._candidates.values(),
                    key=lambda item: item.candidate_id,
                )
            ),
            latest_commands=self._latest_commands,
        )

    def get_command_history(
        self,
        *,
        candidate_id: str | None = None,
    ) -> tuple[MissionCommand, ...]:
        return tuple(
            command
            for command in self._command_history
            if candidate_id is None or command.candidate_id == candidate_id
        )

    def explain_candidate(self, candidate_id: str) -> CandidateMissionExplanation | None:
        candidate = self._candidates.get(candidate_id)
        if candidate is None:
            return None
        frozen_state = self._freeze_candidate_state(candidate)
        return CandidateMissionExplanation(
            candidate_id=candidate_id,
            status=frozen_state.status,
            reason=self._candidate_reason(candidate),
            blocked_by=frozen_state.blocked_by,
            commands=self.get_command_history(candidate_id=candidate_id),
            state=frozen_state,
        )

    def _mark_sector_coverage(
        self,
        drone_id: str,
        position: Position3D,
        sample_index: int,
    ) -> None:
        for sector in self.sectors:
            if sector.contains(position):
                self._sector_state[sector.name] = SectorCoverageState(
                    name=sector.name,
                    covered=True,
                    covered_by=drone_id,
                    sample_index=sample_index,
                )

    def _record_detection(
        self,
        detection: SearchDetection,
        *,
        sample_index: int,
        safety_clear: bool,
        safety_blockers: tuple[str, ...],
    ) -> None:
        if detection.confidence < self.verification_threshold:
            return

        candidate = self._candidates.get(detection.candidate_id)
        sector_name = self._find_sector_name(detection.position)

        if candidate is None:
            candidate = _MutableCandidateState(
                candidate_id=detection.candidate_id,
                label=detection.label,
                position=detection.position,
                sector_name=sector_name,
                first_detected_by=detection.drone_id,
                first_confidence=detection.confidence,
                created_sample_index=sample_index,
                updated_sample_index=sample_index,
            )
            candidate.verification_drone_id = self._other_drone(detection.drone_id)
            candidate.status = "awaiting_verification"
            candidate.blocked_by = safety_blockers if not safety_clear else ()
            self._candidates[detection.candidate_id] = candidate
        else:
            candidate.position = detection.position
            candidate.sector_name = sector_name
            candidate.updated_sample_index = sample_index

        if (
            detection.drone_id != candidate.first_detected_by
            and detection.confidence >= self.confirmation_threshold
        ):
            candidate.verified_by = detection.drone_id
            candidate.verification_confidence = detection.confidence
            candidate.status = "awaiting_human_dispatch"
            candidate.blocked_by = safety_blockers if not safety_clear else ()

    def _issue_pending_commands(
        self,
        *,
        sample_index: int,
        timestamp_ns: int,
        safety_clear: bool,
        safety_blockers: tuple[str, ...],
    ) -> list[MissionCommand]:
        commands: list[MissionCommand] = []
        for candidate in self._candidates.values():
            candidate.updated_sample_index = sample_index

            if candidate.verified_by is not None and not candidate.human_dispatched:
                if safety_clear:
                    commands.append(
                        MissionCommand(
                            actor_id=self.human_id,
                            action="dispatch_human",
                            candidate_id=candidate.candidate_id,
                            position=candidate.position,
                            sample_index=sample_index,
                            timestamp_ns=timestamp_ns,
                            reason=(
                                f"{candidate.verified_by} confirmed "
                                f"{candidate.verification_confidence:.2f} confidence"
                            ),
                        )
                    )
                    candidate.human_dispatched = True
                    candidate.status = "human_dispatched"
                    candidate.blocked_by = ()
                else:
                    candidate.status = "awaiting_human_dispatch"
                    candidate.blocked_by = safety_blockers
                continue

            if not candidate.verification_command_sent and candidate.verification_drone_id is not None:
                if safety_clear:
                    commands.append(
                        MissionCommand(
                            actor_id=candidate.verification_drone_id,
                            action="verify_candidate",
                            candidate_id=candidate.candidate_id,
                            position=candidate.position,
                            sample_index=sample_index,
                            timestamp_ns=timestamp_ns,
                            reason=(
                                f"{candidate.first_detected_by} reported "
                                f"{candidate.first_confidence:.2f} confidence"
                            ),
                        )
                    )
                    candidate.verification_command_sent = True
                    candidate.status = "verification_requested"
                    candidate.blocked_by = ()
                else:
                    candidate.status = "awaiting_verification"
                    candidate.blocked_by = safety_blockers
                continue
        return commands

    def _update_human_arrivals(self, sample_index: int) -> None:
        if self._human_position is None:
            return
        for candidate in self._candidates.values():
            if not candidate.human_dispatched or candidate.human_arrived:
                continue
            if _distance(self._human_position, candidate.position) <= self.dispatch_radius_m:
                candidate.human_arrived = True
                candidate.status = "human_on_site"
                candidate.updated_sample_index = sample_index

    def _find_sector_name(self, position: Position3D) -> str | None:
        for sector in self.sectors:
            if sector.contains(position):
                return sector.name
        return None

    def _other_drone(self, drone_id: str) -> str | None:
        for candidate_drone_id in self.drone_ids:
            if candidate_drone_id != drone_id:
                return candidate_drone_id
        return None

    @staticmethod
    def _freeze_candidate_state(candidate: _MutableCandidateState) -> CandidateMissionState:
        return CandidateMissionState(
            candidate_id=candidate.candidate_id,
            label=candidate.label,
            status=candidate.status,
            position=candidate.position,
            sector_name=candidate.sector_name,
            first_detected_by=candidate.first_detected_by,
            first_confidence=candidate.first_confidence,
            verification_drone_id=candidate.verification_drone_id,
            verified_by=candidate.verified_by,
            verification_confidence=candidate.verification_confidence,
            human_dispatched=candidate.human_dispatched,
            human_arrived=candidate.human_arrived,
            created_sample_index=candidate.created_sample_index,
            updated_sample_index=candidate.updated_sample_index,
            blocked_by=candidate.blocked_by,
        )

    @staticmethod
    def _candidate_reason(candidate: _MutableCandidateState) -> str:
        if candidate.status == "awaiting_verification":
            if candidate.blocked_by:
                return (
                    "verification pending until STL safety clears: "
                    + ", ".join(candidate.blocked_by)
                )
            return "awaiting independent verification from another drone"
        if candidate.status == "verification_requested":
            return f"verification request sent to {candidate.verification_drone_id}"
        if candidate.status == "awaiting_human_dispatch":
            if candidate.blocked_by:
                return (
                    "human dispatch pending until STL safety clears: "
                    + ", ".join(candidate.blocked_by)
                )
            return "candidate confirmed; waiting to dispatch the human responder"
        if candidate.status == "human_dispatched":
            return "human dispatch command has been issued"
        if candidate.status == "human_on_site":
            return "human responder reached the confirmed candidate location"
        return "candidate detected"


def _distance(lhs: Position3D, rhs: Position3D) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(lhs, rhs)))
