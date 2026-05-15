from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import TYPE_CHECKING

from .core import run_batches
from .credibility import select_credible_intervals

if TYPE_CHECKING:
    from .support import ResolverSpec

RAW_PROBEC_LINE_RE = re.compile(
    r"^(?P<probability>[-+]?(?:\d+(?:\.\d*)?|\.\d+))::holdsAt\("
    r"(?P<fluent>[A-Za-z_][A-Za-z0-9_]*)\((?P<arguments>[^)]*)\)="
    r"(?P<value>[^,]+),(?P<timestamp>\d+)\)\.?\s*$"
)

DEFAULT_EVENTS = {
    "caviar": (("moving", "true"), ("meeting", "true")),
    "maritime": (("loitering", "true"), ("rendezVous", "true")),
}

SeriesPoint = tuple[int, float]


@dataclass(frozen=True)
class EventSpec:
    name: str
    value: str = "true"


@dataclass(frozen=True)
class OutputLayout:
    root: Path
    raw_dir: Path
    preprocessed_dir: Path
    opiec_dir: Path


def normalize_probec_line(line: str) -> str:
    return line.replace('"', "").replace(" ", "").strip()


def parse_event_selection(use_case: str, events_input: str) -> list[EventSpec]:
    if use_case not in DEFAULT_EVENTS:
        raise ValueError(f"Unsupported use case: {use_case}")
    if events_input == "all":
        return [EventSpec(name, value) for name, value in DEFAULT_EVENTS[use_case]]

    cleaned = events_input.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    events: list[EventSpec] = []
    for raw_item in cleaned.split(","):
        item = raw_item.strip()
        if not item:
            continue
        if ":" in item:
            name, value = item.split(":", 1)
            events.append(EventSpec(name.strip(), value.strip()))
        else:
            events.append(EventSpec(item, "true"))
    if not events:
        raise ValueError("At least one event must be selected.")
    return events


def ensure_output_layout(workspace_root: Path) -> OutputLayout:
    root = workspace_root.resolve()
    raw_dir = root / "results" / "Prob-EC_output" / "raw"
    preprocessed_dir = root / "results" / "Prob-EC_output" / "preprocessed"
    opiec_dir = root / "results" / "oPIEC_output"
    for path in (raw_dir, preprocessed_dir, opiec_dir):
        path.mkdir(parents=True, exist_ok=True)
    return OutputLayout(root=root, raw_dir=raw_dir, preprocessed_dir=preprocessed_dir, opiec_dir=opiec_dir)


def resolve_dataset_input(dataset: Path) -> tuple[Path, str]:
    dataset_path = dataset.expanduser().resolve()
    if dataset_path.is_file():
        return dataset_path, dataset_path.stem
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    prolog_files = sorted(
        path for path in dataset_path.iterdir() if path.is_file() and path.suffix == ".pl"
    )
    if len(prolog_files) == 1:
        return prolog_files[0], dataset_path.name
    if len(prolog_files) > 1:
        raise ValueError(
            f"Dataset directory must contain exactly one .pl file: {dataset_path}"
        )

    files = sorted(path for path in dataset_path.iterdir() if path.is_file())
    if len(files) == 1:
        return files[0], dataset_path.name
    raise ValueError(
        f"Dataset directory must contain exactly one input file or one .pl file: {dataset_path}"
    )


def build_fluent_key(fluent: str, arguments: str) -> str:
    normalized_arguments = arguments.replace(",", "_").strip("_")
    if not normalized_arguments:
        return fluent
    return f"{fluent}_{normalized_arguments}"


def load_probability_series(preprocessed_path: Path) -> dict[str, list[float]]:
    series_by_key: dict[str, list[float]] = {}
    previous_timestamp_by_key: dict[str, int] = {}
    previous_probability_by_key: dict[str, float] = {}

    for raw_line in preprocessed_path.read_text(encoding="utf-8").splitlines():
        normalized = normalize_probec_line(raw_line)
        if not normalized:
            continue
        match = RAW_PROBEC_LINE_RE.match(normalized)
        if match is None:
            raise ValueError(
                f"Unsupported Prob-EC line in {preprocessed_path}: {raw_line.strip()}"
            )

        key = build_fluent_key(match.group("fluent"), match.group("arguments"))
        timestamp = int(match.group("timestamp"))
        probability = float(match.group("probability"))
        previous_timestamp = previous_timestamp_by_key.get(key, -1)

        if key not in series_by_key:
            series_by_key[key] = []

        if previous_timestamp != -1:
            gap_length = timestamp - previous_timestamp
            for _ in range(1, gap_length):
                series_by_key[key].append(previous_probability_by_key[key])

        series_by_key[key].append(probability)
        previous_timestamp_by_key[key] = timestamp
        previous_probability_by_key[key] = probability

    return series_by_key


def _densify_series_points(points: Sequence[SeriesPoint]) -> tuple[int, list[float]]:
    if not points:
        raise ValueError("Each series requires at least one point.")

    sorted_points = sorted(points, key=lambda item: item[0])
    start_timestamp = sorted_points[0][0]
    if start_timestamp < 0:
        raise ValueError("Timestamps must be non-negative.")

    dense_probabilities: list[float] = [float(sorted_points[0][1])]
    previous_timestamp = start_timestamp
    previous_probability = dense_probabilities[0]

    for timestamp, probability in sorted_points[1:]:
        if timestamp <= previous_timestamp:
            raise ValueError("Series timestamps must be strictly increasing.")
        if timestamp < 0:
            raise ValueError("Timestamps must be non-negative.")

        for _ in range(previous_timestamp + 1, timestamp):
            dense_probabilities.append(previous_probability)

        probability_value = float(probability)
        dense_probabilities.append(probability_value)
        previous_timestamp = timestamp
        previous_probability = probability_value

    return start_timestamp, dense_probabilities


def run_opiec_series(
    points_by_series: dict[str, Sequence[SeriesPoint]],
    threshold: float,
    batch_size: int,
    working_memory_size: int,
    resolver: ResolverSpec | None,
    verbose: bool = False,
) -> dict[str, list[tuple[int, int]]]:
    intervals_by_series: dict[str, list[tuple[int, int]]] = {}
    for series_id, points in points_by_series.items():
        start_timestamp, dense_probabilities = _densify_series_points(points)
        intervals = run_batches(
            dense_probabilities,
            threshold=threshold,
            batch_size=batch_size,
            start_timestamp=start_timestamp,
            working_memory_size=working_memory_size,
            resolver=resolver,
            verbose=verbose,
        )
        intervals_by_series[series_id] = select_credible_intervals(intervals)
    return intervals_by_series


def split_probec_output(
    raw_output_path: Path,
    output_dir: Path,
    input_name: str,
    events: list[EventSpec],
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped_lines: dict[tuple[str, str], list[str]] = {
        (event.name, event.value): [] for event in events
    }

    for raw_line in raw_output_path.read_text(encoding="utf-8").splitlines():
        normalized = normalize_probec_line(raw_line)
        if not normalized:
            continue
        match = RAW_PROBEC_LINE_RE.match(normalized)
        if match is None:
            continue
        key = (match.group("fluent"), match.group("value"))
        if key in grouped_lines:
            grouped_lines[key].append(normalized)

    written_paths: list[Path] = []
    for event in events:
        output_path = output_dir / f"{input_name}_{event.name}_{event.value}.pl"
        lines = grouped_lines[(event.name, event.value)]
        output_path.write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )
        written_paths.append(output_path)
    return written_paths


def run_opiec_file(
    preprocessed_path: Path,
    output_path: Path,
    threshold: float,
    batch_size: int,
    working_memory_size: int,
    resolver: ResolverSpec | None,
    verbose: bool = False,
) -> None:
    series_by_key = load_probability_series(preprocessed_path)
    output_lines: list[str] = []

    for key, probabilities in series_by_key.items():
        intervals = run_batches(
            probabilities,
            threshold=threshold,
            batch_size=batch_size,
            working_memory_size=working_memory_size,
            resolver=resolver,
            verbose=verbose,
        )
        credible_intervals = select_credible_intervals(intervals)
        output_lines.append(f"{key} : {credible_intervals}\n")

    output_path.write_text("".join(output_lines), encoding="utf-8")
