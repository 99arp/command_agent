#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from opiec.io import (
    DEFAULT_EVENTS,
    ensure_output_layout,
    parse_event_selection,
    resolve_dataset_input,
    run_opiec_file,
    split_probec_output,
)
from opiec.support import build_resolver

RUNTIME_ROOT = Path(__file__).resolve().parent


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be a non-negative integer")
    return parsed


def probability(value: str) -> float:
    parsed = float(value)
    if parsed < 0 or parsed > 1:
        raise argparse.ArgumentTypeError("threshold must be between 0 and 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modern oPIEC CLI extracted from the vendored legacy workspace."
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--use-case",
        choices=sorted(DEFAULT_EVENTS),
        required=True,
        help="Target application domain.",
    )
    common.add_argument(
        "--dataset",
        help="Dataset file or dataset directory. Directories must contain a single .pl input.",
    )
    common.add_argument(
        "--events",
        default="all",
        help='Event selection, for example "all" or "[meeting,moving:true]".',
    )
    common.add_argument(
        "--threshold",
        type=probability,
        default=0.9,
        help="Lower bound of accepted interval probability.",
    )
    common.add_argument(
        "--batch-size",
        "--batchsize",
        dest="batch_size",
        type=positive_int,
        default=10,
        help="Number of data points processed per oPIEC batch.",
    )
    common.add_argument(
        "--memory-size",
        "--memsize",
        dest="memory_size",
        type=non_negative_int,
        default=2,
        help="Maximum support-set size.",
    )
    common.add_argument(
        "--strategy",
        choices=("unbiased", "predictive"),
        default="unbiased",
        help="Support-set maintenance strategy.",
    )
    common.add_argument(
        "--durations",
        default="[]",
        help='Duration list for predictive mode, for example "[5,7,9]".',
    )
    common.add_argument(
        "--workspace-root",
        type=Path,
        default=RUNTIME_ROOT,
        help="oPIEC runtime root containing applications/, prob_ec/, and results/.",
    )
    common.add_argument(
        "--problog-bin",
        default="problog",
        help="ProbLog executable to invoke for Prob-EC.",
    )
    common.add_argument(
        "--verbose",
        action="store_true",
        help="Print intermediate oPIEC details.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "run-probec",
        parents=[common],
        help="Run Prob-EC and write the raw output file.",
    )

    run_opiec_parser = subparsers.add_parser(
        "run-opiec",
        parents=[common],
        help="Run oPIEC over preprocessed Prob-EC output files.",
    )
    run_opiec_parser.add_argument(
        "--input-prefix",
        help="Prefix of the preprocessed Prob-EC files. Defaults to the dataset name.",
    )

    subparsers.add_parser(
        "run-pipeline",
        parents=[common],
        help="Run Prob-EC, split its output, and execute oPIEC.",
    )
    return parser


def require_dataset(parser: argparse.ArgumentParser, dataset: str | None) -> str:
    if dataset:
        return dataset
    parser.error("--dataset is required for this command")
    raise AssertionError("unreachable")


def run_probec(
    *,
    workspace_root: Path,
    use_case: str,
    stream_path: Path,
    output_path: Path,
    problog_bin: str,
) -> None:
    probec_path = workspace_root / "prob_ec" / "probec.pl"
    loader_path = workspace_root / "applications" / use_case / "loader.pl"

    if not probec_path.exists():
        raise FileNotFoundError(f"Missing Prob-EC runtime: {probec_path}")
    if not loader_path.exists():
        raise FileNotFoundError(f"Missing application loader: {loader_path}")

    command = [
        problog_bin,
        str(probec_path),
        "-a",
        str(loader_path),
        "-a",
        str(stream_path),
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        cwd=probec_path.parent,
    )
    output_path.write_text(completed.stdout, encoding="utf-8")


def run_opiec_command(
    *,
    workspace_root: Path,
    events_input: str,
    use_case: str,
    input_prefix: str,
    threshold: float,
    batch_size: int,
    memory_size: int,
    strategy: str,
    durations: str,
    verbose: bool,
) -> list[Path]:
    layout = ensure_output_layout(workspace_root)
    events = parse_event_selection(use_case, events_input)
    resolver = build_resolver(strategy, durations, memory_size)

    written_paths: list[Path] = []
    for event in events:
        preprocessed_path = (
            layout.preprocessed_dir / f"{input_prefix}_{event.name}_{event.value}.pl"
        )
        if not preprocessed_path.exists():
            raise FileNotFoundError(f"Missing preprocessed input: {preprocessed_path}")
        output_path = layout.opiec_dir / f"{input_prefix}_{event.name}_{event.value}.result"
        run_opiec_file(
            preprocessed_path,
            output_path,
            threshold=threshold,
            batch_size=batch_size,
            working_memory_size=memory_size,
            resolver=resolver,
            verbose=verbose,
        )
        written_paths.append(output_path)
    return written_paths


def _format_called_process_error(error: subprocess.CalledProcessError) -> str:
    detail = (error.stderr or error.stdout or "").strip()
    if detail:
        return detail
    return str(error)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        workspace_root = args.workspace_root.expanduser().resolve()
        layout = ensure_output_layout(workspace_root)

        if args.command == "run-probec":
            dataset = require_dataset(parser, args.dataset)
            stream_path, input_name = resolve_dataset_input(Path(dataset))
            output_path = layout.raw_dir / f"{input_name}.result"
            run_probec(
                workspace_root=workspace_root,
                use_case=args.use_case,
                stream_path=stream_path,
                output_path=output_path,
                problog_bin=args.problog_bin,
            )
            return 0

        if args.command == "run-pipeline":
            dataset = require_dataset(parser, args.dataset)
            events = parse_event_selection(args.use_case, args.events)
            stream_path, input_name = resolve_dataset_input(Path(dataset))
            raw_output_path = layout.raw_dir / f"{input_name}.result"
            run_probec(
                workspace_root=workspace_root,
                use_case=args.use_case,
                stream_path=stream_path,
                output_path=raw_output_path,
                problog_bin=args.problog_bin,
            )
            split_probec_output(
                raw_output_path,
                layout.preprocessed_dir,
                input_name,
                events,
            )
            run_opiec_command(
                workspace_root=workspace_root,
                events_input=args.events,
                use_case=args.use_case,
                input_prefix=input_name,
                threshold=args.threshold,
                batch_size=args.batch_size,
                memory_size=args.memory_size,
                strategy=args.strategy,
                durations=args.durations,
                verbose=args.verbose,
            )
            return 0

        if args.command == "run-opiec":
            if args.input_prefix:
                input_prefix = args.input_prefix
            else:
                dataset = require_dataset(parser, args.dataset)
                _, input_prefix = resolve_dataset_input(Path(dataset))
            run_opiec_command(
                workspace_root=workspace_root,
                events_input=args.events,
                use_case=args.use_case,
                input_prefix=input_prefix,
                threshold=args.threshold,
                batch_size=args.batch_size,
                memory_size=args.memory_size,
                strategy=args.strategy,
                durations=args.durations,
                verbose=args.verbose,
            )
            return 0
    except subprocess.CalledProcessError as error:
        print(f"error: {_format_called_process_error(error)}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
