from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Protocol, Sequence

from opiec.stl_bridge import sanitize_atom

HUMAN_AUTHORED_MARKER = "HUMAN_AUTHORED_REQUIRED"

NemoScalar = str | int | float | bool


def render_nemo_term(term: NemoScalar) -> str:
    if isinstance(term, bool):
        return "true" if term else "false"
    if isinstance(term, int):
        return str(term)
    if isinstance(term, float):
        if math.isfinite(term):
            return repr(term)
        return json.dumps(str(term))
    return json.dumps(term)


def render_nemo_fact(predicate: str, arguments: Sequence[NemoScalar]) -> str:
    rendered_arguments = ", ".join(render_nemo_term(argument) for argument in arguments)
    return f"{sanitize_atom(predicate)}({rendered_arguments})."


@dataclass(frozen=True)
class NemoFactRecord:
    fact_id: str
    source_table: str
    predicate: str
    arguments: tuple[NemoScalar, ...]
    stream_id: str | None = None
    run_id: str | None = None
    sample_index: int | None = None
    timestamp_ns: int | None = None
    sort_group: int = 0

    @property
    def fact_text(self) -> str:
        return render_nemo_fact(self.predicate, self.arguments)


class NemoFactSource(Protocol):
    def flush(self) -> None:
        ...

    def get_nemo_facts(
        self,
        *,
        stream_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[NemoFactRecord, ...]:
        ...


@dataclass(frozen=True)
class NemoWorkspaceLayout:
    package_dir: Path
    analysis_dir: Path
    generated_facts_path: Path
    rules_path: Path
    program_path: Path
    run_analysis_path: Path


def prepare_nemo_workspace(
    *,
    output_root: str | Path,
    package_name: str,
) -> NemoWorkspaceLayout:
    output_root_path = Path(output_root)
    package_dir = output_root_path / package_name
    layout = NemoWorkspaceLayout(
        package_dir=package_dir,
        analysis_dir=package_dir / "analysis",
        generated_facts_path=package_dir / "generated_facts.nemo",
        rules_path=package_dir / "rules.nemo",
        program_path=package_dir / "program.nemo",
        run_analysis_path=package_dir / "run_analysis.sh",
    )
    layout.package_dir.mkdir(parents=True, exist_ok=True)
    layout.analysis_dir.mkdir(parents=True, exist_ok=True)
    if not layout.rules_path.exists():
        layout.rules_path.write_text(_render_rules_stub(), encoding="utf-8")
    generated_facts_text = _render_generated_facts_file(())
    rules_text = layout.rules_path.read_text(encoding="utf-8")
    layout.generated_facts_path.write_text(generated_facts_text, encoding="utf-8")
    layout.program_path.write_text(
        _render_program_file(
            generated_facts_text=generated_facts_text,
            rules_text=rules_text,
        ),
        encoding="utf-8",
    )
    layout.run_analysis_path.write_text(
        _render_analysis_runner(),
        encoding="utf-8",
    )
    layout.run_analysis_path.chmod(0o755)
    return layout


class NemoWorkspaceExporter:
    def __init__(
        self,
        *,
        fact_source: NemoFactSource,
        output_root: str | Path,
        package_name: str,
        stream_id: str,
        run_id: str,
        export_interval_sec: float = 0.25,
    ) -> None:
        if export_interval_sec <= 0.0:
            raise ValueError("export_interval_sec must be greater than 0.0")
        self.fact_source = fact_source
        self.stream_id = stream_id
        self.run_id = run_id
        self.export_interval_sec = export_interval_sec
        self.layout = prepare_nemo_workspace(output_root=output_root, package_name=package_name)
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._worker_error: BaseException | None = None
        self._worker_error_lock = threading.Lock()
        self._worker = threading.Thread(
            target=self._run,
            name="nemo-workspace-exporter",
            daemon=True,
        )
        self._worker.start()
        self.request_export()

    def request_export(self) -> None:
        self._raise_if_failed()
        self._dirty.set()

    def close(self) -> None:
        self._stop.set()
        self._dirty.set()
        self._worker.join(timeout=2.0)
        self._raise_if_failed()

    def _run(self) -> None:
        try:
            while True:
                self._dirty.wait()
                time.sleep(self.export_interval_sec)
                if not self._dirty.is_set():
                    if self._stop.is_set():
                        return
                    continue
                self._dirty.clear()
                self._export_once()
                if self._stop.is_set():
                    return
        except BaseException as exc:  # pragma: no cover - background thread guard
            self._set_worker_error(exc)

    def _export_once(self) -> None:
        self.fact_source.flush()
        facts = self.fact_source.get_nemo_facts(
            stream_id=self.stream_id,
            run_id=self.run_id,
        )
        generated_facts_text = _render_generated_facts_file(facts)
        rules_text = self.layout.rules_path.read_text(encoding="utf-8")
        self.layout.generated_facts_path.write_text(generated_facts_text, encoding="utf-8")
        self.layout.program_path.write_text(
            _render_program_file(
                generated_facts_text=generated_facts_text,
                rules_text=rules_text,
            ),
            encoding="utf-8",
        )

    def _raise_if_failed(self) -> None:
        with self._worker_error_lock:
            if self._worker_error is not None:
                raise RuntimeError("Nemo exporter failed") from self._worker_error

    def _set_worker_error(self, exc: BaseException) -> None:
        with self._worker_error_lock:
            if self._worker_error is None:
                self._worker_error = exc


def _render_generated_facts_file(facts: Sequence[NemoFactRecord]) -> str:
    lines = [
        "% Auto-generated from persisted STL/Postgres facts.",
        "% Do not edit by hand. Add custom Nemo rules to rules.nemo instead.",
        "",
    ]
    lines.extend(fact.fact_text for fact in facts)
    lines.append("")
    return "\n".join(lines)


def _render_rules_stub() -> str:
    return "\n".join(
        [
            "% Add custom Nemo rules here.",
            f"% {HUMAN_AUTHORED_MARKER}",
            "% Example interval query printed to stdout:",
            '% height_constraints_satisfied_at(?Run, ?Step) :- stl_rule_evaluation(?Run, ?Step, ?Ts, "drone1_height_min", ?Label, ?Threshold, ?Op, ?Temporal, ?Start, ?End, ?Value, ?InstantRho, ?WindowRho, true, true).',
            '% @export height_constraints_satisfied_at :- csv{resource=""} .',
            "",
        ]
    )


def _render_program_file(
    *,
    generated_facts_text: str,
    rules_text: str,
) -> str:
    return "\n".join(
        [
            "% Auto-generated combined Nemo program.",
            "% generated_facts.nemo is machine-owned; rules.nemo is user-authored.",
            "",
            generated_facts_text.rstrip(),
            "",
            "% --- rules.nemo ---",
            rules_text.rstrip(),
            "",
        ]
    )


def _render_analysis_runner() -> str:
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            'SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)',
            'NEMO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)',
            'OUTPUT_DIR="$SCRIPT_DIR/analysis"',
            'GENERATED_FACTS_PATH="$SCRIPT_DIR/generated_facts.nemo"',
            'RULES_PATH="$SCRIPT_DIR/rules.nemo"',
            'PROGRAM_PATH="$SCRIPT_DIR/program.nemo"',
            "",
            'mkdir -p "$OUTPUT_DIR"',
            "",
            "{",
            '  printf "%s\\n" "% Auto-generated combined Nemo program."',
            '  printf "%s\\n" "% generated_facts.nemo is machine-owned; rules.nemo is user-authored."',
            '  printf "\\n"',
            '  cat "$GENERATED_FACTS_PATH"',
            '  printf "\\n%s\\n" "% --- rules.nemo ---"',
            '  cat "$RULES_PATH"',
            '  printf "\\n"',
            '} > "$PROGRAM_PATH"',
            "",
            'if [[ -x "$NEMO_ROOT/nmo" ]]; then',
            '  NMO_BIN="$NEMO_ROOT/nmo"',
            "elif command -v nmo >/dev/null 2>&1; then",
            '  NMO_BIN="$(command -v nmo)"',
            "else",
            '  echo "nmo not found. Install it or place the binary at $NEMO_ROOT/nmo." >&2',
            "  exit 127",
            "fi",
            "",
            'exec "$NMO_BIN" "$PROGRAM_PATH" -D "$OUTPUT_DIR" -o "$@"',
            "",
        ]
    )
