from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Mapping, Optional

from graphviz import Digraph

from .monitor import CompiledRule, MonitorResult, RuleEvaluation
from .opiec_integration import OpiecBridgeUpdate


@dataclass(frozen=True)
class VisualizationArtifacts:
    svg_path: Path
    html_path: Path
    dot_path: Path


class STLRuntimeVisualizer:
    """
    Renders a semantic STL graph and overlays live monitor values.

    The graph structure is derived from the declarative YAML rules, while node
    labels and colors are updated from the latest monitor result.
    """

    def __init__(
        self,
        output_dir: str | Path | None = None,
        stem: str = "stl_live",
        html_refresh_ms: int = 1000,
    ):
        self.output_dir = (
            Path(output_dir) if output_dir is not None else Path(__file__).with_name("stl_viz")
        )
        self.stem = stem
        self.html_refresh_ms = html_refresh_ms
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts = VisualizationArtifacts(
            svg_path=self.output_dir / f"{stem}.svg",
            html_path=self.output_dir / f"{stem}.html",
            dot_path=self.output_dir / f"{stem}.dot",
        )
        self._write_html_shell(
            opiec_update=None,
            opiec_credible_intervals={},
            opiec_status_message="waiting for first render",
        )

    def render(
        self,
        compiled_rules: tuple[CompiledRule, ...],
        combine_operator: str,
        result: Optional[MonitorResult],
        status_message: Optional[str] = None,
        *,
        opiec_update: Optional[OpiecBridgeUpdate] = None,
        opiec_credible_intervals: Optional[Mapping[str, tuple[tuple[int, int], ...]]] = None,
        opiec_status_message: Optional[str] = None,
    ) -> VisualizationArtifacts:
        del combine_operator
        dot = Digraph("stl_runtime")
        dot.attr(rankdir="TB", bgcolor="white", pad="0.35", nodesep="0.35", ranksep="0.55")
        dot.attr(
            "node",
            shape="box",
            style="rounded,filled",
            color="#334155",
            fillcolor="#f8fafc",
            fontname="Helvetica",
            fontsize="11",
            margin="0.16,0.10",
        )
        dot.attr("edge", color="#64748b", penwidth="1.3", arrowsize="0.7")

        eval_by_name = {
            rule_eval.name: rule_eval for rule_eval in result.rule_evaluations
        } if result is not None else {}

        graph_label = self._graph_label(result=result, status_message=status_message)
        dot.attr(label=graph_label, labelloc="t", fontsize="18", fontname="Helvetica-Bold")

        group_nodes = self._group_nodes(compiled_rules=compiled_rules, result=result)
        for group_name, group_label, group_color in group_nodes:
            dot.node(
                f"group_{group_name}",
                group_label,
                fillcolor=group_color,
            )

        entity_names = self._ordered_entities(compiled_rules)
        for entity_name in entity_names:
            dot.node(
                f"entity_{entity_name}",
                f"signal\n{entity_name}",
                fillcolor="#dbeafe",
            )

        for compiled_rule in compiled_rules:
            rule_eval = eval_by_name.get(compiled_rule.name)
            metric_node_id = f"metric_{compiled_rule.name}"
            predicate_node_id = f"predicate_{compiled_rule.name}"
            temporal_node_id = f"temporal_{compiled_rule.name}"

            dot.node(
                metric_node_id,
                self._metric_label(compiled_rule=compiled_rule, rule_eval=rule_eval),
                fillcolor=self._metric_color(rule_eval),
            )
            dot.node(
                predicate_node_id,
                self._predicate_label(compiled_rule=compiled_rule, rule_eval=rule_eval),
                fillcolor=self._predicate_color(rule_eval),
            )
            dot.node(
                temporal_node_id,
                self._temporal_label(compiled_rule=compiled_rule, rule_eval=rule_eval),
                fillcolor=self._temporal_color(rule_eval, result),
            )

            dot.edge(f"entity_{compiled_rule.lhs}", metric_node_id)
            if compiled_rule.rhs is not None:
                dot.edge(f"entity_{compiled_rule.rhs}", metric_node_id)
            dot.edge(metric_node_id, predicate_node_id)
            dot.edge(predicate_node_id, temporal_node_id)
            dot.edge(temporal_node_id, f"group_{compiled_rule.kind}")

        self.artifacts.dot_path.write_text(dot.source, encoding="utf-8")
        self.artifacts.svg_path.write_bytes(dot.pipe(format="svg"))
        self._write_html_shell(
            opiec_update=opiec_update,
            opiec_credible_intervals=opiec_credible_intervals or {},
            opiec_status_message=opiec_status_message,
        )
        return self.artifacts

    def _write_html_shell(
        self,
        *,
        opiec_update: Optional[OpiecBridgeUpdate],
        opiec_credible_intervals: Mapping[str, tuple[tuple[int, int], ...]],
        opiec_status_message: Optional[str],
    ) -> None:
        svg_name = self.artifacts.svg_path.name
        opiec_meta = self._opiec_meta(
            update=opiec_update,
            status_message=opiec_status_message,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        opiec_summary = self._opiec_summary(
            update=opiec_update,
            credible_intervals=opiec_credible_intervals,
        )
        opiec_rows = self._opiec_rows(
            update=opiec_update,
            credible_intervals=opiec_credible_intervals,
        )
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>STL Live Graph</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4f7fb;
      --panel: #ffffff;
      --ink: #0f172a;
      --muted: #475569;
      --line: #cbd5e1;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Helvetica, Arial, sans-serif;
      background: radial-gradient(circle at top, #e0f2fe 0%, var(--bg) 52%);
      color: var(--ink);
    }}
    main {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 24px;
    }}
    .stack {{
      display: grid;
      gap: 20px;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: 0 18px 55px rgba(15, 23, 42, 0.08);
      overflow: hidden;
    }}
    .header {{
      padding: 16px 20px;
      border-bottom: 1px solid var(--line);
      display: flex;
      justify-content: space-between;
      gap: 16px;
      align-items: baseline;
    }}
    .title {{
      font-size: 1.1rem;
      font-weight: 700;
      letter-spacing: 0.01em;
    }}
    .meta {{
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .canvas {{
      padding: 12px;
      min-height: 70vh;
      background:
        linear-gradient(180deg, rgba(255,255,255,0.75), rgba(255,255,255,0.95)),
        linear-gradient(90deg, rgba(148,163,184,0.07) 1px, transparent 1px),
        linear-gradient(rgba(148,163,184,0.07) 1px, transparent 1px);
      background-size: auto, 28px 28px, 28px 28px;
    }}
    img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      padding: 16px 20px 0;
    }}
    .card {{
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 14px 16px;
      background: #f8fafc;
    }}
    .eyebrow {{
      color: var(--muted);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }}
    .value {{
      font-size: 1.25rem;
      font-weight: 700;
    }}
    .status {{
      margin: 16px 20px 0;
      padding: 10px 12px;
      border-radius: 12px;
      background: #e0f2fe;
      color: #0c4a6e;
      font-weight: 600;
    }}
    .section {{
      padding: 16px 20px 20px;
    }}
    .section-title {{
      font-weight: 700;
      margin-bottom: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
    }}
    th, td {{
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid #e2e8f0;
      vertical-align: top;
      font-size: 0.95rem;
    }}
    th {{
      color: var(--muted);
      font-size: 0.82rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      background: #f8fafc;
    }}
    .series-id {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      word-break: break-all;
    }}
    .probability {{
      min-width: 180px;
    }}
    .bar {{
      width: 100%;
      height: 10px;
      border-radius: 999px;
      background: #dbeafe;
      overflow: hidden;
      margin-top: 6px;
    }}
    .fill {{
      height: 100%;
      background: linear-gradient(90deg, #2563eb, #16a34a);
    }}
    .empty {{
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <main>
    <div class="stack">
      <section class="panel">
        <div class="header">
          <div class="title">STL Semantic Graph</div>
          <div class="meta">auto-refresh {self.html_refresh_ms} ms</div>
        </div>
        <div class="canvas">
          <img src="{escape(svg_name)}?t={int(datetime.now().timestamp() * 1000)}" alt="STL semantic graph">
        </div>
      </section>

      <section class="panel">
        <div class="header">
          <div class="title">oPIEC Live Output</div>
          <div class="meta">{escape(opiec_meta)}</div>
        </div>
        <div class="status">{escape(opiec_status_message or "tracking live bridge output")}</div>
        <div class="cards">
          <div class="card">
            <div class="eyebrow">Sample index</div>
            <div class="value">{escape(opiec_summary["sample_index"])}</div>
          </div>
          <div class="card">
            <div class="eyebrow">Timestamp ns</div>
            <div class="value">{escape(opiec_summary["timestamp_ns"])}</div>
          </div>
          <div class="card">
            <div class="eyebrow">Current series points</div>
            <div class="value">{escape(opiec_summary["point_count"])}</div>
          </div>
          <div class="card">
            <div class="eyebrow">Tracked interval series</div>
            <div class="value">{escape(opiec_summary["tracked_series"])}</div>
          </div>
        </div>
        <div class="section">
          <div class="section-title">Probabilistic points and credible intervals</div>
          {opiec_rows}
        </div>
      </section>
    </div>
  </main>
  <script>
    window.setTimeout(() => window.location.reload(), {self.html_refresh_ms});
  </script>
</body>
</html>
"""
        self.artifacts.html_path.write_text(html, encoding="utf-8")

    @staticmethod
    def _ordered_entities(compiled_rules: tuple[CompiledRule, ...]) -> list[str]:
        seen = []
        for compiled_rule in compiled_rules:
            for entity_name in (compiled_rule.lhs, compiled_rule.rhs):
                if entity_name is None:
                    continue
                if entity_name not in seen:
                    seen.append(entity_name)
        return seen

    @staticmethod
    def _graph_label(result: Optional[MonitorResult], status_message: Optional[str]) -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if status_message:
            return f"STL Live Graph\n{status_message}\nupdated {timestamp}"
        if result is None:
            return f"STL Live Graph\nupdated {timestamp}"
        if not result.is_ready:
            return (
                "STL Live Graph\n"
                f"collecting samples {result.collected_samples}/{result.window_steps}\n"
                f"sample #{result.sample_index}\n"
                f"updated {timestamp}"
            )
        return (
            "STL Live Graph\n"
            f"sample #{result.sample_index}\n"
            f"updated {timestamp}"
        )

    @staticmethod
    def _metric_label(compiled_rule: CompiledRule, rule_eval: Optional[RuleEvaluation]) -> str:
        metric_name = STLRuntimeVisualizer._metric_name(compiled_rule)
        unit = STLRuntimeVisualizer._metric_unit(compiled_rule)
        if rule_eval is None:
            return (
                f"{compiled_rule.kind}\n"
                f"{metric_name}\n"
                "value=waiting"
            )
        return (
            f"{compiled_rule.kind}\n"
            f"{metric_name}\n"
            f"value={rule_eval.current_value:.2f} {unit}"
        )

    @staticmethod
    def _predicate_label(compiled_rule: CompiledRule, rule_eval: Optional[RuleEvaluation]) -> str:
        if rule_eval is None:
            return f"{compiled_rule.op} {compiled_rule.threshold:.2f}\nrho_now=waiting"
        return (
            f"{compiled_rule.op} {compiled_rule.threshold:.2f}\n"
            f"rho_now={rule_eval.instant_robustness:.2f}\n"
            f"ok_now={rule_eval.ok_now}"
        )

    @staticmethod
    def _temporal_label(compiled_rule: CompiledRule, rule_eval: Optional[RuleEvaluation]) -> str:
        start, end = compiled_rule.interval
        if rule_eval is None:
            return f"{compiled_rule.temporal_op}[{start},{end}]\nrho_window=waiting"
        return (
            f"{compiled_rule.label}\n"
            f"{compiled_rule.temporal_op}[{start},{end}]\n"
            f"rho_window={rule_eval.window_robustness:.2f}\n"
            f"ok_window={rule_eval.ok_window}"
        )

    @staticmethod
    def _metric_color(rule_eval: Optional[RuleEvaluation]) -> str:
        if rule_eval is None:
            return "#e2e8f0"
        if rule_eval.instant_robustness > 0.0:
            return "#bfdbfe"
        return "#fecaca"

    @staticmethod
    def _predicate_color(rule_eval: Optional[RuleEvaluation]) -> str:
        if rule_eval is None:
            return "#e2e8f0"
        if rule_eval.ok_now:
            return "#fde68a"
        return "#fca5a5"

    @staticmethod
    def _temporal_color(
        rule_eval: Optional[RuleEvaluation],
        result: Optional[MonitorResult],
    ) -> str:
        if result is None or not result.is_ready or rule_eval is None:
            return "#e2e8f0"
        if rule_eval.ok_window:
            return "#93c5fd"
        return "#fca5a5"

    @staticmethod
    def _metric_name(compiled_rule: CompiledRule) -> str:
        if compiled_rule.kind == "distance":
            return f"{compiled_rule.lhs} <-> {compiled_rule.rhs}"
        if compiled_rule.kind == "height":
            return f"z({compiled_rule.lhs})"
        return compiled_rule.label

    @staticmethod
    def _metric_unit(compiled_rule: CompiledRule) -> str:
        if compiled_rule.kind in {"distance", "height"}:
            return "m"
        return "units"

    @staticmethod
    def _group_nodes(
        compiled_rules: tuple[CompiledRule, ...],
        result: Optional[MonitorResult],
    ) -> list[tuple[str, str, str]]:
        ordered_group_names = []
        for compiled_rule in compiled_rules:
            if compiled_rule.kind not in ordered_group_names:
                ordered_group_names.append(compiled_rule.kind)

        group_eval_by_name = (
            {group_eval.name: group_eval for group_eval in result.group_evaluations}
            if result is not None
            else {}
        )

        return [
            (
                group_name,
                STLRuntimeVisualizer._group_label(
                    group_name=group_name,
                    group_eval=group_eval_by_name.get(group_name),
                    result=result,
                ),
                STLRuntimeVisualizer._group_color(
                    group_eval=group_eval_by_name.get(group_name),
                    result=result,
                ),
            )
            for group_name in ordered_group_names
        ]

    @staticmethod
    def _group_label(
        group_name: str,
        group_eval,
        result: Optional[MonitorResult],
    ) -> str:
        title = group_name.upper()
        if result is None:
            return f"{title}\nwaiting for data"
        if not result.is_ready or group_eval is None:
            return f"{title}\ncollecting {result.collected_samples}/{result.window_steps}"
        return (
            f"{title}\n"
            f"rules={group_eval.rule_count}\n"
            f"rho_window={group_eval.window_robustness:.2f}\n"
            f"ok_now={group_eval.ok_now}\n"
            f"ok_window={group_eval.ok_window}"
        )

    @staticmethod
    def _group_color(group_eval, result: Optional[MonitorResult]) -> str:
        if result is None or not result.is_ready or group_eval is None:
            return "#e2e8f0"
        if group_eval.ok_window:
            return "#86efac"
        return "#fca5a5"

    @staticmethod
    def _opiec_meta(
        *,
        update: Optional[OpiecBridgeUpdate],
        status_message: Optional[str],
        timestamp: str,
    ) -> str:
        if status_message and update is None:
            return f"{status_message} | updated {timestamp}"
        if update is None:
            return f"waiting for oPIEC bridge data | updated {timestamp}"
        return (
            f"sample #{update.sample_index} | "
            f"timestamp_ns={update.timestamp_ns} | "
            f"updated {timestamp}"
        )

    @staticmethod
    def _opiec_summary(
        *,
        update: Optional[OpiecBridgeUpdate],
        credible_intervals: Mapping[str, tuple[tuple[int, int], ...]],
    ) -> dict[str, str]:
        if update is None:
            return {
                "sample_index": "waiting",
                "timestamp_ns": "waiting",
                "point_count": "0",
                "tracked_series": str(len(credible_intervals)),
            }
        return {
            "sample_index": str(update.sample_index),
            "timestamp_ns": str(update.timestamp_ns),
            "point_count": str(len(update.declaration_records)),
            "tracked_series": str(len(credible_intervals)),
        }

    @staticmethod
    def _opiec_rows(
        *,
        update: Optional[OpiecBridgeUpdate],
        credible_intervals: Mapping[str, tuple[tuple[int, int], ...]],
    ) -> str:
        record_by_series = {}
        if update is not None:
            record_by_series = {
                record.series_id: record for record in update.declaration_records
            }

        series_ids = sorted(set(record_by_series) | set(credible_intervals))
        if not series_ids:
            return '<div class="empty">No oPIEC points or credible intervals yet.</div>'

        rows = []
        for series_id in series_ids:
            record = record_by_series.get(series_id)
            intervals = credible_intervals.get(series_id, ())
            latest_interval = (
                STLRuntimeVisualizer._format_opiec_interval(intervals[-1])
                if intervals
                else "none"
            )
            sample_index = str(update.sample_index) if update is not None else "waiting"
            probability_cell = (
                f'{record.probability:.4f}'
                f'<div class="bar"><div class="fill" style="width: {record.probability * 100:.2f}%"></div></div>'
                if record is not None
                else '<span class="empty">waiting</span>'
            )
            declaration_chain = (
                STLRuntimeVisualizer._format_declaration_chain(record)
                if record is not None
                else "waiting"
            )
            source_text = (
                f"{record.source_kind}:{record.source_name} ({record.source_signal})"
                if record is not None
                else "waiting"
            )
            rows.append(
                "<tr>"
                f'<td>{escape(source_text)}</td>'
                f'<td class="series-id">{escape(declaration_chain)}</td>'
                f"<td>{escape(sample_index)}</td>"
                f'<td class="probability">{probability_cell}</td>'
                f"<td>{escape(latest_interval)}</td>"
                f"<td>{escape(STLRuntimeVisualizer._format_opiec_interval_list(intervals))}</td>"
                "</tr>"
            )
        return (
            "<table>"
            "<thead><tr><th>Source</th><th>Declaration chain</th><th>Sample</th><th>Probability</th><th>Latest credible interval</th><th>Credible intervals</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody>"
            "</table>"
        )

    @staticmethod
    def _format_opiec_interval(interval: tuple[int, int]) -> str:
        return f"[{interval[0]}, {interval[1]}]"

    @staticmethod
    def _format_opiec_interval_list(intervals: tuple[tuple[int, int], ...]) -> str:
        if not intervals:
            return "none"
        return "[" + ", ".join(
            STLRuntimeVisualizer._format_opiec_interval(interval)
            for interval in intervals
        ) + "]"

    @staticmethod
    def _format_declaration_chain(record) -> str:
        argument_text = ", ".join(record.arguments)
        fluent_term = f"{record.fluent}({argument_text})={record.value}"
        return (
            f"{record.source_kind}:{record.source_name} "
            f"-> {fluent_term} "
            f"-> holdsAt({fluent_term}, T)"
        )
