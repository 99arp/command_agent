from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Optional

from graphviz import Digraph

from stl_monitor import CompiledRule, MonitorResult, RuleEvaluation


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
        self._write_html_shell()

    def render(
        self,
        compiled_rules: tuple[CompiledRule, ...],
        combine_operator: str,
        result: Optional[MonitorResult],
        status_message: Optional[str] = None,
    ) -> VisualizationArtifacts:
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
        return self.artifacts

    def _write_html_shell(self) -> None:
        svg_name = self.artifacts.svg_path.name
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
  </style>
</head>
<body>
  <main>
    <section class="panel">
      <div class="header">
        <div class="title">STL Semantic Graph</div>
        <div class="meta" id="updatedAt">waiting for first render</div>
      </div>
      <div class="canvas">
        <img id="graph" src="{escape(svg_name)}" alt="STL semantic graph">
      </div>
    </section>
  </main>
  <script>
    const graph = document.getElementById("graph");
    const updatedAt = document.getElementById("updatedAt");
    const refreshMs = {self.html_refresh_ms};
    const sourceName = {svg_name!r};

    function refreshGraph() {{
      const now = new Date();
      graph.src = `${{sourceName}}?t=${{Date.now()}}`;
      updatedAt.textContent = `auto-refresh ${{refreshMs}} ms | ${{now.toLocaleString()}}`;
    }}

    refreshGraph();
    window.setInterval(refreshGraph, refreshMs);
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
