from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opiec.stl_bridge import ProbabilisticPoint

from stl.opiec_integration import OpiecBridgeUpdate, OpiecDeclarationRecord
from stl.visualizer import STLRuntimeVisualizer


class STLRuntimeVisualizerTests(unittest.TestCase):
    def test_render_writes_combined_stl_and_opiec_dashboard(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            visualizer = STLRuntimeVisualizer(output_dir=tmp_dir, html_refresh_ms=250)
            visualizer.render(
                compiled_rules=(),
                combine_operator="and",
                result=None,
                opiec_update=OpiecBridgeUpdate(
                    sample_index=173,
                    timestamp_ns=1730,
                    points=(
                        ProbabilisticPoint(
                            series_id="rule_safe_distance(stream_1)=true",
                            sample_index=173,
                            probability=0.9,
                            fluent="rule_safe_distance",
                            arguments=("stream_1",),
                        ),
                    ),
                    declaration_records=(
                        OpiecDeclarationRecord(
                            source_kind="rule",
                            source_name="safe_distance",
                            source_signal="instant",
                            series_id="rule_safe_distance(stream_1)=true",
                            fluent="rule_safe_distance",
                            arguments=("stream_1",),
                            value="true",
                            robustness=2.0,
                            probability=0.9,
                        ),
                    ),
                ),
                opiec_credible_intervals={
                    "rule_safe_distance(stream_1)=true": ((173, 176), (200, 205)),
                },
            )

            html = Path(visualizer.artifacts.html_path).read_text(encoding="utf-8")

            self.assertIn("STL Semantic Graph", html)
            self.assertIn("oPIEC Live Output", html)
            self.assertIn("Probabilistic points and credible intervals", html)
            self.assertIn("rule:safe_distance (instant)", html)
            self.assertIn("rule:safe_distance -&gt; rule_safe_distance(stream_1)=true -&gt; holdsAt(rule_safe_distance(stream_1)=true, T)", html)
            self.assertIn("Latest credible interval", html)
            self.assertIn("Credible intervals", html)
            self.assertIn("0.9000", html)
            self.assertIn("[173, 176]", html)
            self.assertIn("[[173, 176], [200, 205]]", html)
            self.assertIn("window.location.reload()", html)

    def test_render_waiting_state_writes_opiec_snapshot(self) -> None:
        with TemporaryDirectory() as tmp_dir:
            visualizer = STLRuntimeVisualizer(output_dir=tmp_dir)
            visualizer.render(
                compiled_rules=(),
                combine_operator="and",
                result=None,
                status_message="waiting for pose topics",
                opiec_status_message="waiting for pose topics",
            )

            html = Path(visualizer.artifacts.html_path).read_text(encoding="utf-8")

            self.assertIn("waiting for pose topics", html)
            self.assertIn("No oPIEC points or credible intervals yet.", html)


if __name__ == "__main__":
    unittest.main()
