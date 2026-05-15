from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from opiec.core import run_batches
from opiec.credibility import select_credible_intervals
from opiec.io import EventSpec, load_probability_series, resolve_dataset_input, split_probec_output


class OPIECRuntimeTests(unittest.TestCase):
    def test_run_batches_merges_adjacent_intervals(self) -> None:
        result = run_batches(
            [0.6, 0.6],
            threshold=0.5,
            batch_size=1,
            working_memory_size=2,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], (0, 2))
        self.assertAlmostEqual(result[0][1], 0.6)

    def test_select_credible_intervals_prefers_highest_credibility(self) -> None:
        result = select_credible_intervals(
            [
                ((0, 3), 0.6),
                ((1, 5), 0.8),
                ((6, 8), 0.9),
            ]
        )

        self.assertEqual(result, [(1, 5), (6, 8)])

    def test_split_probec_output_and_load_probability_series(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            raw_output = temp_path / "raw.result"
            raw_output.write_text(
                "\n".join(
                    [
                        '"0.75::holdsAt(meeting(id5,id4)=true,6800)."',
                        "0.50::holdsAt(meeting(id5,id4)=true,6802).",
                        "0.20::holdsAt(moving(id5,id4)=true,6800).",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            written = split_probec_output(
                raw_output,
                temp_path,
                "caviar_test",
                [EventSpec("meeting", "true"), EventSpec("moving", "true")],
            )

            self.assertEqual(len(written), 2)
            meeting_path = temp_path / "caviar_test_meeting_true.pl"
            self.assertTrue(meeting_path.exists())

            series_by_key = load_probability_series(meeting_path)
            self.assertEqual(series_by_key, {"meeting_id5_id4": [0.75, 0.75, 0.5]})

    def test_resolve_dataset_input_prefers_single_prolog_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            dataset_dir = Path(temp_dir) / "caviar_test"
            dataset_dir.mkdir()
            (dataset_dir / "notes.txt").write_text("ignore", encoding="utf-8")
            expected_path = dataset_dir / "dataset.pl"
            expected_path.write_text("processTimepoint(1).", encoding="utf-8")

            dataset_path, input_name = resolve_dataset_input(dataset_dir)

            self.assertEqual(dataset_path, expected_path.resolve())
            self.assertEqual(input_name, "caviar_test")


if __name__ == "__main__":
    unittest.main()
