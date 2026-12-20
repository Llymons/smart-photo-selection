"""Integration test for leave-one-scene-out refit consensus."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sps.final_data import (  # noqa: E402
    load_blind_groups,
    load_labelled_groups,
)
from sps.final_pipeline import extract_labelled_features  # noqa: E402
from sps.image_ops import write_image  # noqa: E402
from sps.preference_ranker import PairwiseLogisticRanker  # noqa: E402
from sps.stability import jackknife_stability  # noqa: E402


def _pattern(seed: int, quality: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = rng.integers(20, 230, (150, 210, 3), dtype=np.uint8)
    if quality == 0:
        image = cv2.GaussianBlur(image, (0, 0), 2.5)
    else:
        image = cv2.GaussianBlur(image, (0, 0), 0.5)
        image[25:125:4, 15:195:4] = 245
        image[2:12, 2:208] = 240
    if quality == 2:
        image = cv2.GaussianBlur(image, (0, 0), 1.2)
    return image


class TestJackknifeStability(unittest.TestCase):
    def test_votes_are_complete_and_tied_to_default_top(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labelled_root, blind_root = root / "label", root / "blind"
            for gi in range(3):
                directory = labelled_root / f"A{gi + 1:02d}"
                directory.mkdir(parents=True)
                write_image(directory / "GT.jpg", _pattern(100 + gi, 1))
                write_image(directory / "01.png", _pattern(100 + gi, 0))
                write_image(directory / "02.png", _pattern(100 + gi, 2))
            for gi in range(2):
                directory = blind_root / f"B{gi + 1:02d}"
                directory.mkdir(parents=True)
                write_image(directory / "01.png", _pattern(200 + gi, 2))
                write_image(directory / "02.png", _pattern(200 + gi, 0))
                write_image(directory / "03.png", _pattern(200 + gi, 1))
            data = extract_labelled_features(load_labelled_groups(labelled_root))
            blind = load_blind_groups(blind_root)
            model = PairwiseLogisticRanker(l2=0.2).fit(
                data.positives, data.negatives, data.feature_names,
            )
            report = jackknife_stability(data, blind, model)
            self.assertEqual(report["refits"], 3)
            self.assertEqual(report["blind_groups"], 2)
            self.assertEqual(len(report["refit_winners"]), 3)
            self.assertEqual(
                [item["omitted"] for item in report["refit_winners"]],
                ["A01", "A02", "A03"],
            )
            for group in blind:
                item = report["groups"][group.name]
                self.assertIn(item["base_top"], group.candidate_ids)
                self.assertEqual(sum(item["vote_counts"].values()), 3)
                self.assertEqual(item["base_top_support"], item["vote_counts"][item["base_top"]])
                self.assertAlmostEqual(
                    item["base_top_frequency"], item["base_top_support"] / 3.0,
                )
                self.assertAlmostEqual(sum(item["vote_frequencies"].values()), 1.0)
                self.assertIn(item["stability_level"], {"high", "medium", "low"})
                # Every refit contributes exactly one vote to this group.
                votes = [
                    round_["winners"][group.name]
                    for round_ in report["refit_winners"]
                ]
                self.assertEqual(len(votes), 3)
                self.assertTrue(set(votes) <= set(group.candidate_ids))
            summary = report["summary"]
            self.assertEqual(summary["high"] + summary["medium"] + summary["low"], 2)
            self.assertIn("not a calibrated probability", report["caveat"])


if __name__ == "__main__":
    unittest.main()
