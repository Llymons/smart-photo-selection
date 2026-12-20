"""Tests for the final real-photo task (feature ranker, data contract, CSV)."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sps.candidate_features import (  # noqa: E402
    FeatureConfig,
    extract_candidate_features,
    features_for_path,
)
from sps.final_data import (  # noqa: E402
    SeriesGroup,
    load_blind_groups,
    load_labelled_groups,
    validate_ranking_csv,
)
from sps.final_pipeline import (  # noqa: E402
    LabelledFeatures,
    build_training_report,
    leave_one_group_out,
    predictions_as_json,
    random_ranking_baseline,
    write_submission_csv,
)
from sps.image_ops import write_image  # noqa: E402
from sps.preference_ranker import PairwiseLogisticRanker  # noqa: E402
from sps.preference_controls import SelectionControls  # noqa: E402


def _write(path: Path, value: int) -> None:
    image = np.full((180, 240, 3), value, dtype=np.uint8)
    write_image(path, image)


def _synthetic_training_data(n_groups: int = 8) -> LabelledFeatures:
    """A small linearly separable preference problem for pipeline tests."""
    rng = np.random.default_rng(7)
    n_features = 4
    signal = np.array([1.5, 0.8, -0.5, 0.0])
    groups: list[SeriesGroup] = []
    positives, negatives = [], []
    for i in range(n_groups):
        base = rng.normal(0, 0.2, size=n_features)
        positive = base + signal
        neg = base + rng.normal(0, 0.4, size=(3, n_features))
        positives.append(positive)
        negatives.append(neg)
        groups.append(SeriesGroup(
            name=f"S{i + 1:02d}",
            directory=Path(f"S{i + 1:02d}"),
            ground_truth=Path(f"S{i + 1:02d}/GT.jpg"),
            candidates=tuple(Path(f"S{i + 1:02d}/{j + 1:02d}.png") for j in range(3)),
        ))
    names = ["signal_a", "signal_b", "signal_c", "noise"]
    return LabelledFeatures(groups, names, np.stack(positives), negatives)


class TestRealDataContract(unittest.TestCase):
    def test_labelled_loader_excludes_gt_from_alternatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "A01"
            group.mkdir()
            for name, value in (("GT.jpg", 200), ("02.png", 120), ("10.png", 80), ("01.png", 30)):
                _write(group / name, value)
            (group / "README.txt").write_text("not an image", encoding="utf-8")
            groups = load_labelled_groups(root)
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0].name, "A01")
            self.assertEqual(groups[0].ground_truth.name, "GT.jpg")
            # Natural numeric order: 01, 02, 10; GT is a positive, not a negative.
            self.assertEqual(groups[0].candidate_ids, ("01", "02", "10"))

    def test_blind_loader_and_csv_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "B01"
            group.mkdir()
            for name in ("01.png", "02.png", "03.png"):
                _write(group / name, 100)
            groups = load_blind_groups(root)
            self.assertIsNone(groups[0].ground_truth)
            self.assertEqual(groups[0].candidate_ids, ("01", "02", "03"))
            csv_path = root / "submission.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["folder", "ranking"])
                writer.writerow(["B01", "02|01|03"])
            self.assertEqual(validate_ranking_csv(csv_path, groups), [])
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["folder", "ranking"])
                writer.writerow(["B01", "02|02|01"])
            problems = validate_ranking_csv(csv_path, groups)
            self.assertTrue(any("duplicate" in problem.lower() for problem in problems))


class TestCandidateFeatures(unittest.TestCase):
    def test_schema_is_finite_and_stable(self):
        rng = np.random.default_rng(0)
        # Smooth random fields avoid the degenerate all-constant corner case.
        base = rng.integers(0, 256, (180, 240, 3), dtype=np.uint8)
        image = cv2.GaussianBlur(base, (0, 0), 1.2)
        first = extract_candidate_features(image, FeatureConfig())
        second = extract_candidate_features(image, FeatureConfig())
        self.assertEqual(list(first), list(second))
        self.assertTrue(all(np.isfinite(list(first.values()))))
        for name in (
            "log_laplacian_var", "symmetry_lr", "border_gradient_ratio",
            "spectral_border_mass", "colour_sal_border_mass", "log_aspect",
        ):
            self.assertIn(name, first)
        self.assertAlmostEqual(first["log_aspect"], np.log(240 / 180), places=6)

    def test_constant_image_is_handled(self):
        image = np.full((90, 120, 3), 127, dtype=np.uint8)
        features = extract_candidate_features(image)
        self.assertTrue(all(np.isfinite(list(features.values()))))
        self.assertEqual(features["log_laplacian_var"], 0.0)

    def test_unicode_path_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文测试.png"
            write_image(path, np.full((80, 120, 3), 100, dtype=np.uint8))
            features = features_for_path(path)
            self.assertGreater(len(features), 50)


class TestPreferenceRanker(unittest.TestCase):
    def test_learns_signal_and_roundtrips(self):
        data = _synthetic_training_data()
        model = PairwiseLogisticRanker(l2=0.01).fit(
            data.positives, data.negatives, data.feature_names,
        )
        self.assertTrue(model.training_.converged)
        self.assertEqual(model.training_.pairs, 24)
        self.assertGreater(model.weights_[0], 0.3)
        # The third cue points towards the alternatives, so its learned weight
        # must be negative for a higher-is-better preference score.
        self.assertLess(model.weights_[2], -0.1)
        for i in range(len(data.groups)):
            positive = float(model.predict(data.positives[i:i + 1])[0])
            self.assertGreater(positive, model.predict(data.negatives[i]).max())
        contributions = model.contributions(data.positives[:2])
        scores = model.predict(data.positives[:2])
        np.testing.assert_allclose(contributions.sum(axis=1), scores)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            model.save(path)
            loaded = PairwiseLogisticRanker.load(path)
            np.testing.assert_allclose(loaded.predict(data.negatives[0]),
                                       model.predict(data.negatives[0]))
            self.assertEqual(loaded.feature_names, model.feature_names)


class TestEvaluationAndPrediction(unittest.TestCase):
    def test_group_disjoint_evaluation_and_report(self):
        data = _synthetic_training_data()
        model = PairwiseLogisticRanker(l2=0.01).fit(
            data.positives, data.negatives, data.feature_names,
        )
        result = leave_one_group_out(data, l2=0.01)
        self.assertEqual(result["summary"]["groups"], 8)
        self.assertEqual(result["summary"]["pairs"], 24)
        self.assertEqual(result["summary"]["top1_correct"], 8)
        # Every group's own scene is absent from training in its held-out fold.
        self.assertEqual(result["per_group"][0]["folder"], "S01")
        baseline = random_ranking_baseline(data.groups)
        self.assertAlmostEqual(baseline["pairwise_accuracy"], 0.5)
        self.assertAlmostEqual(baseline["top1_accuracy"], 0.25)
        report = build_training_report(
            data, model, n_splits=4, n_repeats=3, seed=1,
        )
        self.assertEqual(report["model"]["trainable_parameters"], 4)
        self.assertEqual(report["feature_count"], 4)
        self.assertEqual(report["repeated_group_cv"]["summary"]["pairs_total"], 24 * 3)

    def test_rank_group_explanation_and_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups: list[SeriesGroup] = []
            for gi in range(4):
                directory = root / f"B{gi + 1:02d}"
                directory.mkdir()
                for ii in range(2):
                    base = 40 + 25 * ii + 20 * gi
                    image = np.zeros((180, 240, 3), dtype=np.uint8)
                    image[:] = base
                    image[ii * 70:ii * 70 + 60, :, :] = 235
                    write_image(directory / f"{ii + 1:02d}.png", image)
                groups.append(SeriesGroup(
                    directory.name, directory, None,
                    (directory / "01.png", directory / "02.png"),
                ))
            mappings = [features_for_path(p) for p in (
                groups[0].candidates[0], groups[0].candidates[1],
                groups[1].candidates[0], groups[1].candidates[1],
            )]
            names = list(mappings[0].keys())
            matrix = np.array([[m[n] for n in names] for m in mappings])
            # Arbitrary fitted score for testing I/O and explanations.
            model = PairwiseLogisticRanker(l2=1.0).fit(
                matrix[[0, 2]], [matrix[1:2], matrix[3:4]], names,
            )
            output = root / "submission.csv"
            detailed, _ = write_submission_csv(model, groups, output)
            self.assertEqual(len(detailed), 4)
            with output.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(list(rows[0]), ["folder", "ranking"])
            self.assertEqual(len(rows), 4)
            for group in groups:
                first = detailed[group.name][0]
                self.assertEqual(first["rank"], 1)
                self.assertAlmostEqual(
                    sum(first["contributions"].values()), first["score"], places=9,
                )
            payload = predictions_as_json(model, groups[:1])
            self.assertEqual(payload["groups"]["B01"]["ranking"],
                             [r["id"] for r in detailed["B01"]])
            # The same trained weights can be steered without refitting.
            controls = SelectionControls.from_preset(
                "detail_focus", {"color": -1.0},
            )
            controlled_path = root / "controlled.csv"
            controlled, _ = write_submission_csv(
                model, groups, controlled_path, controls=controls,
            )
            self.assertEqual(validate_ranking_csv(controlled_path, groups), [])
            payload = predictions_as_json(model, groups[:1], controls=controls)
            self.assertEqual(payload["controls"]["name"], "detail_focus+custom")
            for records in controlled.values():
                for candidate in records:
                    self.assertAlmostEqual(
                        sum(candidate["contributions"].values()),
                        candidate["score"], places=9,
                    )


if __name__ == "__main__":
    unittest.main()
