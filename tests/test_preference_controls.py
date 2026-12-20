"""Tests for user-controllable selection without changing trained weights."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sps.candidate_features import extract_candidate_features  # noqa: E402
from sps.preference_controls import (  # noqa: E402
    CONTROL_FEATURES,
    CONTROL_ORDER,
    FEATURE_TO_CONTROL,
    PRESETS,
    SelectionControls,
    parse_control_overrides,
)
from sps.preference_ranker import PairwiseLogisticRanker  # noqa: E402


def _fitted_dummy() -> tuple[PairwiseLogisticRanker, list[str]]:
    rng = np.random.default_rng(11)
    # One real descriptor from each control family, in CONTROL_ORDER.
    names = ["log_laplacian_var", "lum_mean", "colorfulness", "symmetry_lr"]
    positives = rng.normal(size=(5, 4)) + np.array([1.0, 0.2, -0.3, 0.1])
    negatives = [rng.normal(size=(3, 4)) for _ in range(5)]
    model = PairwiseLogisticRanker(l2=0.2).fit(positives, negatives, names)
    return model, names


class TestControlSchema(unittest.TestCase):
    def test_controls_partition_the_extracted_feature_schema(self):
        features = extract_candidate_features(
            np.random.default_rng(3).integers(0, 256, (96, 144, 3), dtype=np.uint8)
        )
        self.assertEqual(set(CONTROL_ORDER), set(CONTROL_FEATURES))
        assigned = [name for group in CONTROL_FEATURES.values() for name in group]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(FEATURE_TO_CONTROL), set(features))
        self.assertEqual(set(assigned), set(features))
        self.assertEqual(len(assigned), 71)

    def test_presets_and_override_merge(self):
        self.assertTrue(SelectionControls.default().is_default())
        self.assertEqual(dict(SelectionControls.default().emphasis),
                         {"detail": 1.0, "tone": 1.0, "color": 1.0, "composition": 1.0})
        self.assertEqual(dict(PRESETS["detail_focus"].emphasis), {"detail": 2.0})
        self.assertEqual(dict(PRESETS["vivid_color"].emphasis), {"color": -1.0})
        custom = SelectionControls.from_preset("detail_focus", {"color": -1.0})
        self.assertEqual(dict(custom.emphasis),
                         {"detail": 2.0, "tone": 1.0, "color": -1.0, "composition": 1.0})
        self.assertEqual(custom.name, "detail_focus+custom")

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(KeyError):
            SelectionControls({"unknown": 2.0})
        with self.assertRaises(ValueError):
            SelectionControls({"detail": float("nan")})
        with self.assertRaises(ValueError):
            SelectionControls({"detail": 3.5})
        with self.assertRaises(ValueError):
            SelectionControls({"detail": -3.5})
        with self.assertRaises(KeyError):
            SelectionControls.from_preset("missing")

    def test_parse_repeated_cli_overrides(self):
        parsed = parse_control_overrides(["detail=2", "color=-1.0", "tone = 0"])
        self.assertEqual(parsed, {"detail": 2.0, "color": -1.0, "tone": 0.0})
        with self.assertRaises(ValueError):
            parse_control_overrides(["detail"])
        with self.assertRaises(ValueError):
            parse_control_overrides(["detail=high"])


class TestControlledRanking(unittest.TestCase):
    def test_balanced_controls_leave_model_exactly_unchanged(self):
        model, names = _fitted_dummy()
        base_weights = model.weights_.copy()
        samples = np.random.default_rng(5).normal(size=(6, 4))
        base_scores = model.predict(samples)
        base_contributions = model.contributions(samples)
        balanced = SelectionControls.default()
        np.testing.assert_array_equal(model.effective_weights(balanced), base_weights)
        np.testing.assert_array_equal(model.predict(samples, controls=balanced), base_scores)
        np.testing.assert_array_equal(
            model.contributions(samples, controls=balanced), base_contributions,
        )
        # Controlling prediction never modifies the stored learned parameters.
        np.testing.assert_array_equal(model.weights_, base_weights)

    def test_control_multiplies_only_its_own_family(self):
        # Use a real model artifact only if it exists; the formula is also
        # verified on an independent fitted toy model below.
        model, names = _fitted_dummy()
        controls = SelectionControls({"detail": 2.0, "color": 0.0})
        effective = controls.effective_weights(model.weights_, names)
        np.testing.assert_allclose(effective, model.weights_ * np.array([2.0, 1.0, 0.0, 1.0]))
        self.assertEqual(controls.factor_for("log_laplacian_var"), 2.0)
        self.assertEqual(controls.factor_for("colorfulness"), 0.0)
        self.assertEqual(controls.factor_for("lum_mean"), 1.0)
        self.assertEqual(controls.factor_for("symmetry_lr"), 1.0)

    def test_contributions_decompose_controlled_scores(self):
        model, names = _fitted_dummy()
        samples = np.random.default_rng(8).normal(size=(4, 4))
        controls = SelectionControls({"detail": 0.25, "tone": 1.5, "color": -1.0, "composition": 0.0})
        scores = model.predict(samples, controls=controls)
        contributions = model.contributions(samples, controls=controls)
        np.testing.assert_allclose(contributions.sum(axis=1), scores, atol=1e-12)
        self.assertFalse(np.allclose(scores, model.predict(samples)))

    def test_reversing_a_family_reverses_its_contribution(self):
        # Isolate one non-zero learned weight in each family.
        model, _ = _fitted_dummy()
        model.mean_ = np.zeros(4)
        model.scale_ = np.ones(4)
        model.weights_ = np.array([1.0, 2.0, 3.0, 4.0])
        positive = SelectionControls({"detail": 2.0, "tone": 0.0, "color": -1.0, "composition": 3.0})
        np.testing.assert_allclose(model.effective_weights(positive), [2.0, 0.0, -3.0, 12.0])
        np.testing.assert_allclose(
            model.contributions(np.ones((1, 4)), controls=positive),
            [[2.0, 0.0, -3.0, 12.0]],
        )


if __name__ == "__main__":
    unittest.main()
