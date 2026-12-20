"""Tests for explainable decision cards and control flip thresholds."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sps.preference_controls import CONTROL_ORDER, SelectionControls  # noqa: E402
from sps.selection_insights import (  # noqa: E402
    build_selection_insights,
    build_review_queue,
    control_flip_thresholds,
    criterion_contributions,
    describe_top_two,
)


def _record(name: str, score: float, **groups: float) -> dict:
    """Make a record whose raw contributions sum to score and group totals."""
    representative = {
        "detail": "log_laplacian_var",
        "tone": "lum_mean",
        "color": "colorfulness",
        "composition": "symmetry_lr",
    }
    contributions = {representative[key]: float(value) for key, value in groups.items()}
    total = sum(groups.values())
    # Put any residual on an owned feature so sum(raw contributions) == score.
    tone_key = representative["tone"]
    contributions[tone_key] = contributions.get(tone_key, 0.0) + score - total
    return {"id": name, "score": float(score), "contributions": contributions}


class TestDecisionCards(unittest.TestCase):
    def test_contributions_are_grouped_without_loss(self):
        record = _record(
            "01", 3.0, detail=1.0, tone=0.0, color=0.5, composition=1.5,
        )
        totals = criterion_contributions(record["contributions"])
        self.assertEqual(list(totals), list(CONTROL_ORDER))
        self.assertAlmostEqual(sum(totals.values()), record["score"])
        self.assertAlmostEqual(totals["detail"], 1.0)
        self.assertAlmostEqual(totals["tone"], 0.0)
        with self.assertRaises(KeyError):
            criterion_contributions({"invented_feature": 1.0})

    def test_top_two_card_reports_advantages_and_tradeoffs(self):
        records = [
            _record("07", 3.0, detail=1.0, tone=0.0, color=0.4, composition=1.6),
            _record("06", 2.0, detail=0.5, tone=0.2, color=0.3, composition=1.0),
            _record("01", 0.0, detail=0.0, tone=0.0, color=0.0, composition=0.0),
        ]
        card = describe_top_two(records)
        self.assertEqual(card["selected"], "07")
        self.assertEqual(card["runner_up"], "06")
        self.assertAlmostEqual(card["score_margin"], 1.0)
        self.assertAlmostEqual(card["relative_margin"], 1.0 / 3.0)
        self.assertEqual(card["margin_level"], "clear")
        self.assertFalse(card["review_by_margin"])
        deltas = {item["control"]: item["advantage_vs_runner"] for item in card["criteria"]}
        self.assertAlmostEqual(deltas["detail"], 0.5)
        self.assertAlmostEqual(deltas["tone"], -0.2)
        self.assertAlmostEqual(deltas["color"], 0.1)
        self.assertAlmostEqual(deltas["composition"], 0.6)
        self.assertEqual(card["advantages"], ["composition", "detail", "color"])
        self.assertEqual(card["tradeoffs"], ["tone"])
        self.assertIn("模型首选 07", card["summary"])
        self.assertIn("构图与平衡（+0.600）", card["summary"])
        self.assertIn("影调与曝光（-0.200）", card["summary"])

    def test_small_relative_gap_and_edge_cases(self):
        records = [
            _record("03", 2.010, detail=1.0, tone=0.0, color=0.0, composition=1.010),
            _record("02", 2.000, detail=1.0, tone=0.0, color=0.0, composition=1.000),
            _record("01", 0.0, detail=0.0, tone=0.0, color=0.0, composition=0.0),
        ]
        card = describe_top_two(records)
        self.assertEqual(card["margin_level"], "narrow")
        self.assertTrue(card["review_by_margin"])
        single = describe_top_two(records[:1])
        self.assertEqual(single["margin_level"], "single_candidate")
        self.assertFalse(single["review_by_margin"])
        tied = describe_top_two([records[1], records[1]])
        self.assertEqual(tied["score_margin"], 0.0)
        self.assertTrue(tied["review_by_margin"])
        self.assertIn("同分", tied["summary"])


class TestFlipThresholds(unittest.TestCase):
    def test_exact_linear_threshold_and_direction(self):
        # At factor=1: top=3, runner=2. Raising detail by one adds 1 to the
        # top and 2 to the runner, so they tie exactly at factor=2.
        records = [
            _record("04", 3.0, detail=1.0, tone=0.0, color=0.0, composition=2.0),
            _record("02", 2.0, detail=2.0, tone=0.0, color=0.0, composition=0.0),
            _record("01", 0.0, detail=0.0, tone=0.0, color=0.0, composition=0.0),
        ]
        result = control_flip_thresholds(records)
        increased = result["controls"]["detail"]["increase"]
        self.assertIsNotNone(increased)
        self.assertEqual(increased["challenger"], "02")
        self.assertAlmostEqual(increased["factor"], 2.0)
        self.assertEqual(increased["relation"], "ties_at_threshold_flips_beyond")
        # Recompute scores using the documented linear rule.
        totals = [criterion_contributions(r["contributions"]) for r in records]
        t = increased["factor"]
        new_scores = [r["score"] + (t - 1.0) * g["detail"]
                      for r, g in zip(records, totals)]
        self.assertAlmostEqual(new_scores[0], new_scores[1])
        scores_beyond = [r["score"] + (t + 0.001 - 1.0) * g["detail"]
                         for r, g in zip(records, totals)]
        self.assertGreater(scores_beyond[1], scores_beyond[0])

        # Decreasing composition: top loses 2 per unit while runner loses 0,
        # so the runner catches after reducing the factor from 1 to 0.5.
        decreased = result["controls"]["composition"]["decrease"]
        self.assertIsNotNone(decreased)
        self.assertEqual(decreased["challenger"], "02")
        self.assertAlmostEqual(decreased["factor"], 0.5)

    def test_nonpositive_current_factor_is_not_extrapolated(self):
        records = [
            _record("01", 1.0, detail=1.0, composition=1.0),
            _record("02", 0.0, detail=0.0, composition=0.0),
        ]
        result = control_flip_thresholds(
            records, active_emphasis={"color": -1.0, "tone": 0.0},
        )
        self.assertFalse(result["controls"]["color"]["available"])
        self.assertIsNone(result["controls"]["color"]["increase"])
        self.assertFalse(result["controls"]["tone"]["available"])
        self.assertTrue(result["controls"]["detail"]["available"])

    def test_builder_embeds_controls_and_thresholds(self):
        detailed = {
            "B01": [
                _record("04", 3.0, detail=1.0, tone=0.0, color=0.0, composition=2.0),
                _record("02", 2.0, detail=2.0, tone=0.0, color=0.0, composition=0.0),
            ],
        }
        controls = SelectionControls.from_preset("detail_focus")
        payload = build_selection_insights(detailed, controls=controls)
        self.assertEqual(payload["controls"]["name"], "detail_focus")
        card = payload["groups"]["B01"]
        self.assertEqual(card["selected"], "04")
        self.assertIn("flip_thresholds", card)
        self.assertIn("not calibrated probabilities", payload["caveat"])

    def test_review_queue_combines_two_advisory_signals(self):
        insights = {
            "groups": {
                "B01": {"selected": "04", "runner_up": "02",
                        "score_margin": 4.0, "relative_margin": 0.6,
                        "margin_level": "clear", "review_by_margin": False},
                "B03": {"selected": "01", "runner_up": "04",
                        "score_margin": 0.1, "relative_margin": 0.02,
                        "margin_level": "narrow", "review_by_margin": True},
                "B04": {"selected": "07", "runner_up": "06",
                        "score_margin": 0.4, "relative_margin": 0.07,
                        "margin_level": "moderate", "review_by_margin": False},
            },
        }
        stability = {
            "groups": {
                "B01": {"base_top_support": 20, "refits": 20, "stability_level": "high"},
                "B03": {"base_top_support": 16, "refits": 20, "stability_level": "medium"},
                "B04": {"base_top_support": 16, "refits": 20, "stability_level": "medium"},
            },
        }
        queue = build_review_queue(insights, stability)
        self.assertEqual(queue["summary"], {"review_groups": 2, "total_groups": 3})
        self.assertEqual([item["folder"] for item in queue["queue"]], ["B03", "B04"])
        self.assertEqual(queue["queue"][0]["reasons"],
                         ["relative_score_gap_narrow", "refit_consensus_not_high"])
        self.assertEqual(queue["queue"][1]["reasons"], ["refit_consensus_not_high"])
        self.assertIn("not an error probability", queue["method"])


if __name__ == "__main__":
    unittest.main()
