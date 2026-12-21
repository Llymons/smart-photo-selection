"""Tk-independent tests for desktop workbench logic and exports."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sps.final_data import parse_ranking_csv, validate_ranking_csv  # noqa: E402
from sps.gui_state import (  # noqa: E402
    SelectionWorkspace,
    describe_controls,
    preset_key_for,
    project_root,
    resource_path,
)
from sps.gui import smoke_test  # noqa: E402
from sps.image_ops import write_image  # noqa: E402
from sps.preference_controls import SelectionControls  # noqa: E402
from sps.stability import groups_fingerprint  # noqa: E402


def _make_group(directory: Path, count: int, offset: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(offset)
    for index in range(count):
        image = rng.integers(25, 230, (160 + 8 * index, 220, 3), dtype=np.uint8)
        if index == 0:
            image[::5, ::5] = 240
        write_image(directory / f"{index + 1:02d}.png", image)


class TestWorkspace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "blind"
        _make_group(self.root / "B01", 3, 1)
        _make_group(self.root / "B02", 2, 2)
        model_path = project_root() / "models" / "model.json"
        self.assertTrue(model_path.is_file(), "managed model resource is missing")
        self.workspace = SelectionWorkspace.from_model_path(model_path)
        self.groups = self.workspace.load_root(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_resource_and_group_loading(self):
        self.assertIsNotNone(resource_path("model.json"))
        self.assertEqual(self.workspace.group_names, ["B01", "B02"])
        self.assertEqual(self.workspace.candidate_count, 5)
        self.assertEqual(self.groups[0].candidate_ids, ("01", "02", "03"))
        # A concrete group directory is also accepted by the GUI loader.
        single = SelectionWorkspace.from_model_path(resource_path("model.json"))
        loaded = single.load_root(self.root / "B02")
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].name, "B02")
        self.assertEqual(single.candidate_count, 2)

    def test_evaluation_explanations_and_cached_controls(self):
        default = self.workspace.evaluate("B01", SelectionControls.default())
        records = default["records"]
        self.assertEqual(len(records), 3)
        self.assertEqual([r["rank"] for r in records], [1, 2, 3])
        self.assertTrue(all(records[i]["score"] >= records[i + 1]["score"] for i in range(2)))
        for record in records:
            self.assertAlmostEqual(sum(record["contributions"].values()), record["score"])
        self.assertEqual(default["card"]["selected"], records[0]["id"])
        self.assertIn("flip_thresholds", default["card"])
        self.assertIsNone(default["stability"])

        # Second evaluation uses cached descriptors; steering changes effective
        # scores/contributions but not the learned model artifact.
        weights_before = self.workspace.model.weights_.copy()
        focused = self.workspace.evaluate(
            "B01", SelectionControls.from_preset("composition_focus"),
        )
        np.testing.assert_array_equal(self.workspace.model.weights_, weights_before)
        for record in focused["records"]:
            self.assertAlmostEqual(sum(record["contributions"].values()), record["score"])
        self.assertEqual(focused["card"]["flip_thresholds"]["controls"]["composition"]["current_factor"], 2.0)
        # Refit evidence belongs to the default model and is not used as
        # stability proof for a user-steered pick.
        self.assertEqual(focused["review_reasons"].count("重训共识未达高"), 0)

    def test_stability_attachment_requires_matching_fingerprint(self):
        report = {
            "blind_fingerprint": groups_fingerprint(self.groups),
            "refits": 20,
            "groups": {
                "B01": {"stability_level": "medium", "base_top": "01",
                        "base_top_support": 16, "refits": 20},
                "B02": {"stability_level": "high", "base_top": "01",
                        "base_top_support": 20, "refits": 20},
            },
        }
        ok, _note = self.workspace.attach_stability(report)
        self.assertTrue(ok)
        default = self.workspace.evaluate("B01", SelectionControls.default())
        self.assertIn("重训共识未达高", default["review_reasons"])
        controlled = self.workspace.evaluate("B01", SelectionControls.from_preset("detail_focus"))
        self.assertNotIn("重训共识未达高", controlled["review_reasons"])
        wrong = dict(report, blind_fingerprint="not-this-dataset")
        ok, note = self.workspace.attach_stability(wrong)
        self.assertFalse(ok)
        self.assertIn("不匹配", note)
        self.assertIsNone(self.workspace.stability_for("B01"))

    def test_exports_are_valid_and_reproducible(self):
        default = SelectionControls.default()
        first = Path(self._tmp.name) / "rank.csv"
        second = Path(self._tmp.name) / "rank_again.csv"
        path, _elapsed = self.workspace.export_all_csv(default, first)
        self.workspace.export_all_csv(default, second)
        self.assertEqual(path.read_bytes(), second.read_bytes())
        self.assertEqual(validate_ranking_csv(first, self.groups), [])
        rows = parse_ranking_csv(first)
        self.assertEqual(set(rows), {"B01", "B02"})
        for group in self.groups:
            ids = [r["id"] for r in self.workspace.evaluate(group.name, default)["records"]]
            self.assertEqual(rows[group.name], ids)
        one = Path(self._tmp.name) / "B01.csv"
        self.workspace.export_group_csv("B01", default, one)
        self.assertEqual(parse_ranking_csv(one), {"B01": rows["B01"]})
        custom = Path(self._tmp.name) / "custom.csv"
        self.workspace.export_all_csv(SelectionControls.from_preset("vivid_color"), custom)
        self.assertEqual(validate_ranking_csv(custom, self.groups), [])

    def test_control_descriptions(self):
        self.assertEqual(preset_key_for(SelectionControls.default()), "balanced")
        self.assertEqual(preset_key_for(SelectionControls.from_preset("detail_focus")), "detail_focus")
        custom = SelectionControls({"detail": 1.25, "color": -1.0})
        self.assertIsNone(preset_key_for(custom))
        self.assertIn("detail=1.25", describe_controls(custom))
        self.assertIn("均衡", describe_controls(SelectionControls.default()))


@unittest.skipUnless(sys.platform == "win32", "real Tk window smoke test runs on Windows")
class TestGuiRuntime(unittest.TestCase):
    def test_buttons_tabs_presets_groups_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "blind"
            _make_group(root / "B01", 3, 11)
            # Eleven alternatives = two gallery rows, which must become scrollable.
            _make_group(root / "B02", 11, 22)
            exported = Path(tmp) / "gui_export.csv"
            report = smoke_test(
                data_root=root,
                model_path=project_root() / "models" / "model.json",
                stability_path=None,
                export_path=exported,
            )
            self.assertTrue(report["ok"])
            self.assertEqual(report["groups"], 2)
            self.assertEqual(report["candidates"], 14)
            self.assertEqual(report["first_group"], "B01")
            self.assertEqual(report["balanced_top"], report["balanced_top"].strip())
            self.assertEqual(report["composition_controls"],
                             {"detail": 1.0, "tone": 1.0, "color": 1.0, "composition": 2.0})
            self.assertEqual(report["vivid_controls"],
                             {"detail": 1.0, "tone": 1.0, "color": -1.0, "composition": 1.0})
            self.assertEqual(report["slider_detail_controls"],
                             {"detail": 1.5, "tone": 1.0, "color": 1.0, "composition": 1.0})
            self.assertEqual(report["active_tab_after"], "review")
            self.assertEqual(report["current_group_after"], "B02")
            self.assertGreaterEqual(report["initial_scroll_span"], 0.999)
            scroll = report["scroll_check"]
            self.assertEqual(scroll["group"], "B02")
            self.assertGreater(scroll["content_height"], scroll["viewport_height"])
            self.assertLess(scroll["top_last"], 0.999)
            self.assertFalse(scroll["top_status_visible"])
            self.assertGreaterEqual(scroll["bottom_last"], 0.999)
            self.assertTrue(scroll["bottom_status_visible"])
            self.assertTrue(exported.is_file())
            self.assertEqual(len(parse_ranking_csv(exported)), 2)
            self.assertGreaterEqual(report["window"][0], 1456)
            self.assertGreaterEqual(report["window"][1], 930)


if __name__ == "__main__":
    unittest.main()
