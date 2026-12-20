"""Tk-independent application state for the desktop selection workbench.

Keeping loading, cached feature scoring, controls and export in this module
makes the GUI logic unit-testable without creating windows.  The visual layer
lives in :mod:`sps.gui`.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .candidate_features import (
    FeatureConfig,
    features_for_path,
    vector_from_mapping,
)
from .final_data import (
    SeriesGroup,
    load_blind_groups,
    validate_ranking_csv,
)
from .preference_controls import (
    CONTROL_ORDER,
    PRESETS,
    SelectionControls,
)
from .preference_ranker import PairwiseLogisticRanker
from .selection_insights import (
    control_flip_thresholds,
    describe_top_two,
)
from .stability import groups_fingerprint


def project_root() -> Path:
    """Repository root in editable runs."""
    return Path(__file__).resolve().parents[2]


def bundle_base() -> Path:
    """Directory where PyInstaller extracts bundled data (or project root)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return project_root()


def resource_path(name: str) -> Path | None:
    """Locate a model resource in frozen bundle, managed models/, or outputs/."""
    candidates = [
        bundle_base() / "models" / name,
        Path(sys.executable).resolve().parent / "models" / name
        if getattr(sys, "frozen", False) else project_root() / "models" / name,
        project_root() / "outputs" / "final" / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def asset_path(name: str) -> Path | None:
    candidates = [
        bundle_base() / "assets" / name,
        bundle_base() / "sps" / "assets" / name,
        project_root() / "src" / "sps" / "assets" / name,
        project_root() / "assets" / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_data_root() -> Path | None:
    """Best-effort local demo dataset lookup; never touches the network."""
    anchors = [Path.cwd(), Path(sys.executable).resolve().parent, project_root()]
    seen: set[Path] = set()
    for anchor in anchors:
        for base in [anchor, *anchor.parents]:
            if base in seen:
                continue
            seen.add(base)
            for name in ("testB", "testA"):
                candidate = base / name
                if candidate.is_dir():
                    return candidate
    return None


class WorkspaceError(RuntimeError):
    """User-facing data/model loading error."""


class SelectionWorkspace:
    """A loaded model plus one dataset root and lazily cached descriptors."""

    def __init__(
        self,
        model: PairwiseLogisticRanker,
        config: FeatureConfig | None = None,
    ):
        self.model = model
        self.config = config or FeatureConfig()
        self.root: Path | None = None
        self.groups: list[SeriesGroup] = []
        self._matrices: dict[str, np.ndarray] = {}
        self._stability: dict[str, Any] | None = None

    @classmethod
    def from_model_path(
        cls,
        model_path: str | Path,
        config: FeatureConfig | None = None,
    ) -> "SelectionWorkspace":
        try:
            model = PairwiseLogisticRanker.load(model_path)
        except Exception as exc:
            raise WorkspaceError(f"无法读取模型文件：{model_path}\n{exc}") from exc
        return cls(model, config)

    # ------------------------------------------------------------------ #
    # Data and stability resources
    # ------------------------------------------------------------------ #
    @property
    def group_names(self) -> list[str]:
        return [group.name for group in self.groups]

    @property
    def candidate_count(self) -> int:
        return sum(len(group.candidates) for group in self.groups)

    def load_root(self, root: str | Path) -> list[SeriesGroup]:
        root = Path(root).expanduser().resolve()
        try:
            groups = load_blind_groups(root)
        except Exception as exc:
            raise WorkspaceError(f"无法读取组照目录：{root}\n{exc}") from exc
        self.root = root
        self.groups = groups
        self._matrices.clear()
        self._stability = None
        return groups

    def group(self, name: str) -> SeriesGroup:
        for group in self.groups:
            if group.name == name:
                return group
        raise KeyError(f"Unknown group: {name}")

    def attach_stability(
        self,
        report: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        """Attach a refit report only when its group/ID fingerprint matches."""
        self._stability = None
        if not report:
            return False, "未加载重训稳定性报告"
        if not isinstance(report, dict) or "groups" not in report:
            return False, "稳定性报告格式不兼容"
        expected = report.get("blind_fingerprint")
        if not expected or expected != groups_fingerprint(self.groups):
            return False, "稳定性报告与当前组照目录不匹配，仅显示分差提示"
        missing = [g.name for g in self.groups if g.name not in report["groups"]]
        if missing:
            return False, f"稳定性报告缺少当前场景：{', '.join(missing[:3])}"
        self._stability = report
        return True, f"已匹配重训稳定性报告（{report.get('refits', '?')} 次留一重训）"

    def stability_for(self, group_name: str) -> dict[str, Any] | None:
        if self._stability is None:
            return None
        return self._stability["groups"].get(group_name)

    # ------------------------------------------------------------------ #
    # Scoring and explanations
    # ------------------------------------------------------------------ #
    def _matrix(self, group: SeriesGroup) -> np.ndarray:
        if group.name not in self._matrices:
            rows = []
            for path in group.candidates:
                mapping = features_for_path(path, self.config)
                rows.append(vector_from_mapping(mapping, self.model.feature_names))
            self._matrices[group.name] = np.stack(rows)
        return self._matrices[group.name]

    def evaluate(
        self,
        group_name: str,
        controls: SelectionControls | None = None,
    ) -> dict[str, Any]:
        """Score a cached group and produce its decision card in one pass."""
        group = self.group(group_name)
        controls = controls or SelectionControls.default()
        matrix = self._matrix(group)
        scores = self.model.predict(matrix, controls=controls)
        contributions = self.model.contributions(matrix, controls=controls)
        records: list[dict[str, Any]] = []
        for index, path in enumerate(group.candidates):
            records.append({
                "id": path.stem,
                "name": path.name,
                "path": str(path),
                "score": float(scores[index]),
                "contributions": {
                    feature: float(contributions[index, j])
                    for j, feature in enumerate(self.model.feature_names)
                },
            })
        records.sort(key=lambda item: (-item["score"], item["id"]))
        for rank, record in enumerate(records, start=1):
            record["rank"] = rank
        card = describe_top_two(records)
        card["flip_thresholds"] = control_flip_thresholds(
            records, active_emphasis=controls.emphasis,
        )
        stable = self.stability_for(group_name)
        review_reasons: list[str] = []
        if card["review_by_margin"]:
            review_reasons.append("相对分差较小")
        # The refit report was produced for the frozen balanced model.  It is
        # still useful as reference under user controls, but must not be
        # presented as stability evidence for a newly steered top pick.
        if controls.is_default() and stable is not None and stable["stability_level"] != "high":
            review_reasons.append("重训共识未达高")
        return {
            "folder": group_name,
            "records": records,
            "card": card,
            "stability": stable,
            "review_recommended": bool(review_reasons),
            "review_reasons": review_reasons,
        }

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def export_all_csv(
        self,
        controls: SelectionControls | None,
        path: str | Path,
    ) -> tuple[Path, float]:
        if not self.groups:
            raise WorkspaceError("尚未打开组照目录")
        controls = controls or SelectionControls.default()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        rows = []
        for group in self.groups:
            evaluated = self.evaluate(group.name, controls)
            rows.append((
                group.name,
                "|".join(item["id"] for item in evaluated["records"]),
            ))
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["folder", "ranking"])
            writer.writerows(rows)
        elapsed = time.perf_counter() - start
        problems = validate_ranking_csv(destination, self.groups)
        if problems:
            raise WorkspaceError("导出校验失败：" + "；".join(problems))
        return destination, elapsed

    def export_group_csv(
        self,
        group_name: str,
        controls: SelectionControls | None,
        path: str | Path,
    ) -> Path:
        evaluated = self.evaluate(group_name, controls or SelectionControls.default())
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["folder", "ranking"])
            writer.writerow([
                group_name, "|".join(item["id"] for item in evaluated["records"]),
            ])
        return destination


def preset_key_for(controls: SelectionControls) -> str | None:
    """Return matching built-in preset key, or None for a custom mixture."""
    for key in PRESETS:
        preset = SelectionControls.from_preset(key)
        if all(preset.emphasis[c] == controls.emphasis[c] for c in CONTROL_ORDER):
            return key
    return None


def describe_controls(controls: SelectionControls) -> str:
    """Short Chinese summary used in the header status badge."""
    key = preset_key_for(controls)
    if key is not None:
        return f"预设：{PRESETS[key].label}"
    changed = [
        f"{name}={controls.emphasis[name]:g}"
        for name in CONTROL_ORDER if controls.emphasis[name] != 1.0
    ]
    return "自定义：" + "，".join(changed) if changed else "训练默认"
