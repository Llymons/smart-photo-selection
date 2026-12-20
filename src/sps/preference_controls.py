"""User-controllable emphasis for the final photo preference ranker.

The trained model is the default ("balanced") selector.  Controllable selection
lets a user say *which aesthetic cues matter more today* without retraining:

    effective_weight[j] = emphasis[group_of(j)] * learned_weight[j]

The four controls partition all 71 descriptors, so every learned contribution
has one clear owner.  A factor of 1 keeps the validated default exactly; 0
switches a cue family off; values above 1 emphasise its learned direction;
negative values reverse that learned direction.  These are optional user
preferences, not additional supervised labels and not a claim of higher
accuracy against human ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np


CONTROL_ORDER = ("detail", "tone", "color", "composition")

CONTROL_LABELS = {
    "detail": "清晰度与细节",
    "tone": "影调与曝光",
    "color": "色彩表现",
    "composition": "构图与平衡",
}

CONTROL_DESCRIPTIONS = {
    "detail": "清晰度、边缘与高频纹理等细节线索。数值越大越强调模型学到的清晰度偏好。",
    "tone": "亮度、对比、动态范围及高光/阴影截断等影调线索。",
    "color": "饱和度、色彩丰富度、色相复杂度等色彩线索。模型学到的方向偏克制、避免过饱和；负值可反转此方向。",
    "composition": "对称性、主体位置、显著区域、边缘简洁度、画面平衡与画幅等构图线索。",
}

# Explicit ownership is intentional: an experiment must never silently put a
# new descriptor into the wrong user-facing control.  Tests verify that these
# sets form an exact, disjoint partition of the extracted feature schema.
CONTROL_FEATURES: dict[str, tuple[str, ...]] = {
    "detail": (
        "log_laplacian_var",
        "log_tenengrad",
        "gradient_mean",
        "edge_density",
        "log_highpass_std",
        "high_frequency_abs",
        "log_centre_laplacian_var",
        "lum_std_local",
    ),
    "tone": (
        "lum_mean",
        "lum_std",
        "lum_entropy",
        "lum_dynamic_range",
        "lum_shadow_fraction",
        "lum_highlight_fraction",
        "lum_clipped_fraction",
        "lum_mean_offset",
        "lum_skew",
    ),
    "color": (
        "sat_mean",
        "sat_std",
        "sat_high_fraction",
        "sat_low_fraction",
        "hue_entropy",
        "colorfulness",
        "color_rg_std",
        "color_yb_std",
        "color_rg_mean",
        "color_yb_mean",
        "chroma_red",
        "chroma_green",
        "chroma_blue",
    ),
    "composition": (
        "log_aspect",
        "log_aspect_sq",
        "aspect_standardness",
        "border_gradient_ratio",
        "symmetry_lr",
        "centre_lum_minus_surround",
        "centre_sat_minus_surround",
        "spectral_cx",
        "spectral_cy",
        "spectral_centre_offset_x",
        "spectral_centre_offset_y",
        "spectral_centre_distance",
        "spectral_thirds_distance_x",
        "spectral_thirds_distance_y",
        "spectral_thirds_distance",
        "spectral_lr_imbalance",
        "spectral_tb_imbalance",
        "spectral_border_mass",
        "spectral_entropy",
        "spectral_concentration",
        "spectral_peak_mean",
        "spectral_bbox_area",
        "spectral_min_margin",
        "spectral_border_touch_count",
        "colour_sal_cx",
        "colour_sal_cy",
        "colour_sal_centre_offset_x",
        "colour_sal_centre_offset_y",
        "colour_sal_centre_distance",
        "colour_sal_thirds_distance_x",
        "colour_sal_thirds_distance_y",
        "colour_sal_thirds_distance",
        "colour_sal_lr_imbalance",
        "colour_sal_tb_imbalance",
        "colour_sal_border_mass",
        "colour_sal_entropy",
        "colour_sal_concentration",
        "colour_sal_peak_mean",
        "colour_sal_bbox_area",
        "colour_sal_min_margin",
        "colour_sal_border_touch_count",
    ),
}

FEATURE_TO_CONTROL: dict[str, str] = {
    feature: control
    for control, features in CONTROL_FEATURES.items()
    for feature in features
}
if len(FEATURE_TO_CONTROL) != sum(map(len, CONTROL_FEATURES.values())):
    raise RuntimeError("A descriptor was assigned to more than one control")


MIN_EMPHASIS = -3.0
MAX_EMPHASIS = 3.0


@dataclass(frozen=True)
class ControlPreset:
    """A documented starting point; every field is an emphasis multiplier."""

    key: str
    label: str
    description: str
    emphasis: Mapping[str, float]


PRESETS: dict[str, ControlPreset] = {
    "balanced": ControlPreset(
        "balanced", "均衡（训练默认）", "完整使用从人工偏好学到的权重，保持已验证的默认结果。", {},
    ),
    "detail_focus": ControlPreset(
        "detail_focus", "清晰细节优先", "把清晰度与细节类的已学权重放大到 2 倍，其余线索保持默认。",
        {"detail": 2.0},
    ),
    "composition_focus": ControlPreset(
        "composition_focus", "构图平衡优先", "把对称性、主体布局、画面平衡等已学权重放大到 2 倍，其余保持默认。",
        {"composition": 2.0},
    ),
    "vivid_color": ControlPreset(
        "vivid_color", "明艳色彩优先", "把色彩类已学权重取反：更偏好鲜明、饱和的方向，而不是训练标签中学到的克制色彩方向。",
        {"color": -1.0},
    ),
}


class SelectionControls:
    """Validated multipliers for the four interpretable preference controls."""

    def __init__(
        self,
        emphasis: Mapping[str, float] | None = None,
        *,
        name: str = "custom",
    ):
        values = {control: 1.0 for control in CONTROL_ORDER}
        if emphasis:
            for key, value in emphasis.items():
                if key not in CONTROL_ORDER:
                    raise KeyError(
                        f"Unknown control {key!r}; choose from {list(CONTROL_ORDER)}"
                    )
                numeric = float(value)
                if not math.isfinite(numeric):
                    raise ValueError(f"Control {key!r} must be finite")
                if not MIN_EMPHASIS <= numeric <= MAX_EMPHASIS:
                    raise ValueError(
                        f"Control {key!r}={numeric} outside "
                        f"[{MIN_EMPHASIS}, {MAX_EMPHASIS}]"
                    )
                values[key] = numeric
        self._emphasis = MappingProxyType(values)
        self.name = name

    @property
    def emphasis(self) -> Mapping[str, float]:
        return self._emphasis

    @classmethod
    def default(cls) -> "SelectionControls":
        return cls.from_preset("balanced")

    @classmethod
    def from_preset(
        cls,
        name: str = "balanced",
        overrides: Mapping[str, float] | None = None,
    ) -> "SelectionControls":
        if name not in PRESETS:
            raise KeyError(f"Unknown preset {name!r}; choose from {list(PRESETS)}")
        values = dict(PRESETS[name].emphasis)
        changed = False
        if overrides:
            values.update({k: float(v) for k, v in overrides.items()})
            changed = True
        return cls(values, name=f"{name}+custom" if changed else name)

    def factor_for(self, feature_name: str) -> float:
        try:
            control = FEATURE_TO_CONTROL[feature_name]
        except KeyError as exc:
            raise KeyError(f"Feature {feature_name!r} has no control owner") from exc
        return float(self._emphasis[control])

    def effective_weights(
        self,
        weights: np.ndarray,
        feature_names: Sequence[str],
    ) -> np.ndarray:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(feature_names),):
            raise ValueError("weights and feature_names have different lengths")
        factors = np.array(
            [self.factor_for(name) for name in feature_names], dtype=np.float64,
        )
        return weights * factors

    def is_default(self) -> bool:
        return all(value == 1.0 for value in self._emphasis.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_default": self.is_default(),
            "emphasis": dict(self._emphasis),
            "labels": dict(CONTROL_LABELS),
        }

    def __repr__(self) -> str:
        values = ", ".join(f"{k}={self._emphasis[k]:g}" for k in CONTROL_ORDER)
        return f"SelectionControls(name={self.name!r}, {values})"


def parse_control_overrides(expressions: Sequence[str]) -> dict[str, float]:
    """Parse repeated CLI arguments such as ``["detail=2", "color=-1"]``."""
    parsed: dict[str, float] = {}
    for expression in expressions:
        if "=" not in expression:
            raise ValueError(f"Expected NAME=VALUE, got {expression!r}")
        key, raw = expression.split("=", 1)
        key = key.strip()
        try:
            parsed[key] = float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric emphasis in {expression!r}") from exc
    return parsed
