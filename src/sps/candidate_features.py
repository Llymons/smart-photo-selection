"""Image descriptors for the final photo-ranking task.

The mid-term prototype *created* crops.  In the final assignment the candidates
are already cropped, and the task is to rank those complete pictures.  Feeding
them through the old crop generator again can destroy the framing that the
human annotator judged.

This module therefore extracts descriptors from each supplied picture as-is.
All appearance descriptors are computed after resizing to a common height:
testA mixes JPEG ground truths with PNG candidates and pictures have different
pixel sizes.  Without a canonical scale, Laplacian variance and high-frequency
residuals mostly measure source resolution or codec artefacts, not aesthetics.

Only NumPy and OpenCV are required.  The feature names are stable and are stored
in every trained model, so an experiment never silently changes its input
contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for canonical, full-frame feature extraction."""

    canonical_height: int = 256
    saliency_ratio: float = 0.20
    border_fraction: float = 0.06


def canonicalize(image: np.ndarray, height: int = 256) -> np.ndarray:
    """Resize to a common height while preserving the candidate's aspect ratio."""
    if image is None or image.size == 0:
        raise ValueError("Cannot canonicalize an empty image")
    h, w = image.shape[:2]
    if h == height:
        return image.copy()
    width = max(1, int(round(w * height / float(h))))
    interpolation = cv2.INTER_AREA if height < h else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _shannon_entropy(probabilities: np.ndarray, bins: int) -> float:
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    total = float(probabilities.sum())
    if total <= 1e-12 or bins <= 1:
        return 0.0
    p = probabilities / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(bins))


def _photometric_features(image: np.ndarray) -> dict[str, float]:
    """Tone, colour and tonal-distribution descriptors in [0, 1] units."""
    bgr = image.astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    mean = float(gray.mean())
    std = float(gray.std())
    p5, p95 = np.percentile(gray, [5.0, 95.0])
    hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0))

    b, g, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    rgb_sum = bgr.sum(axis=2) + 1e-6

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    saturation = hsv[..., 1] / 255.0
    value = hsv[..., 2] / 255.0
    hue_bins, _ = np.histogram(
        hsv[..., 0], bins=18, range=(0.0, 180.0),
        weights=saturation * value,
    )

    # Centre-surround activity is a low-level visual-appeal cue.  It is kept
    # separate from exposure so the ranker can learn their relative roles.
    local_mean = cv2.GaussianBlur(gray, (0, 0), 8.0)
    local_detail = gray - local_mean

    return {
        "lum_mean": mean,
        "lum_std": std,
        "lum_entropy": _shannon_entropy(hist, 32),
        "lum_dynamic_range": float(p95 - p5),
        "lum_shadow_fraction": float((gray < 0.08).mean()),
        "lum_highlight_fraction": float((gray > 0.92).mean()),
        "lum_clipped_fraction": float(((gray < 0.02) | (gray > 0.98)).mean()),
        "lum_mean_offset": abs(mean - 0.50),
        "lum_std_local": float(local_detail.std()),
        "lum_skew": float(((gray - mean) ** 3).mean() / (std ** 3 + 1e-6)),
        "sat_mean": float(saturation.mean()),
        "sat_std": float(saturation.std()),
        "sat_high_fraction": float((saturation > 0.80).mean()),
        "sat_low_fraction": float((saturation < 0.08).mean()),
        "hue_entropy": _shannon_entropy(hue_bins, 18),
        "colorfulness": float(np.sqrt(rg.std() ** 2 + yb.std() ** 2)
                              + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),
        "color_rg_std": float(rg.std()),
        "color_yb_std": float(yb.std()),
        "color_rg_mean": float(rg.mean()),
        "color_yb_mean": float(yb.mean()),
        "chroma_red": float((r / rgb_sum).mean()),
        "chroma_green": float((g / rgb_sum).mean()),
        "chroma_blue": float((b / rgb_sum).mean()),
    }


def _sharpness_features(image: np.ndarray, gray: np.ndarray) -> dict[str, float]:
    """Focus/detail descriptors at a fixed height (log scale for stability)."""
    gray8 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray32 = gray8.astype(np.float32)
    laplacian = cv2.Laplacian(gray32, cv2.CV_32F)
    gx = cv2.Sobel(gray32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray32, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)
    high_pass = gray32 - cv2.GaussianBlur(gray32, (0, 0), 2.0)
    residual = gray32 - cv2.medianBlur(gray8, 3).astype(np.float32)

    # Local sharpness in the centre versus the periphery.  A picture whose
    # subject is sharp but background is softly out of focus should not be
    # treated as a uniformly blurry picture.
    h, w = gray32.shape
    centre = laplacian[h // 4: h - h // 4, w // 4: w - w // 4]
    if centre.size == 0:
        centre = laplacian

    return {
        "log_laplacian_var": float(np.log1p(laplacian.var())),
        "log_tenengrad": float(np.log1p((gradient ** 2).mean())),
        "gradient_mean": float(gradient.mean()),
        "edge_density": float((gradient > 40.0).mean()),
        "log_highpass_std": float(np.log1p(high_pass.std())),
        "high_frequency_abs": float(np.abs(residual).mean()),
        "log_centre_laplacian_var": float(np.log1p(centre.var())),
    }


def _color_saliency(image: np.ndarray) -> np.ndarray:
    """Multi-scale Lab centre-surround saliency, normalised to [0, 1].

    This complements the grayscale spectral-residual map already in
    ``image_ops``: a subject that differs mainly in colour from its surroundings
    can be weak in a luminance-only map.
    """
    small = cv2.resize(image, (96, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    response = np.zeros(lab.shape[:2], dtype=np.float32)
    for sigma in (3.0, 7.0, 15.0):
        local = cv2.GaussianBlur(lab, (0, 0), sigma)
        response += np.sqrt(((lab - local) ** 2).sum(axis=2))
    response = cv2.GaussianBlur(response, (0, 0), 2.0)
    lo, hi = np.percentile(response, [0.0, 99.5])
    if hi - lo < 1e-8:
        return np.zeros_like(response)
    response = np.clip((response - lo) / (hi - lo), 0.0, 1.0)
    return cv2.resize(response, (image.shape[1], image.shape[0]),
                      interpolation=cv2.INTER_LINEAR)


def _saliency_features(
    saliency: np.ndarray,
    prefix: str,
    ratio: float,
    border_fraction: float,
) -> dict[str, float]:
    """Describe where visual evidence lies relative to the frame."""
    sal = np.maximum(np.asarray(saliency, dtype=np.float32), 0.0)
    h, w = sal.shape
    total = float(sal.sum())
    n = h * w
    if total <= 1e-9:
        keys = (
            "cx", "cy", "centre_offset_x", "centre_offset_y",
            "centre_distance", "thirds_distance_x", "thirds_distance_y",
            "thirds_distance", "lr_imbalance", "tb_imbalance",
            "border_mass", "entropy", "concentration", "peak_mean",
            "bbox_area", "min_margin", "border_touch_count",
        )
        return {f"{prefix}_{k}": 0.0 for k in keys}

    probability = (sal / total).astype(np.float64)
    xs = (np.arange(w, dtype=np.float64) + 0.5) / w
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h
    cx = float((probability.sum(axis=0) * xs).sum())
    cy = float((probability.sum(axis=1) * ys).sum())
    offset_x = abs(cx - 0.5)
    offset_y = abs(cy - 0.5)
    thirds_x = min(abs(cx - 1.0 / 3.0), abs(cx - 2.0 / 3.0))
    thirds_y = min(abs(cy - 1.0 / 3.0), abs(cy - 2.0 / 3.0))

    left = float(sal[:, : w // 2].sum())
    right = float(sal[:, w - w // 2:].sum())
    top = float(sal[: h // 2, :].sum())
    bottom = float(sal[h - h // 2:, :].sum())

    bw = max(1, int(round(w * border_fraction)))
    bh = max(1, int(round(h * border_fraction)))
    border = np.zeros((h, w), dtype=bool)
    border[:bh, :] = True
    border[-bh:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    border_mass = float(sal[border].sum() / total)

    entropy = -float((probability * np.log(probability + 1e-15)).sum() / np.log(n))
    flat = np.sort(sal.reshape(-1))[::-1]
    k10 = max(1, int(np.ceil(0.10 * n)))
    concentration = float(flat[:k10].sum() / total)
    threshold = float(np.quantile(sal, 1.0 - ratio))
    ys_peak, xs_peak = np.nonzero(sal >= threshold)
    if xs_peak.size:
        x1, x2 = int(xs_peak.min()), int(xs_peak.max()) + 1
        y1, y2 = int(ys_peak.min()), int(ys_peak.max()) + 1
        bbox_area = float((x2 - x1) * (y2 - y1) / n)
        margins = (x1 / w, (w - x2) / w, y1 / h, (h - y2) / h)
        min_margin = float(min(margins))
        touches = float(sum(m <= 0.0 for m in margins))
        peak_mean = float(sal[ys_peak, xs_peak].mean() / (sal.mean() + 1e-9))
    else:  # pragma: no cover - guarded by total > 0
        bbox_area, min_margin, touches, peak_mean = 0.0, 0.0, 0.0, 0.0

    return {
        f"{prefix}_cx": cx,
        f"{prefix}_cy": cy,
        f"{prefix}_centre_offset_x": offset_x,
        f"{prefix}_centre_offset_y": offset_y,
        f"{prefix}_centre_distance": float(np.hypot(offset_x, offset_y)),
        f"{prefix}_thirds_distance_x": thirds_x,
        f"{prefix}_thirds_distance_y": thirds_y,
        f"{prefix}_thirds_distance": float(np.hypot(thirds_x, thirds_y)),
        f"{prefix}_lr_imbalance": abs(left - right) / (left + right + 1e-9),
        f"{prefix}_tb_imbalance": abs(top - bottom) / (top + bottom + 1e-9),
        f"{prefix}_border_mass": border_mass,
        f"{prefix}_entropy": entropy,
        f"{prefix}_concentration": concentration,
        f"{prefix}_peak_mean": peak_mean,
        f"{prefix}_bbox_area": bbox_area,
        f"{prefix}_min_margin": min_margin,
        f"{prefix}_border_touch_count": touches,
    }


def _layout_features(image: np.ndarray, gray: np.ndarray) -> dict[str, float]:
    """Global layout, borders and symmetry, independent of a saliency model."""
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(gx * gx + gy * gy)

    bw = max(1, int(round(w * 0.06)))
    bh = max(1, int(round(h * 0.06)))
    border = np.zeros((h, w), dtype=bool)
    border[:bh, :] = True
    border[-bh:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    border_activity = float(gradient[border].mean() / (gradient.mean() + 1e-6))

    half = min(w // 2, w - w // 2)
    left = gray[:, :half]
    right = cv2.flip(gray[:, w - half:], 1)
    if left.std() > 1e-6 and right.std() > 1e-6:
        symmetry = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
    else:
        symmetry = 0.0

    # Vignetting / centre-background separation in luminance and chroma.
    yy, xx = np.mgrid[0:h, 0:w]
    centre_mask = ((xx - w / 2.0) / (w / 2.0)) ** 2 + \
                  ((yy - h / 2.0) / (h / 2.0)) ** 2 <= 0.5 ** 2
    centre_mean = float(gray[centre_mask].mean()) if centre_mask.any() else float(gray.mean())
    surround_mean = float(gray[~centre_mask].mean()) if (~centre_mask).any() else centre_mean

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    chroma = hsv[..., 1] / 255.0
    centre_chroma = float(chroma[centre_mask].mean()) if centre_mask.any() else float(chroma.mean())
    surround_chroma = float(chroma[~centre_mask].mean()) if (~centre_mask).any() else centre_chroma

    return {
        "border_gradient_ratio": border_activity,
        "symmetry_lr": symmetry,
        "centre_lum_minus_surround": centre_mean - surround_mean,
        "centre_sat_minus_surround": centre_chroma - surround_chroma,
    }


def _aspect_features(width: int, height: int) -> dict[str, float]:
    aspect = width / float(height)
    log_aspect = float(np.log(aspect))
    standards = (1.0, 4 / 3, 3 / 2, 16 / 9, 3 / 4, 2 / 3, 9 / 16)
    distance = min(abs(log_aspect - np.log(s)) for s in standards)
    return {
        "log_aspect": log_aspect,
        "log_aspect_sq": log_aspect ** 2,
        "aspect_standardness": float(np.exp(-(distance / 0.12) ** 2)),
    }


def extract_candidate_features(
    image: np.ndarray,
    config: FeatureConfig | None = None,
) -> dict[str, float]:
    """Extract all candidate descriptors from an OpenCV BGR image."""
    cfg = config or FeatureConfig()
    original_h, original_w = image.shape[:2]
    canonical = canonicalize(image, cfg.canonical_height)
    gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Imported lazily to keep this module usable without triggering the rest of
    # the legacy pipeline.
    from .image_ops import saliency_map

    spectral = saliency_map(canonical)
    colour = _color_saliency(canonical)
    features: dict[str, float] = {}
    features.update(_aspect_features(original_w, original_h))
    features.update(_photometric_features(canonical))
    features.update(_sharpness_features(canonical, gray))
    features.update(_layout_features(canonical, gray))
    features.update(_saliency_features(
        spectral, "spectral", cfg.saliency_ratio, cfg.border_fraction,
    ))
    features.update(_saliency_features(
        colour, "colour_sal", cfg.saliency_ratio, cfg.border_fraction,
    ))
    return features


def features_for_path(path, config: FeatureConfig | None = None) -> dict[str, float]:
    """Read a picture from disk (Unicode paths supported) and extract features."""
    from .image_ops import read_image

    return extract_candidate_features(read_image(path), config)


def vector_from_mapping(
    features: Mapping[str, float],
    names: list[str] | tuple[str, ...],
) -> np.ndarray:
    """Convert a feature mapping to a float64 vector in the requested order."""
    vector = np.array([float(features[name]) for name in names], dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise ValueError("Feature vector contains NaN or infinity")
    return vector
