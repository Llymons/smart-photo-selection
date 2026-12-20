"""Interpretable pairwise preference ranker for candidate photographs.

Every labelled group contributes the constraints ``GT > each alternative``.
The model is a Bradley--Terry / pairwise-logistic scorer on standardised image
descriptors::

    s(x) = w . (x - mu) / sigma
    P(i > j) = sigmoid(s(x_i) - s(x_j))

Only differences matter, so no intercept is needed.  Each group receives equal
total weight, preventing groups with ten alternatives from dominating groups
with two.  The convex L2-regularised objective is minimised with a damped
Newton method implemented in NumPy.  A fitted object contains all information
needed for prediction and explanation: feature order, standardisation and
weights.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .preference_controls import SelectionControls


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x: np.ndarray) -> np.ndarray:
    """Numerically stable log(1 + exp(x))."""
    return np.logaddexp(0.0, x)


@dataclass
class PreferenceTrainingResult:
    """Audit trail of one optimisation run."""

    groups: int
    pairs: int
    objective: float
    gradient_norm: float
    iterations: int
    converged: bool
    l2: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "groups": self.groups,
            "pairs": self.pairs,
            "objective": self.objective,
            "gradient_norm": self.gradient_norm,
            "iterations": self.iterations,
            "converged": self.converged,
            "l2": self.l2,
        }


class PairwiseLogisticRanker:
    """L2-regularised Bradley--Terry scorer over explicit image features."""

    model_type = "pairwise_logistic_ranker"
    format_version = 1

    def __init__(
        self,
        l2: float = 0.05,
        max_iter: int = 100,
        tolerance: float = 1e-9,
    ):
        if l2 <= 0:
            raise ValueError("l2 must be positive for a stable Newton solve")
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.feature_names: list[str] = []
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.training_: PreferenceTrainingResult | None = None

    # ------------------------------------------------------------------ #
    # Training and inference
    # ------------------------------------------------------------------ #
    def fit(
        self,
        positives: np.ndarray,
        negatives: Sequence[np.ndarray],
        feature_names: Sequence[str],
        *,
        group_weights: Sequence[float] | None = None,
    ) -> "PairwiseLogisticRanker":
        """Fit from one positive feature vector and alternatives per group.

        Parameters
        ----------
        positives : array, shape (G, F)
            Descriptor of each group's human-selected picture.
        negatives : sequence of G arrays, each shape (n_g, F)
            Descriptors of the other candidates in the corresponding group.
        feature_names : sequence of F names
            Stable column names; persisted with the weights.
        group_weights : optional sequence of G non-negative weights
            Defaults to equal weight per group.
        """
        positives = np.asarray(positives, dtype=np.float64)
        if positives.ndim != 2:
            raise ValueError("positives must be a 2-D matrix")
        n_groups, n_features = positives.shape
        if len(negatives) != n_groups:
            raise ValueError("One negative matrix is required per group")
        names = list(feature_names)
        if len(names) != n_features or len(set(names)) != n_features:
            raise ValueError("feature_names must be unique and match columns")
        if n_groups < 2:
            raise ValueError("At least two labelled groups are required")

        clean_negatives: list[np.ndarray] = []
        for index, matrix in enumerate(negatives):
            matrix = np.asarray(matrix, dtype=np.float64)
            if matrix.ndim != 2 or matrix.shape[1] != n_features:
                raise ValueError(f"Group {index}: negative feature shape mismatch")
            if len(matrix) == 0:
                raise ValueError(f"Group {index}: no negative candidates")
            clean_negatives.append(matrix)
        negatives = clean_negatives

        all_rows = np.concatenate([positives] + negatives, axis=0)
        if not np.all(np.isfinite(all_rows)):
            raise ValueError("Training features contain NaN or infinity")
        mean = all_rows.mean(axis=0)
        # A descriptor that never varies within the training pool carries no
        # information.  Give it unit scale and let L2 drive its weight to zero.
        scale = all_rows.std(axis=0)
        scale = np.where(scale > 1e-10, scale, 1.0)

        pos_z = (positives - mean) / scale
        neg_z = [(matrix - mean) / scale for matrix in negatives]
        if group_weights is None:
            raw_weights = np.ones(n_groups, dtype=np.float64)
        else:
            raw_weights = np.asarray(group_weights, dtype=np.float64)
            if raw_weights.shape != (n_groups,):
                raise ValueError("group_weights must have one entry per group")
            if np.any(raw_weights < 0) or raw_weights.sum() <= 0:
                raise ValueError("group_weights must be non-negative with positive sum")
            raw_weights = raw_weights / raw_weights.sum() * n_groups

        differences: list[np.ndarray] = []
        pair_weights: list[np.ndarray] = []
        for z, matrix, weight in zip(pos_z, neg_z, raw_weights):
            if weight <= 0:
                continue
            diff = z[None, :] - matrix
            differences.append(diff)
            pair_weights.append(np.full(len(matrix), weight / len(matrix)))
        diff_all = np.concatenate(differences, axis=0)
        alpha = np.concatenate(pair_weights, axis=0)
        alpha = alpha / alpha.sum()

        w = np.zeros(n_features, dtype=np.float64)
        l2 = self.l2

        def objective(candidate: np.ndarray) -> tuple[float, np.ndarray]:
            margins = diff_all @ candidate
            value = float((alpha * _softplus(-margins)).sum()
                          + 0.5 * l2 * (candidate @ candidate))
            gradient = -(alpha * _sigmoid(-margins)) @ diff_all + l2 * candidate
            return value, gradient

        converged = False
        iterations = 0
        for iterations in range(1, self.max_iter + 1):
            value, gradient = objective(w)
            if np.linalg.norm(gradient) < self.tolerance:
                converged = True
                iterations -= 1
                break
            margins = diff_all @ w
            curvature = alpha * _sigmoid(-margins) * _sigmoid(margins)
            hessian = (diff_all.T * curvature) @ diff_all + l2 * np.eye(n_features)
            step = np.linalg.solve(hessian, -gradient)
            directional = float(gradient @ step)
            if directional >= 0:  # pragma: no cover - convex safeguard
                step = -gradient
                directional = -float(gradient @ gradient)
            step_size = 1.0
            while step_size > 1e-10:
                proposed = w + step_size * step
                proposed_value, _ = objective(proposed)
                if proposed_value <= value + 1e-4 * step_size * directional:
                    w = proposed
                    break
                step_size *= 0.5
            else:  # pragma: no cover - line search guard
                break
            if np.linalg.norm(step_size * step) < self.tolerance:
                converged = True
                break

        final_value, final_gradient = objective(w)
        self.feature_names = names
        self.mean_ = mean
        self.scale_ = scale
        self.weights_ = w
        self.training_ = PreferenceTrainingResult(
            groups=n_groups,
            pairs=len(diff_all),
            objective=final_value,
            gradient_norm=float(np.linalg.norm(final_gradient)),
            iterations=iterations,
            converged=converged or float(np.linalg.norm(final_gradient)) < self.tolerance,
            l2=l2,
        )
        return self

    def _check_fitted(self) -> None:
        if self.weights_ is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("PairwiseLogisticRanker is not fitted")

    def standardise(self, features: np.ndarray) -> np.ndarray:
        self._check_fitted()
        features = np.asarray(features, dtype=np.float64)
        if features.shape[-1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {features.shape[-1]}"
            )
        return (features - self.mean_) / self.scale_

    def effective_weights(
        self,
        controls: "SelectionControls | None" = None,
    ) -> np.ndarray:
        """Return learned weights after optional user-controllable emphasis.

        ``controls=None`` or the balanced default is exactly the validated
        model.  A control only rescales weights inside its cue family; it does
        not change standardisation or refit any parameter.
        """
        self._check_fitted()
        if controls is None or controls.is_default():
            return self.weights_.copy()
        return controls.effective_weights(self.weights_, self.feature_names)

    def predict(
        self,
        features: np.ndarray,
        controls: "SelectionControls | None" = None,
    ) -> np.ndarray:
        """Return higher-is-better preference scores, optionally user-steered."""
        self._check_fitted()
        z = self.standardise(features)
        return z @ self.effective_weights(controls)

    def contributions(
        self,
        features: np.ndarray,
        controls: "SelectionControls | None" = None,
    ) -> np.ndarray:
        """Per-feature additive contributions to each score (same shape)."""
        self._check_fitted()
        return self.standardise(features) * self.effective_weights(controls)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def as_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "model_type": self.model_type,
            "format_version": self.format_version,
            "feature_names": list(self.feature_names),
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "weights": self.weights_.tolist(),
            "l2": self.l2,
            "training": self.training_.as_dict() if self.training_ else None,
        }

    def save(self, path: str | Path) -> None:
        self._check_fitted()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "PairwiseLogisticRanker":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("model_type") != cls.model_type:
            raise ValueError("Not a pairwise logistic ranker file")
        if int(data.get("format_version", -1)) != cls.format_version:
            raise ValueError("Unsupported ranker format version")
        model = cls(l2=float(data["l2"]))
        model.feature_names = list(data["feature_names"])
        model.mean_ = np.asarray(data["mean"], dtype=np.float64)
        model.scale_ = np.asarray(data["scale"], dtype=np.float64)
        model.weights_ = np.asarray(data["weights"], dtype=np.float64)
        n = len(model.feature_names)
        if any(len(v) != n for v in (model.mean_, model.scale_, model.weights_)):
            raise ValueError("Corrupt model: vector length does not match features")
        training = data.get("training")
        if training:
            model.training_ = PreferenceTrainingResult(
                groups=int(training["groups"]),
                pairs=int(training["pairs"]),
                objective=float(training["objective"]),
                gradient_norm=float(training["gradient_norm"]),
                iterations=int(training["iterations"]),
                converged=bool(training["converged"]),
                l2=float(training["l2"]),
            )
        return model

    def ranked_weights(self) -> list[tuple[str, float]]:
        """Feature weights sorted by absolute magnitude (for interpretation)."""
        self._check_fitted()
        pairs = list(zip(self.feature_names, self.weights_.tolist()))
        return sorted(pairs, key=lambda item: abs(item[1]), reverse=True)
