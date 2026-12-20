"""Reproducible training, evaluation and inference for the final assignment.

This is intentionally separate from the mid-term ``SmartPhotoSelector``:
the legacy pipeline was a crop-generation demo, whereas the final task gives
already-cropped candidates to rank.  Keeping the two APIs separate avoids
silently changing historical baseline numbers.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .candidate_features import (
    FeatureConfig,
    features_for_path,
    vector_from_mapping,
)
from .final_data import SeriesGroup, validate_ranking_csv
from .preference_ranker import PairwiseLogisticRanker

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .preference_controls import SelectionControls


@dataclass
class LabelledFeatures:
    """Descriptors for a labelled development set."""

    groups: list[SeriesGroup]
    feature_names: list[str]
    positives: np.ndarray
    negatives: list[np.ndarray]

    @property
    def pairs(self) -> int:
        return int(sum(len(matrix) for matrix in self.negatives))


def extract_labelled_features(
    groups: Sequence[SeriesGroup],
    config: FeatureConfig | None = None,
) -> LabelledFeatures:
    """Extract descriptors for GT positives and numbered alternatives."""
    groups = list(groups)
    if not groups or any(not g.is_labelled for g in groups):
        raise ValueError("All training groups must have a ground truth")
    feature_names: list[str] | None = None
    positive_rows: list[dict[str, float]] = []
    negative_mappings: list[list[dict[str, float]]] = []
    for group in groups:
        assert group.ground_truth is not None
        pos = features_for_path(group.ground_truth, config)
        if feature_names is None:
            feature_names = list(pos.keys())
        elif list(pos.keys()) != feature_names:
            raise RuntimeError("Feature schema changed between images")
        positive_rows.append(pos)
        group_negatives = []
        for path in group.candidates:
            mapping = features_for_path(path, config)
            if list(mapping.keys()) != feature_names:
                raise RuntimeError("Feature schema changed between images")
            group_negatives.append(mapping)
        negative_mappings.append(group_negatives)
    assert feature_names is not None
    positives = np.stack([vector_from_mapping(row, feature_names)
                          for row in positive_rows])
    negatives = [
        np.stack([vector_from_mapping(row, feature_names) for row in mappings])
        for mappings in negative_mappings
    ]
    return LabelledFeatures(groups, feature_names, positives, negatives)


def _pair_metrics(positive_score: float, negative_scores: np.ndarray) -> dict[str, Any]:
    """Rank of GT among {GT} U negatives and pairwise correctness."""
    negative_scores = np.asarray(negative_scores, dtype=np.float64)
    greater = int((negative_scores > positive_score).sum())
    ties = int((negative_scores == positive_score).sum())
    rank = 1 + greater
    wins = int((negative_scores < positive_score).sum())
    return {
        "gt_rank": rank,
        "reciprocal_rank": 1.0 / rank,
        "wins": wins,
        "ties": ties,
        "pairs": len(negative_scores),
        "top1": rank == 1,
    }


def _aggregate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n_groups = len(records)
    wins = sum(int(r["wins"]) for r in records)
    ties = sum(int(r["ties"]) for r in records)
    pairs = sum(int(r["pairs"]) for r in records)
    ranks = [int(r["gt_rank"]) for r in records]
    return {
        "groups": n_groups,
        "pairs": pairs,
        "wins": wins,
        "ties": ties,
        "top1_correct": sum(bool(r["top1"]) for r in records),
        "top1_accuracy": sum(bool(r["top1"]) for r in records) / n_groups,
        "pairwise_accuracy": (wins + 0.5 * ties) / pairs,
        "mrr": float(np.mean([r["reciprocal_rank"] for r in records])),
        "mean_rank": float(np.mean(ranks)),
        "gt_ranks": ranks,
    }


def random_ranking_baseline(groups: Sequence[SeriesGroup]) -> dict[str, float]:
    """Analytic expectation when GT is randomly placed among n_g+1 pictures."""
    groups = list(groups)
    sizes = [len(group.candidates) + 1 for group in groups]
    expected_top1 = float(np.mean([1.0 / m for m in sizes]))
    # Expected reciprocal rank of a uniformly random position among m items.
    expected_mrr = float(np.mean([
        sum(1.0 / k for k in range(1, m + 1)) / m for m in sizes
    ]))
    expected_rank = float(np.mean([(m + 1) / 2.0 for m in sizes]))
    return {
        "top1_accuracy": expected_top1,
        "pairwise_accuracy": 0.5,
        "mrr": expected_mrr,
        "mean_rank": expected_rank,
    }


def leave_one_group_out(
    data: LabelledFeatures,
    l2: float,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Train on G-1 groups, evaluate only on the untouched held-out group.

    Standardisation, feature scaling and all weights are fitted using the
    training groups only.  No candidate of the held-out scene is ever seen.
    """
    n_groups = len(data.groups)
    records: list[dict[str, Any]] = []
    for held in range(n_groups):
        train = [i for i in range(n_groups) if i != held]
        model = PairwiseLogisticRanker(l2=l2, max_iter=max_iter).fit(
            data.positives[train],
            [data.negatives[i] for i in train],
            data.feature_names,
        )
        positive_score = float(model.predict(data.positives[held:held + 1])[0])
        negative_scores = model.predict(data.negatives[held])
        metrics = _pair_metrics(positive_score, negative_scores)
        order = np.argsort(-negative_scores, kind="stable")
        records.append({
            "folder": data.groups[held].name,
            "gt_score": positive_score,
            "negative_scores": negative_scores.tolist(),
            "predicted_order": [
                data.groups[held].candidate_ids[int(i)] for i in order
            ],
            **metrics,
        })
    summary = _aggregate_records(records)
    return {
        "protocol": "leave-one-group-out",
        "l2": float(l2),
        "summary": summary,
        "per_group": records,
    }


def repeated_group_k_fold(
    data: LabelledFeatures,
    l2: float,
    *,
    n_splits: int = 5,
    n_repeats: int = 20,
    seed: int = 20261220,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Repeated scene-disjoint K-fold CV with one fixed random seed.

    Every repeat holds each group out exactly once.  This shows how sensitive
    the result is to which scenes are available for training, unlike a single
    image-level split (which would leak near-duplicate crops across folds).
    """
    n_groups = len(data.groups)
    if n_splits < 2 or n_splits > n_groups:
        raise ValueError("n_splits must lie between 2 and the number of groups")
    rng = np.random.default_rng(seed)
    repeat_summaries: list[dict[str, Any]] = []
    rank_matrix: list[list[int]] = []
    for _ in range(n_repeats):
        permutation = rng.permutation(n_groups)
        folds = [permutation[i::n_splits] for i in range(n_splits)]
        records: list[dict[str, Any]] = []
        for validation in folds:
            validation_set = set(int(i) for i in validation)
            train = [i for i in range(n_groups) if i not in validation_set]
            model = PairwiseLogisticRanker(l2=l2, max_iter=max_iter).fit(
                data.positives[train],
                [data.negatives[i] for i in train],
                data.feature_names,
            )
            for held in validation:
                held = int(held)
                positive_score = float(model.predict(data.positives[held:held + 1])[0])
                negative_scores = model.predict(data.negatives[held])
                metrics = _pair_metrics(positive_score, negative_scores)
                records.append({"folder": data.groups[held].name, **metrics})
        repeat_summaries.append(_aggregate_records(records))
        by_folder = {r["folder"]: r for r in records}
        rank_matrix.append([by_folder[g.name]["gt_rank"] for g in data.groups])

    def mean_of(key: str) -> float:
        return float(np.mean([r[key] for r in repeat_summaries]))

    def std_of(key: str) -> float:
        return float(np.std([r[key] for r in repeat_summaries]))

    return {
        "protocol": "repeated-group-k-fold",
        "l2": float(l2),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "seed": seed,
        "summary": {
            "top1_accuracy_mean": mean_of("top1_accuracy"),
            "top1_accuracy_std": std_of("top1_accuracy"),
            "pairwise_accuracy_mean": mean_of("pairwise_accuracy"),
            "pairwise_accuracy_std": std_of("pairwise_accuracy"),
            "mrr_mean": mean_of("mrr"),
            "mrr_std": std_of("mrr"),
            "mean_rank_mean": mean_of("mean_rank"),
            "mean_rank_std": std_of("mean_rank"),
            "top1_accuracy_min": min(r["top1_accuracy"] for r in repeat_summaries),
            "top1_accuracy_max": max(r["top1_accuracy"] for r in repeat_summaries),
            "pairwise_correct_sum": int(sum(r["wins"] for r in repeat_summaries)),
            "pairwise_ties_sum": int(sum(r["ties"] for r in repeat_summaries)),
            "pairs_total": int(sum(r["pairs"] for r in repeat_summaries)),
        },
        "per_repeat": repeat_summaries,
        "gt_ranks_by_repeat": rank_matrix,
    }


def train_final_model(
    data: LabelledFeatures,
    *,
    l2: float = 0.001,
    max_iter: int = 100,
) -> PairwiseLogisticRanker:
    """Fit the final ranker on every labelled development group."""
    return PairwiseLogisticRanker(l2=l2, max_iter=max_iter).fit(
        data.positives, data.negatives, data.feature_names,
    )


def build_training_report(
    data: LabelledFeatures,
    model: PairwiseLogisticRanker,
    *,
    n_splits: int = 5,
    n_repeats: int = 20,
    seed: int = 20261220,
    include_loo: bool = True,
) -> dict[str, Any]:
    """Assemble a JSON-serialisable evaluation and training report."""
    report: dict[str, Any] = {
        "task": "within-scene aesthetic preference ranking",
        "labelled_groups": [g.name for g in data.groups],
        "labelled_images": int(len(data.positives) + sum(len(n) for n in data.negatives)),
        "gt_positives": len(data.groups),
        "labelled_negatives": data.pairs,
        "feature_count": len(data.feature_names),
        "features": list(data.feature_names),
        "model": {
            "type": model.model_type,
            "trainable_parameters": len(model.feature_names),
            "learned_weights": len(model.feature_names),
            "standardisation": "per-feature mean and population std from training groups",
            "loss": "group-balanced pairwise logistic loss + 0.5*l2*||w||^2",
            "optimizer": "damped Newton with Armijo backtracking",
            "l2": model.l2,
            "max_iter": model.max_iter,
            "training": model.training_.as_dict() if model.training_ else None,
        },
        "random_baseline": random_ranking_baseline(data.groups),
        "weights_standardised": sorted(
            [{"feature": name, "weight": float(weight)}
             for name, weight in model.ranked_weights()],
            key=lambda item: abs(item["weight"]), reverse=True,
        ),
    }
    if include_loo:
        report["leave_one_group_out"] = leave_one_group_out(data, model.l2)
    if n_repeats > 0:
        report["repeated_group_cv"] = repeated_group_k_fold(
            data, model.l2, n_splits=n_splits, n_repeats=n_repeats, seed=seed,
        )
    return report


def rank_group(
    model: PairwiseLogisticRanker,
    group: SeriesGroup,
    config: FeatureConfig | None = None,
    controls: "SelectionControls | None" = None,
) -> list[dict[str, Any]]:
    """Score and explain numbered candidates, optionally steered by controls.

    GT is excluded.  Rank order is higher preference score first; filename is
    only a deterministic tie-breaker.  Contributions always sum exactly to the
    reported score, including when user controls are active.
    """
    mappings = [features_for_path(path, config) for path in group.candidates]
    matrix = np.stack([
        vector_from_mapping(mapping, model.feature_names) for mapping in mappings
    ])
    scores = model.predict(matrix, controls=controls)
    contributions = model.contributions(matrix, controls=controls)
    records: list[dict[str, Any]] = []
    for index, path in enumerate(group.candidates):
        records.append({
            "id": path.stem,
            "name": path.name,
            "path": str(path),
            "score": float(scores[index]),
            "contributions": {
                name: float(contributions[index, j])
                for j, name in enumerate(model.feature_names)
            },
        })
    # Higher preference first.  Filename is a deterministic tie-breaker only.
    records.sort(key=lambda item: (-item["score"], item["id"]))
    for rank, record in enumerate(records, start=1):
        record["rank"] = rank
    return records


def predictions_as_json(
    model: PairwiseLogisticRanker,
    groups: Sequence[SeriesGroup],
    config: FeatureConfig | None = None,
    controls: "SelectionControls | None" = None,
) -> dict[str, Any]:
    """Detailed, explainable ranking records suitable for GUI/tests/reports."""
    detailed: dict[str, Any] = {}
    for group in groups:
        records = rank_group(model, group, config, controls=controls)
        detailed[group.name] = {
            "ranking": [record["id"] for record in records],
            "candidates": records,
        }
    return {
        "model_type": model.model_type,
        "feature_config": vars(config or FeatureConfig()).copy(),
        "controls": controls.as_dict() if controls is not None else None,
        "groups": detailed,
    }


def write_submission_csv(
    model: PairwiseLogisticRanker,
    groups: Sequence[SeriesGroup],
    output_path: str | Path,
    config: FeatureConfig | None = None,
    controls: "SelectionControls | None" = None,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Predict with optional controls, write/validate CSV, return details."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    detailed: dict[str, list[dict[str, Any]]] = {}
    rows: list[tuple[str, str]] = []
    for group in groups:
        records = rank_group(model, group, config, controls=controls)
        detailed[group.name] = records
        rows.append((group.name, "|".join(r["id"] for r in records)))
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["folder", "ranking"])
        writer.writerows(rows)
    elapsed = time.perf_counter() - start
    problems = validate_ranking_csv(output_path, groups)
    if problems:
        raise RuntimeError("Generated submission failed validation: " + "; ".join(problems))
    return detailed, elapsed
