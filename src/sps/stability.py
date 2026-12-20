"""Leave-one-scene-out refit consensus for blind-test recommendations.

The point estimates of a small-sample ranker depend on which scenes happened
to be available for training.  This module retrains the whole pipeline 20 times
(once omitting each labelled scene), applies every refit ranker to the blind
groups, and counts how often each picture is chosen as #1.

This is a deterministic jackknife stability signal, not a Bayesian posterior or
a calibrated probability of correctness.  It is reported alongside -- never
instead of -- the frozen default ranking.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from .candidate_features import FeatureConfig, features_for_path, vector_from_mapping
from .final_data import SeriesGroup
from .final_pipeline import LabelledFeatures
from .preference_ranker import PairwiseLogisticRanker

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .preference_controls import SelectionControls


def _stability_level(frequency: float) -> str:
    if frequency >= 0.90:
        return "high"
    if frequency >= 0.75:
        return "medium"
    return "low"


def groups_fingerprint(groups: Sequence[SeriesGroup]) -> str:
    """Stable identity of group names and their candidate IDs (not pixel hashes)."""
    digest = hashlib.sha256()
    for group in sorted(groups, key=lambda item: item.name):
        digest.update(group.name.encode("utf-8"))
        digest.update(b"\0")
        for candidate_id in group.candidate_ids:
            digest.update(candidate_id.encode("utf-8"))
            digest.update(b"\0")
        digest.update(b"\1")
    return digest.hexdigest()


def _blind_feature_matrices(
    groups: Sequence[SeriesGroup],
    feature_names: Sequence[str],
    config: FeatureConfig | None,
) -> list[np.ndarray]:
    matrices: list[np.ndarray] = []
    for group in groups:
        rows = []
        for path in group.candidates:
            mapping = features_for_path(path, config)
            rows.append(vector_from_mapping(mapping, feature_names))
        matrices.append(np.stack(rows))
    return matrices


def jackknife_stability(
    data: LabelledFeatures,
    blind_groups: Sequence[SeriesGroup],
    base_model: PairwiseLogisticRanker,
    *,
    controls: "SelectionControls | None" = None,
    config: FeatureConfig | None = None,
) -> dict[str, Any]:
    """Retrain omitting each labelled scene and count blind-group top-1 votes."""
    data_names = list(data.feature_names)
    if data_names != list(base_model.feature_names):
        raise ValueError("Training features and model schema are not aligned")
    matrices = _blind_feature_matrices(blind_groups, data_names, config)
    n_groups = len(data.groups)
    if n_groups < 2:
        raise ValueError("Jackknife analysis needs at least two labelled groups")
    votes = [Counter() for _ in blind_groups]
    refit_winners: list[dict[str, str]] = []
    for omitted in range(n_groups):
        training = [i for i in range(n_groups) if i != omitted]
        refit = PairwiseLogisticRanker(
            l2=base_model.l2, max_iter=base_model.max_iter,
        ).fit(
            data.positives[training],
            [data.negatives[i] for i in training],
            data_names,
        )
        winners: dict[str, str] = {}
        for index, group in enumerate(blind_groups):
            scores = refit.predict(matrices[index], controls=controls)
            winner = group.candidate_ids[int(np.argmax(scores))]
            votes[index][winner] += 1
            winners[group.name] = winner
        refit_winners.append({
            "omitted": data.groups[omitted].name,
            "winners": winners,
        })

    groups_output: dict[str, Any] = {}
    for index, group in enumerate(blind_groups):
        base_scores = base_model.predict(matrices[index], controls=controls)
        base_top = group.candidate_ids[int(np.argmax(base_scores))]
        counts = votes[index]
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        consensus_top = ordered[0][0]
        # Tie-break in favour of the frozen default's top pick.
        if consensus_top != base_top and counts[base_top] == ordered[0][1]:
            consensus_top = base_top
        top_support = int(counts[base_top])
        frequency = top_support / float(n_groups)
        probabilities = np.array(list(counts.values()), dtype=np.float64) / n_groups
        if len(group.candidates) > 1:
            entropy = float(-(probabilities * np.log(probabilities)).sum()
                            / math.log(len(group.candidates)))
        else:  # pragma: no cover - real groups have at least two pictures
            entropy = 0.0
        groups_output[group.name] = {
            "base_top": base_top,
            "consensus_top": consensus_top,
            "base_top_support": top_support,
            "refits": n_groups,
            "base_top_frequency": frequency,
            "stability_level": _stability_level(frequency),
            "unanimous": top_support == n_groups,
            "vote_counts": {key: int(value) for key, value in ordered},
            "vote_frequencies": {
                key: value / n_groups for key, value in ordered
            },
            "runner_up_consensus": ordered[1][0] if len(ordered) > 1 else None,
            "normalised_vote_entropy": entropy,
        }
    high = sum(v["stability_level"] == "high" for v in groups_output.values())
    medium = sum(v["stability_level"] == "medium" for v in groups_output.values())
    low = sum(v["stability_level"] == "low" for v in groups_output.values())
    return {
        "method": "leave-one-training-scene-out refit consensus (deterministic jackknife)",
        "base_model": {
            "l2": base_model.l2,
            "feature_count": len(base_model.feature_names),
        },
        "training_groups": [group.name for group in data.groups],
        "refits": n_groups,
        "blind_groups": len(blind_groups),
        "blind_fingerprint": groups_fingerprint(blind_groups),
        "summary": {
            "high": high,
            "medium": medium,
            "low": low,
            "unanimous": sum(v["unanimous"] for v in groups_output.values()),
            "mean_base_top_frequency": float(np.mean(
                [v["base_top_frequency"] for v in groups_output.values()]
            )),
            "levels": {"high": ">= 0.90", "medium": ">= 0.75", "low": "< 0.75"},
        },
        "caveat": (
            "Refit agreement measures sensitivity to the labelled training scenes; "
            "it is not a calibrated probability that the blind top-1 is correct."
        ),
        "groups": groups_output,
        "refit_winners": refit_winners,
    }
