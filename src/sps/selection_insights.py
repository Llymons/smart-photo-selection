"""Decision cards and counterfactual sensitivity for controllable selection.

All outputs here are **descriptive**: they come from the additive contributions
of the fitted linear ranker, not from a new black-box explanation model.

* decision card: compare the selected picture with the runner-up on the four
  user-facing cue families;
* flip thresholds: because scores are linear in each control factor, we can
  solve exactly for the factor at which a challenger catches the current top.
  Moving just beyond that threshold changes the recommendation.

The analysis never changes the default ranking and creates no new labels.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .preference_controls import (
    CONTROL_LABELS,
    CONTROL_ORDER,
    FEATURE_TO_CONTROL,
    MAX_EMPHASIS,
    MIN_EMPHASIS,
)


# Heuristic score-gap bands, expressed as a fraction of the within-group score
# spread.  These are not calibrated probabilities.  Jackknife consensus is
# reported separately as an independent stability signal.
NARROW_MARGIN_BELOW = 0.05
MODERATE_MARGIN_BELOW = 0.20


def criterion_contributions(contributions: Mapping[str, float]) -> dict[str, float]:
    """Sum raw feature contributions into the four explainable families."""
    totals = {control: 0.0 for control in CONTROL_ORDER}
    for feature, value in contributions.items():
        if feature not in FEATURE_TO_CONTROL:
            raise KeyError(f"Contribution for unowned feature {feature!r}")
        totals[FEATURE_TO_CONTROL[feature]] += float(value)
    return totals


def _margin_level(relative_margin: float, n_candidates: int) -> str:
    if n_candidates < 2:
        return "single_candidate"
    if relative_margin < NARROW_MARGIN_BELOW:
        return "narrow"
    if relative_margin < MODERATE_MARGIN_BELOW:
        return "moderate"
    return "clear"


def _signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def _join_factors(items: Sequence[Mapping[str, Any]]) -> str:
    return "、".join(
        f"{item['label']}（{_signed(item['advantage_vs_runner'])}）"
        for item in items
    )


def describe_top_two(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build a Chinese decision card for one already-ranked group."""
    if not records:
        raise ValueError("A group needs at least one ranked candidate")
    top = records[0]
    top_contributions = criterion_contributions(top["contributions"])
    result: dict[str, Any] = {
        "selected": top["id"],
        "score": float(top["score"]),
        "runner_up": None,
        "runner_up_score": None,
        "score_margin": 0.0,
        "relative_margin": 0.0,
        "margin_level": "single_candidate",
        "review_by_margin": False,
        "criteria": [],
        "advantages": [],
        "tradeoffs": [],
        "summary": f"本组只有候选 {top['id']}，无需在候选间比较。",
    }
    if len(records) < 2:
        return result

    runner = records[1]
    runner_contributions = criterion_contributions(runner["contributions"])
    margin = max(0.0, float(top["score"]) - float(runner["score"]))
    spread = float(top["score"]) - float(records[-1]["score"])
    relative = margin / spread if spread > 1e-12 else 0.0
    level = _margin_level(relative, len(records))
    criteria = []
    for control in CONTROL_ORDER:
        delta = top_contributions[control] - runner_contributions[control]
        criteria.append({
            "control": control,
            "label": CONTROL_LABELS[control],
            "selected_contribution": float(top_contributions[control]),
            "runner_up_contribution": float(runner_contributions[control]),
            "advantage_vs_runner": float(delta),
        })
    advantages = sorted(
        (item for item in criteria if item["advantage_vs_runner"] > 1e-9),
        key=lambda item: item["advantage_vs_runner"], reverse=True,
    )
    tradeoffs = sorted(
        (item for item in criteria if item["advantage_vs_runner"] < -1e-9),
        key=lambda item: item["advantage_vs_runner"],
    )
    if margin <= 1e-12:
        lead = (f"首选 {top['id']} 与第二名 {runner['id']} 同分，"
                "当前仅按编号顺序打破平局。")
    else:
        lead = (f"模型首选 {top['id']}，相对第二名 {runner['id']} "
                f"总分领先 {margin:.3f}。")
    if advantages:
        lead += "相对第二名的主要优势：" + _join_factors(advantages[:2]) + "。"
    else:
        lead += "相对第二名没有正向线索，领先来自各分项的综合抵消。"
    if tradeoffs:
        lead += "需要接受的取舍：" + _join_factors(tradeoffs[:2]) + "。"
    result.update({
        "runner_up": runner["id"],
        "runner_up_score": float(runner["score"]),
        "score_margin": margin,
        "relative_margin": relative,
        "margin_level": level,
        "review_by_margin": level == "narrow",
        "criteria": criteria,
        "advantages": [item["control"] for item in advantages],
        "tradeoffs": [item["control"] for item in tradeoffs],
        "summary": lead,
    })
    return result


def control_flip_thresholds(
    records: Sequence[Mapping[str, Any]],
    active_emphasis: Mapping[str, float] | None = None,
    *,
    min_factor: float = MIN_EMPHASIS,
    max_factor: float = MAX_EMPHASIS,
    tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Solve for control-factor changes that let another candidate catch #1.

    Contributions in ``records`` already include the active controls.  For a
    control whose current factor is ``a > 0``, scaling its current contributions
    by ``k`` is equivalent to changing the factor to ``t = a*k``.  For every
    challenger the score difference is linear in ``t``, so the catch-up factor
    has a closed form:

        t = a * (1 + (score_top - score_k) / (g_k - g_top)).

    The result is the closest factor above and below the current setting at
    which a challenger ties the leader; strictly beyond it, the recommendation
    flips.  Factors <= 0 are not analysed because current contributions vanish
    or reverse sign at zero, making a single proportional extrapolation
    misleading.  Such controls are reported as unavailable.
    """
    if not records:
        raise ValueError("A group needs at least one ranked candidate")
    emphasis = {
        control: float((active_emphasis or {}).get(control, 1.0))
        for control in CONTROL_ORDER
    }
    grouped = [criterion_contributions(record["contributions"]) for record in records]
    top_score = float(records[0]["score"])
    top_id = records[0]["id"]
    events: list[dict[str, Any]] = []
    controls: dict[str, Any] = {}
    if len(records) < 2:
        for control in CONTROL_ORDER:
            controls[control] = {
                "current_factor": emphasis[control],
                "available": False,
                "increase": None, "decrease": None,
            }
        return {"top": top_id, "controls": controls, "most_sensitive": None}

    for control in CONTROL_ORDER:
        current = emphasis[control]
        up = None
        down = None
        if current > tolerance:
            for index in range(1, len(records)):
                gap = top_score - float(records[index]["score"])
                slope = grouped[index][control] - grouped[0][control]
                if abs(slope) <= 1e-12:
                    continue
                factor = current * (1.0 + gap / slope)
                # The formula is a catch-up/tie point.  Require a real change
                # from the current factor and respect the CLI's allowed range.
                if slope > 0 and current + tolerance < factor <= max_factor + tolerance:
                    candidate = {
                        "factor": float(min(factor, max_factor)),
                        "challenger": records[index]["id"],
                        "relation": "ties_at_threshold_flips_beyond",
                    }
                    if up is None or candidate["factor"] < up["factor"]:
                        up = candidate
                elif slope < 0 and min_factor - tolerance <= factor < current - tolerance:
                    candidate = {
                        "factor": float(max(factor, min_factor)),
                        "challenger": records[index]["id"],
                        "relation": "ties_at_threshold_flips_beyond",
                    }
                    if down is None or candidate["factor"] > down["factor"]:
                        down = candidate
        available = current > tolerance
        controls[control] = {
            "current_factor": current,
            "available": available,
            "increase": up,
            "decrease": down,
        }
        for direction, event in (("increase", up), ("decrease", down)):
            if event is not None:
                events.append({
                    "control": control,
                    "label": CONTROL_LABELS[control],
                    "direction": direction,
                    "from_factor": current,
                    "to_factor": event["factor"],
                    "challenger": event["challenger"],
                })
    most = min(events, key=lambda item: abs(item["to_factor"] - item["from_factor"]),
               default=None)
    return {"top": top_id, "controls": controls, "most_sensitive": most}


def build_selection_insights(
    detailed: Mapping[str, Sequence[Mapping[str, Any]]],
    controls: Any | None = None,
) -> dict[str, Any]:
    """Build all decision cards and flip thresholds from ranking details."""
    if controls is not None and hasattr(controls, "as_dict"):
        control_info = controls.as_dict()
        emphasis = control_info["emphasis"]
    else:
        control_info = None
        emphasis = {control: 1.0 for control in CONTROL_ORDER}
    groups: dict[str, Any] = {}
    for folder, records in detailed.items():
        card = describe_top_two(records)
        card["flip_thresholds"] = control_flip_thresholds(
            records, active_emphasis=emphasis,
        )
        groups[folder] = card
    return {
        "method": "additive standardised feature contributions of linear ranker",
        "caveat": (
            "Margins are heuristic score gaps, not calibrated probabilities; "
            "flip factors indicate when the model's recommendation changes, "
            "not when human aesthetic quality changes."
        ),
        "margin_bands": {
            "narrow_below": NARROW_MARGIN_BELOW,
            "moderate_below": MODERATE_MARGIN_BELOW,
            "definition": "(top score - runner-up score) / (top score - last score)",
        },
        "controls": control_info,
        "groups": groups,
    }


def build_review_queue(
    insights: Mapping[str, Any],
    stability: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine two independent advisory signals into a human-review queue.

    A group is queued when its relative score gap is narrow OR its jackknife
    refit consensus is not high.  Neither signal is a calibrated error
    probability; the queue suggests where a person may wish to look first.
    """
    stable_groups = (stability or {}).get("groups", {})
    queue: list[dict[str, Any]] = []
    for folder, card in insights["groups"].items():
        stable = stable_groups.get(folder)
        reasons: list[str] = []
        if card["review_by_margin"]:
            reasons.append("relative_score_gap_narrow")
        if stable is not None and stable["stability_level"] != "high":
            reasons.append("refit_consensus_not_high")
        if not reasons:
            continue
        queue.append({
            "folder": folder,
            "selected": card["selected"],
            "runner_up": card["runner_up"],
            "score_margin": card["score_margin"],
            "relative_margin": card["relative_margin"],
            "margin_level": card["margin_level"],
            "base_top_support": stable["base_top_support"] if stable else None,
            "refits": stable["refits"] if stable else None,
            "stability_level": stable["stability_level"] if stable else None,
            "reasons": reasons,
        })
    return {
        "method": (
            "union of narrow relative score gap and non-high jackknife refit "
            "consensus; advisory only, not an error probability"
        ),
        "signals": {
            "margin_narrow_below": NARROW_MARGIN_BELOW,
            "stability_high_at_least": 0.90,
        },
        "summary": {
            "review_groups": len(queue),
            "total_groups": len(insights["groups"]),
        },
        "queue": queue,
    }
