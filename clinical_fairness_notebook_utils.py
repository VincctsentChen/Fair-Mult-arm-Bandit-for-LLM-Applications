"""
Notebook-friendly utilities for running clinical-fairness MAB experiments.

This file is intentionally thin. It wraps clinical_fairness_mab.py so your
notebook can run:

    from clinical_fairness_notebook_utils import run_baseline_suite_with_clinical_fairness

    suite = run_baseline_suite_with_clinical_fairness(
        X_baseline1=X_b1,
        X_baseline2=X_b2,
        y=y,
        groups=race_group,
        reward_setting="stronger_stress_test",
    )

    display(suite["summary"])

No files are saved by default.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from clinical_fairness_mab import (
    BanditRunResult,
    base_triage_reward,
    compare_serious_routing,
    run_linucb_with_optional_fairness,
    serious_routing_by_group,
    stronger_stress_test_reward,
)


def make_vulnerable_groups(
    observed_groups: Sequence[Any],
    candidate_groups: Optional[Iterable[Any]] = None,
) -> set[str]:
    """
    Build a vulnerable-group set using labels that actually appear in the data.

    Default candidate race/access groups:
        BLACK, HISPANIC, HISPANIC/LATINO, OTHER, UNKNOWN

    Matching is case-insensitive but returned labels preserve the observed labels.
    """
    observed = pd.Series(observed_groups).dropna().astype(str).unique().tolist()

    if candidate_groups is None:
        candidate_groups = {
            "BLACK",
            "HISPANIC",
            "HISPANIC/LATINO",
            "OTHER",
            "UNKNOWN",
        }

    candidate_upper = {str(g).upper() for g in candidate_groups}
    vulnerable: set[str] = set()

    for label in observed:
        label_upper = str(label).upper()
        if label_upper in candidate_upper:
            vulnerable.add(str(label))

    return vulnerable


def make_reward_function(
    reward_setting: str,
    vulnerable_groups: Optional[Iterable[Any]] = None,
    undertriage_penalty: float = 1.0,
    medium_penalty_fraction: float = 0.5,
):
    """
    Return a reward function with signature reward_fn(y, action, group).

    reward_setting:
        - "group_neutral"
        - "stronger_stress_test"
    """
    if reward_setting == "group_neutral":
        return lambda y, action, group: base_triage_reward(y=y, action=action)

    if reward_setting == "stronger_stress_test":
        if vulnerable_groups is None:
            raise ValueError("vulnerable_groups is required for stronger_stress_test.")

        vulnerable_set = set(vulnerable_groups)

        return lambda y, action, group: stronger_stress_test_reward(
            y=y,
            action=action,
            group=group,
            vulnerable_groups=vulnerable_set,
            undertriage_penalty=undertriage_penalty,
            medium_penalty_fraction=medium_penalty_fraction,
        )

    raise ValueError(f"Unknown reward_setting: {reward_setting}")


def run_baseline_suite_with_clinical_fairness(
    X_baseline1: np.ndarray,
    X_baseline2: np.ndarray,
    y: Sequence[int],
    groups: Sequence[Any],
    reward_setting: str = "stronger_stress_test",
    fairness_group_name: str = "race_group",
    vulnerable_groups: Optional[Iterable[Any]] = None,
    undertriage_penalty: float = 1.0,
    medium_penalty_fraction: float = 0.5,
    alpha: float = 1.0,
    ridge: float = 1.0,
    clinical_lambda: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run Baseline 1 and Baseline 2 with standard LinUCB and clinical Fair LinUCB.

    Returns a dictionary with:
        - summary: compact summary DataFrame
        - results: mapping from method key to BanditRunResult
        - diagnostics: serious-patient routing diagnostics
        - delta_baseline2: fair-minus-standard serious-routing deltas for Baseline 2

    No files are saved.
    """
    group_arr = pd.Series(groups).astype(str).to_numpy()

    if vulnerable_groups is None:
        vulnerable_groups = make_vulnerable_groups(group_arr)
    vulnerable_set = set(vulnerable_groups)

    reward_fn = make_reward_function(
        reward_setting=reward_setting,
        vulnerable_groups=vulnerable_set,
        undertriage_penalty=undertriage_penalty,
        medium_penalty_fraction=medium_penalty_fraction,
    )

    n = len(group_arr)
    order = np.random.default_rng(seed).permutation(n)

    configs = [
        ("baseline1_linucb", "baseline1", "linucb", X_baseline1),
        ("baseline1_clinical_fair_linucb", "baseline1", "clinical_fair_linucb", X_baseline1),
        ("baseline2_linucb", "baseline2", "linucb", X_baseline2),
        ("baseline2_clinical_fair_linucb", "baseline2", "clinical_fair_linucb", X_baseline2),
    ]

    results: Dict[str, BanditRunResult] = {}

    for key, feature_set, method, X in configs:
        result = run_linucb_with_optional_fairness(
            X=X,
            y=y,
            groups=group_arr,
            method=method,
            reward_fn=reward_fn,
            method_name=key,
            feature_set=feature_set,
            reward_setting=reward_setting,
            fairness_group_name=fairness_group_name,
            alpha=alpha,
            ridge=ridge,
            clinical_lambda=clinical_lambda,
            seed=seed,
            order=order,
        )
        results[key] = result

    summary = pd.DataFrame([r.summary for r in results.values()])
    summary["vulnerable_groups"] = ", ".join(sorted(vulnerable_set))
    summary["undertriage_penalty"] = undertriage_penalty
    summary["medium_penalty_fraction"] = medium_penalty_fraction

    diagnostics: Dict[str, pd.DataFrame] = {}
    for key, result in results.items():
        diagnostics[key] = serious_routing_by_group(
            result.rounds,
            method_name=key,
        )

    delta_baseline2 = compare_serious_routing(
        baseline_rounds=results["baseline2_linucb"].rounds,
        fair_rounds=results["baseline2_clinical_fair_linucb"].rounds,
        baseline_name="baseline2_linucb",
        fair_name="baseline2_clinical_fair_linucb",
    )

    return {
        "summary": summary,
        "results": results,
        "diagnostics": diagnostics,
        "delta_baseline2": delta_baseline2,
        "vulnerable_groups": vulnerable_set,
        "order": order,
    }


def compact_display_columns() -> list[str]:
    """Recommended columns to display from the summary table in a notebook."""
    return [
        "method",
        "feature_set",
        "reward_setting",
        "fairness_group",
        "average_reward",
        "cumulative_reward",
        "serious_patient_low_priority_rate",
        "serious_patient_medium_priority_rate",
        "serious_patient_high_priority_rate",
        "serious_patient_low_or_medium_priority_rate",
        "serious_low_priority_rate_gap_across_groups",
        "serious_high_priority_rate_gap_across_groups",
        "serious_patient_medium_or_high_priority_rate",
        "non_serious_patient_low_priority_rate",
        "reward_gap_across_groups",
        "high_priority_action_rate_gap_across_groups",
        "vulnerable_groups",
    ]
