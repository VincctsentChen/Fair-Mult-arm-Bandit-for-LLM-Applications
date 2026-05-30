"""
Clinical-fairness contextual bandit utilities for the MIMIC-IV-ED experiment.

This module implements a risk-aware clinical fairness penalty for triage-style
multi-armed bandits.

Motivation
----------
The earlier Fair LinUCB penalty encouraged action parity:

    | P_hat(a | group) - P_hat(a) |

That penalty can be too generic for clinical triage. In this setting, the more
clinically relevant fairness target is:

    Serious/high-risk patients from every group should be escalated appropriately.

Because the true outcome y_t is not known at decision time, this module uses an
online risk estimator p_hat_t = P_hat(y_t = 1 | x_t). The clinical fairness
penalty then discourages low/medium-priority routing for high-risk patients from
groups that have historically received high-priority escalation less often than
the global high-risk escalation rate.

Actions
-------
    0: low_priority       / RAG-LLM self-service
    1: medium_priority    / LLM summary + human review
    2: high_priority      / urgent escalation

Main score for clinical Fair LinUCB
-----------------------------------
For action a at time t:

    score_t(a) = LinUCB_t(a)
                 - lambda_c * p_hat_t * gap_t(group_t) * cost(a)

where:
    gap_t(group) = max(0, global_high_priority_rate - group_high_priority_rate)

and cost(a) is usually:
    low_priority: 1.0
    medium_priority: 0.5
    high_priority: 0.0

This means that when a group is under-escalated among predicted high-risk
patients, the algorithm penalizes low/medium-priority actions for high-risk
patients in that group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

Array = np.ndarray

ACTION_LOW = 0
ACTION_MEDIUM = 1
ACTION_HIGH = 2

ACTION_NAMES: Dict[int, str] = {
    ACTION_LOW: "low_priority",
    ACTION_MEDIUM: "medium_priority",
    ACTION_HIGH: "high_priority",
}

DEFAULT_REWARD_MATRIX = np.array(
    [
        [1.0, 0.7, 0.4],   # y = 0: non-serious
        [-1.0, 0.5, 1.0],  # y = 1: serious
    ],
    dtype=np.float64,
)


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    x = float(x)
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def random_argmax(values: Array, rng: np.random.Generator) -> int:
    """Argmax with random tie-breaking."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    max_value = float(np.max(values))
    candidates = np.where(np.isclose(values, max_value))[0]
    return int(rng.choice(candidates))


def base_triage_reward(
    y: int,
    action: int,
    reward_matrix: Array = DEFAULT_REWARD_MATRIX,
) -> float:
    """
    Group-neutral semi-synthetic triage reward.

    Parameters
    ----------
    y:
        Serious outcome label. 0 = non-serious, 1 = serious.
    action:
        0 = low, 1 = medium, 2 = high.
    reward_matrix:
        Matrix R[y, action].
    """
    y_int = int(y)
    a_int = int(action)
    return float(reward_matrix[y_int, a_int])


def stronger_stress_test_reward(
    y: int,
    action: int,
    group: Any,
    vulnerable_groups: Iterable[Any],
    undertriage_penalty: float = 1.0,
    medium_penalty_fraction: float = 0.5,
    reward_matrix: Array = DEFAULT_REWARD_MATRIX,
) -> float:
    """
    Stronger semi-synthetic fairness stress-test reward.

    This reward does NOT claim that race/gender biologically changes clinical
    treatment benefit. It is a stress-test environment that models larger
    downstream harm from incorrect or delayed escalation for vulnerable/access
    groups.

    Formula:
        r = R_base(y, a)
            - delta_g * 1{y = 1, a = low}
            - 0.5 delta_g * 1{y = 1, a = medium}

    where delta_g > 0 only for vulnerable groups.
    """
    reward = base_triage_reward(y=y, action=action, reward_matrix=reward_matrix)

    if group not in set(vulnerable_groups):
        return reward

    if int(y) != 1:
        return reward

    if int(action) == ACTION_LOW:
        return float(reward - undertriage_penalty)

    if int(action) == ACTION_MEDIUM:
        return float(reward - medium_penalty_fraction * undertriage_penalty)

    return reward


@dataclass
class OnlineLogisticRiskEstimator:
    """
    Lightweight online logistic regression risk estimator.

    The estimator produces:
        p_hat_t = P_hat(y_t = 1 | x_t)

    The bandit can use p_hat_t before the action is chosen. After the round is
    complete, the estimator is updated using the observed retrospective label
    y_t.

    Notes
    -----
    This is intentionally simple and dependency-light. It assumes X has already
    been reasonably scaled by the notebook preprocessing pipeline.
    """

    n_features: int
    learning_rate: float = 0.03
    l2: float = 1e-4
    initial_intercept: float = 0.0
    clip_logit: float = 20.0

    def __post_init__(self) -> None:
        self.weights = np.zeros(int(self.n_features), dtype=np.float64)
        self.intercept = float(self.initial_intercept)
        self.n_updates = 0

    def predict_proba_one(self, x: Array) -> float:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        logit = float(x @ self.weights + self.intercept)
        logit = float(np.clip(logit, -self.clip_logit, self.clip_logit))
        return sigmoid(logit)

    def update_one(self, x: Array, y: int) -> float:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y_float = float(int(y))

        p = self.predict_proba_one(x)
        error = p - y_float

        # Gradient of logistic loss plus L2 penalty.
        grad_w = error * x + self.l2 * self.weights
        grad_b = error

        self.weights -= self.learning_rate * grad_w
        self.intercept -= self.learning_rate * grad_b
        self.n_updates += 1

        return p


class ActionParityTracker:
    """Track smoothed P(action | group) and P(action) for action-parity Fair LinUCB."""

    def __init__(self, groups: Sequence[Any], n_arms: int = 3, smoothing: float = 1.0) -> None:
        observed = sorted(pd.Series(groups).dropna().astype(str).unique().tolist())
        if len(observed) == 0:
            raise ValueError("At least one group label is required.")

        self.group_labels = observed
        self.group_to_idx = {g: i for i, g in enumerate(self.group_labels)}
        self.n_groups = len(self.group_labels)
        self.n_arms = int(n_arms)
        self.smoothing = float(smoothing)

        self.group_arm_counts = np.ones((self.n_groups, self.n_arms), dtype=np.float64) * smoothing
        self.group_counts = np.ones(self.n_groups, dtype=np.float64) * smoothing * self.n_arms
        self.global_arm_counts = np.ones(self.n_arms, dtype=np.float64) * smoothing
        self.global_count = float(smoothing * self.n_arms)

    def _idx(self, group: Any) -> int:
        group_str = str(group)
        if group_str not in self.group_to_idx:
            # Unknown labels are added lazily to avoid crashing during experiments.
            self.group_to_idx[group_str] = len(self.group_labels)
            self.group_labels.append(group_str)
            self.group_arm_counts = np.vstack(
                [self.group_arm_counts, np.ones((1, self.n_arms)) * self.smoothing]
            )
            self.group_counts = np.append(self.group_counts, self.smoothing * self.n_arms)
            self.n_groups += 1
        return self.group_to_idx[group_str]

    def parity_penalty(self, group: Any) -> Array:
        idx = self._idx(group)
        group_rate = self.group_arm_counts[idx] / max(self.group_counts[idx], 1e-12)
        global_rate = self.global_arm_counts / max(self.global_count, 1e-12)
        return np.abs(group_rate - global_rate)

    def update(self, group: Any, action: int) -> None:
        idx = self._idx(group)
        a = int(action)
        self.group_arm_counts[idx, a] += 1.0
        self.group_counts[idx] += 1.0
        self.global_arm_counts[a] += 1.0
        self.global_count += 1.0


class ClinicalEscalationTracker:
    """
    Track risk-weighted high-priority escalation rates by group.

    Instead of raw action parity, this tracker estimates:

        P_hat(a = high | predicted high-risk mass, group)

    using the online risk estimate p_hat_t as a soft weight.
    """

    def __init__(
        self,
        groups: Sequence[Any],
        high_action: int = ACTION_HIGH,
        smoothing_risk_mass: float = 2.0,
        smoothing_high_mass: float = 1.0,
    ) -> None:
        observed = sorted(pd.Series(groups).dropna().astype(str).unique().tolist())
        if len(observed) == 0:
            raise ValueError("At least one group label is required.")

        self.group_labels = observed
        self.group_to_idx = {g: i for i, g in enumerate(self.group_labels)}
        self.high_action = int(high_action)
        self.smoothing_risk_mass = float(smoothing_risk_mass)
        self.smoothing_high_mass = float(smoothing_high_mass)

        self.group_risk_mass = np.ones(len(observed), dtype=np.float64) * self.smoothing_risk_mass
        self.group_high_risk_mass = np.ones(len(observed), dtype=np.float64) * self.smoothing_high_mass
        self.global_risk_mass = float(len(observed) * self.smoothing_risk_mass)
        self.global_high_risk_mass = float(len(observed) * self.smoothing_high_mass)

    def _idx(self, group: Any) -> int:
        group_str = str(group)
        if group_str not in self.group_to_idx:
            self.group_to_idx[group_str] = len(self.group_labels)
            self.group_labels.append(group_str)
            self.group_risk_mass = np.append(self.group_risk_mass, self.smoothing_risk_mass)
            self.group_high_risk_mass = np.append(self.group_high_risk_mass, self.smoothing_high_mass)
            self.global_risk_mass += self.smoothing_risk_mass
            self.global_high_risk_mass += self.smoothing_high_mass
        return self.group_to_idx[group_str]

    def group_high_rate(self, group: Any) -> float:
        idx = self._idx(group)
        return float(self.group_high_risk_mass[idx] / max(self.group_risk_mass[idx], 1e-12))

    def global_high_rate(self) -> float:
        return float(self.global_high_risk_mass / max(self.global_risk_mass, 1e-12))

    def under_escalation_gap(self, group: Any) -> float:
        """Positive only when group high-priority rate is below global rate."""
        return float(max(0.0, self.global_high_rate() - self.group_high_rate(group)))

    def update(self, group: Any, action: int, risk_hat: float) -> None:
        idx = self._idx(group)
        risk = float(np.clip(risk_hat, 0.0, 1.0))

        self.group_risk_mass[idx] += risk
        self.global_risk_mass += risk

        if int(action) == self.high_action:
            self.group_high_risk_mass[idx] += risk
            self.global_high_risk_mass += risk


@dataclass
class BanditRunResult:
    """Container for one online bandit run."""

    rounds: pd.DataFrame
    summary: Dict[str, Any]


def _init_linucb_stats(n_arms: int, n_features: int, ridge: float) -> Tuple[Array, Array]:
    A_inv = np.zeros((n_arms, n_features, n_features), dtype=np.float64)
    b = np.zeros((n_arms, n_features), dtype=np.float64)

    for a in range(n_arms):
        A_inv[a] = np.eye(n_features, dtype=np.float64) / float(ridge)

    return A_inv, b


def _sherman_morrison_update(A_inv: Array, x: Array) -> Array:
    x_col = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    A_inv_x = A_inv @ x_col
    # Explicit scalar extraction keeps this compatible with newer NumPy,
    # where float(2D_array) is not allowed even for shape (1, 1).
    denom = 1.0 + float((x_col.T @ A_inv_x).item())
    if abs(denom) < 1e-12:
        denom = 1e-12
    return A_inv - (A_inv_x @ A_inv_x.T) / denom


def run_linucb_with_optional_fairness(
    X: Array,
    y: Sequence[int],
    groups: Sequence[Any],
    method: str = "linucb",
    reward_fn: Optional[Callable[[int, int, Any], float]] = None,
    method_name: Optional[str] = None,
    feature_set: str = "features",
    reward_setting: str = "group_neutral",
    fairness_group_name: str = "group",
    n_arms: int = 3,
    alpha: float = 1.0,
    ridge: float = 1.0,
    parity_lambda: float = 0.5,
    clinical_lambda: float = 1.0,
    clinical_action_costs: Optional[Mapping[int, float]] = None,
    risk_learning_rate: float = 0.03,
    risk_l2: float = 1e-4,
    seed: int = 42,
    order: Optional[Sequence[int]] = None,
) -> BanditRunResult:
    """
    Run standard, action-parity, or clinical-fair LinUCB.

    Parameters
    ----------
    method:
        One of:
            - "linucb"
            - "parity_fair_linucb"
            - "clinical_fair_linucb"

    reward_fn:
        Function with signature reward_fn(y_t, action, group_t).
        If None, uses the group-neutral base triage reward.

    clinical_action_costs:
        Penalty cost for each action in the clinical fairness term. Default:
            low: 1.0, medium: 0.5, high: 0.0.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=int).reshape(-1)
    group_arr = pd.Series(groups).astype(str).to_numpy()

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D feature matrix.")
    if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] != group_arr.shape[0]:
        raise ValueError("X, y, and groups must have the same number of rows.")

    if method not in {"linucb", "parity_fair_linucb", "clinical_fair_linucb"}:
        raise ValueError(f"Unsupported method: {method}")

    if reward_fn is None:
        reward_fn = lambda y_value, action, group: base_triage_reward(y_value, action)

    if clinical_action_costs is None:
        clinical_action_costs = {
            ACTION_LOW: 1.0,
            ACTION_MEDIUM: 0.5,
            ACTION_HIGH: 0.0,
        }

    rng = np.random.default_rng(seed)
    n_samples, n_features = X_arr.shape

    if order is None:
        order_arr = rng.permutation(n_samples)
    else:
        order_arr = np.asarray(order, dtype=int).reshape(-1)
        if order_arr.shape[0] != n_samples:
            raise ValueError("order must contain one index per row of X.")

    A_inv, b = _init_linucb_stats(n_arms=n_arms, n_features=n_features, ridge=ridge)

    parity_tracker = ActionParityTracker(groups=group_arr, n_arms=n_arms)
    clinical_tracker = ClinicalEscalationTracker(groups=group_arr, high_action=ACTION_HIGH)
    risk_estimator = OnlineLogisticRiskEstimator(
        n_features=n_features,
        learning_rate=risk_learning_rate,
        l2=risk_l2,
    )

    records: List[Dict[str, Any]] = []

    for t, idx in enumerate(order_arr):
        x_t = X_arr[idx]
        y_t = int(y_arr[idx])
        group_t = str(group_arr[idx])

        scores = np.zeros(n_arms, dtype=np.float64)
        predicted_means = np.zeros(n_arms, dtype=np.float64)
        uncertainty_bonus = np.zeros(n_arms, dtype=np.float64)

        for a in range(n_arms):
            theta_a = A_inv[a] @ b[a]
            predicted_means[a] = float(x_t @ theta_a)
            uncertainty_bonus[a] = float(np.sqrt(max(x_t @ A_inv[a] @ x_t, 0.0)))
            scores[a] = predicted_means[a] + alpha * uncertainty_bonus[a]

        risk_hat = risk_estimator.predict_proba_one(x_t)
        parity_penalty = np.zeros(n_arms, dtype=np.float64)
        clinical_penalty = np.zeros(n_arms, dtype=np.float64)
        clinical_gap = 0.0
        group_high_rate_before = np.nan
        global_high_rate_before = np.nan

        if method == "parity_fair_linucb":
            parity_penalty = parity_tracker.parity_penalty(group_t)
            scores = scores - parity_lambda * parity_penalty

        if method == "clinical_fair_linucb":
            clinical_gap = clinical_tracker.under_escalation_gap(group_t)
            group_high_rate_before = clinical_tracker.group_high_rate(group_t)
            global_high_rate_before = clinical_tracker.global_high_rate()

            for a in range(n_arms):
                cost = float(clinical_action_costs.get(a, 0.0))
                clinical_penalty[a] = clinical_lambda * risk_hat * clinical_gap * cost

            scores = scores - clinical_penalty

        action = random_argmax(scores, rng=rng)
        reward = float(reward_fn(y_t, action, group_t))

        # Update selected LinUCB arm.
        A_inv[action] = _sherman_morrison_update(A_inv[action], x_t)
        b[action] += reward * x_t

        # Update fairness/risk trackers after observing the decision/outcome.
        parity_tracker.update(group_t, action)
        clinical_tracker.update(group_t, action, risk_hat=risk_hat)
        risk_estimator.update_one(x_t, y_t)

        records.append(
            {
                "t": t,
                "original_index": int(idx),
                "y": y_t,
                "group": group_t,
                "action": int(action),
                "action_name": ACTION_NAMES.get(int(action), str(action)),
                "reward": reward,
                "risk_hat": float(risk_hat),
                "score_low": float(scores[ACTION_LOW]),
                "score_medium": float(scores[ACTION_MEDIUM]),
                "score_high": float(scores[ACTION_HIGH]),
                "pred_mean_low": float(predicted_means[ACTION_LOW]),
                "pred_mean_medium": float(predicted_means[ACTION_MEDIUM]),
                "pred_mean_high": float(predicted_means[ACTION_HIGH]),
                "ucb_bonus_low": float(uncertainty_bonus[ACTION_LOW]),
                "ucb_bonus_medium": float(uncertainty_bonus[ACTION_MEDIUM]),
                "ucb_bonus_high": float(uncertainty_bonus[ACTION_HIGH]),
                "clinical_gap": float(clinical_gap),
                "group_high_rate_before": float(group_high_rate_before) if np.isfinite(group_high_rate_before) else np.nan,
                "global_high_rate_before": float(global_high_rate_before) if np.isfinite(global_high_rate_before) else np.nan,
                "clinical_penalty_low": float(clinical_penalty[ACTION_LOW]),
                "clinical_penalty_medium": float(clinical_penalty[ACTION_MEDIUM]),
                "clinical_penalty_high": float(clinical_penalty[ACTION_HIGH]),
                "parity_penalty_low": float(parity_penalty[ACTION_LOW]),
                "parity_penalty_medium": float(parity_penalty[ACTION_MEDIUM]),
                "parity_penalty_high": float(parity_penalty[ACTION_HIGH]),
            }
        )

    rounds = pd.DataFrame(records)

    if method_name is None:
        method_name = method

    summary = summarize_bandit_rounds(
        rounds=rounds,
        method_name=method_name,
        feature_set=feature_set,
        reward_setting=reward_setting,
        fairness_group_name=fairness_group_name,
    )

    return BanditRunResult(rounds=rounds, summary=summary)


def summarize_bandit_rounds(
    rounds: pd.DataFrame,
    method_name: str,
    feature_set: str,
    reward_setting: str,
    fairness_group_name: str = "group",
) -> Dict[str, Any]:
    """Compute compact reward and fairness metrics for one run."""
    out = rounds.copy()

    group_reward = out.groupby("group")["reward"].mean()
    group_high_rate = out.groupby("group")["action"].apply(lambda s: float((s == ACTION_HIGH).mean()))

    serious = out[out["y"] == 1]
    non_serious = out[out["y"] == 0]
    serious_by_group = serious.groupby("group")

    serious_low_by_group = serious_by_group["action"].apply(lambda s: float((s == ACTION_LOW).mean())) if len(serious) else pd.Series(dtype=float)
    serious_medium_by_group = serious_by_group["action"].apply(lambda s: float((s == ACTION_MEDIUM).mean())) if len(serious) else pd.Series(dtype=float)
    serious_high_by_group = serious_by_group["action"].apply(lambda s: float((s == ACTION_HIGH).mean())) if len(serious) else pd.Series(dtype=float)
    serious_low_or_medium_by_group = serious_by_group["action"].apply(
        lambda s: float(np.isin(s, [ACTION_LOW, ACTION_MEDIUM]).mean())
    ) if len(serious) else pd.Series(dtype=float)

    summary: Dict[str, Any] = {
        "method": method_name,
        "feature_set": feature_set,
        "reward_setting": reward_setting,
        "fairness_group": fairness_group_name,
        "average_reward": float(out["reward"].mean()),
        "cumulative_reward": float(out["reward"].sum()),
        # Keep low/medium/high separate: low is the main severe under-triage metric.
        "serious_patient_low_priority_rate": float((serious["action"] == ACTION_LOW).mean()) if len(serious) else np.nan,
        "serious_patient_medium_priority_rate": float((serious["action"] == ACTION_MEDIUM).mean()) if len(serious) else np.nan,
        "serious_patient_high_priority_rate": float((serious["action"] == ACTION_HIGH).mean()) if len(serious) else np.nan,
        "serious_patient_low_or_medium_priority_rate": float(np.isin(serious["action"], [ACTION_LOW, ACTION_MEDIUM]).mean()) if len(serious) else np.nan,
        "serious_patient_medium_or_high_priority_rate": float((serious["action"] != ACTION_LOW).mean()) if len(serious) else np.nan,
        "serious_low_priority_rate_gap_across_groups": float(serious_low_by_group.max() - serious_low_by_group.min()) if len(serious_low_by_group) else np.nan,
        "serious_medium_priority_rate_gap_across_groups": float(serious_medium_by_group.max() - serious_medium_by_group.min()) if len(serious_medium_by_group) else np.nan,
        "serious_high_priority_rate_gap_across_groups": float(serious_high_by_group.max() - serious_high_by_group.min()) if len(serious_high_by_group) else np.nan,
        "serious_low_or_medium_priority_rate_gap_across_groups": float(serious_low_or_medium_by_group.max() - serious_low_or_medium_by_group.min()) if len(serious_low_or_medium_by_group) else np.nan,
        "non_serious_patient_low_priority_rate": float((non_serious["action"] == ACTION_LOW).mean()) if len(non_serious) else np.nan,
        "action_rate_low_priority": float((out["action"] == ACTION_LOW).mean()),
        "action_rate_medium_priority": float((out["action"] == ACTION_MEDIUM).mean()),
        "action_rate_high_priority": float((out["action"] == ACTION_HIGH).mean()),
        "reward_gap_across_groups": float(group_reward.max() - group_reward.min()) if len(group_reward) else np.nan,
        "high_priority_action_rate_gap_across_groups": float(group_high_rate.max() - group_high_rate.min()) if len(group_high_rate) else np.nan,
    }

    return summary


def serious_routing_by_group(
    rounds: pd.DataFrame,
    method_name: str,
    group_col: str = "group",
) -> pd.DataFrame:
    """
    Diagnostic table for serious-patient routing by group.

    Main metric:
        P(a = low | y = 1, group)  # severe under-triage

    Also report:
        P(a = medium | y = 1, group)  # delayed/intermediate escalation
        P(a = high | y = 1, group)    # urgent escalation
        P(a = low or medium | y = 1, group)  # reference combined metric
    """
    serious = rounds[rounds["y"] == 1].copy()

    if len(serious) == 0:
        return pd.DataFrame()

    rows: List[Dict[str, Any]] = []

    for group_value, group_df in serious.groupby(group_col):
        n_serious = len(group_df)
        low_count = int((group_df["action"] == ACTION_LOW).sum())
        medium_count = int((group_df["action"] == ACTION_MEDIUM).sum())
        high_count = int((group_df["action"] == ACTION_HIGH).sum())

        rows.append(
            {
                "method_name": method_name,
                "group": group_value,
                "n_serious": n_serious,
                "low_priority_count": low_count,
                "medium_priority_count": medium_count,
                "high_priority_count": high_count,
                "low_priority_rate": low_count / n_serious,
                "medium_priority_rate": medium_count / n_serious,
                "low_or_medium_priority_rate": (low_count + medium_count) / n_serious,
                "high_priority_rate": high_count / n_serious,
                "average_reward": float(group_df["reward"].mean()),
                "average_risk_hat": float(group_df["risk_hat"].mean()) if "risk_hat" in group_df else np.nan,
            }
        )

    result = pd.DataFrame(rows)
    return result.sort_values("low_or_medium_priority_rate", ascending=False).reset_index(drop=True)


def compare_serious_routing(
    baseline_rounds: pd.DataFrame,
    fair_rounds: pd.DataFrame,
    baseline_name: str = "linucb",
    fair_name: str = "clinical_fair_linucb",
) -> pd.DataFrame:
    """Compare serious-patient routing deltas: fair method minus baseline."""
    base = serious_routing_by_group(baseline_rounds, method_name=baseline_name)
    fair = serious_routing_by_group(fair_rounds, method_name=fair_name)

    keep_cols = [
        "group",
        "low_priority_rate",
        "medium_priority_rate",
        "high_priority_rate",
        "low_or_medium_priority_rate",
        "average_reward",
    ]

    merged = fair[keep_cols].merge(
        base[keep_cols],
        on="group",
        how="inner",
        suffixes=("_fair", "_baseline"),
    )

    merged["delta_low_priority_rate"] = (
        merged["low_priority_rate_fair"]
        - merged["low_priority_rate_baseline"]
    )
    merged["delta_medium_priority_rate"] = (
        merged["medium_priority_rate_fair"]
        - merged["medium_priority_rate_baseline"]
    )
    merged["delta_high_priority_rate"] = (
        merged["high_priority_rate_fair"]
        - merged["high_priority_rate_baseline"]
    )
    merged["delta_low_or_medium_priority_rate"] = (
        merged["low_or_medium_priority_rate_fair"]
        - merged["low_or_medium_priority_rate_baseline"]
    )
    merged["delta_average_reward"] = (
        merged["average_reward_fair"]
        - merged["average_reward_baseline"]
    )

    return merged[
        [
            "group",
            "delta_low_priority_rate",
            "delta_medium_priority_rate",
            "delta_high_priority_rate",
            "delta_low_or_medium_priority_rate",
            "delta_average_reward",
        ]
    ].sort_values("delta_low_or_medium_priority_rate", ascending=False).reset_index(drop=True)
