"""
mimic_iv_ed_newreward_riskgroups_adaptiveK_subgroupfair_bandit.py

Contextual bandit utilities for the MIMIC-IV-ED predicted-outcome
"newreward" mechanism with adaptive risk-based clinical subgroups,
subgroup-relative fairness, and aligned fairness evaluation metrics.

This version does NOT define fairness groups using sensitive attributes such as
race, ethnicity, sex, or gender. Risk groups are defined from predicted clinical
need/risk. The fair LinUCB penalty is defined within each risk group:

    P_t(a) = max(Rbar_{g_t,t} - r_t(a), 0)^2,

where Rbar_{g_t,t} is the running average reward previously achieved by the fair
policy for patients in the same risk group as patient t. Therefore, the policy
is not trying to equalize rewards across different risk levels. It only discourages
candidate actions that fall below the within-risk-group historical average.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Bandit feature construction
# ---------------------------------------------------------------------

def make_newreward_riskgroup_bandit_feature_matrix(
    df: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    exclude_cols: Optional[Iterable[str]] = None,
    include_risk_scores: bool = True,
    fairness_group_col: Optional[str] = "newreward_risk_group",
    sensitive_cols: Optional[Sequence[str]] = None,
    max_svd_features: int = 40,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[str], object]:
    """
    Build a dense feature matrix for LinUCB from mixed-type dataframe columns.

    The discrete risk subgroup indicator is excluded from the context features
    by default. Sensitive demographic columns are also excluded by default. The
    policy may still use continuous predicted clinical risk scores because they
    are part of the clinical decision state at decision time.
    """

    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import Normalizer

    from mimic_iv_ed_newreward_riskgroups_adaptiveK_subgroupfair import (
        _make_preprocessor,
        select_newreward_feature_columns,
    )

    df = df.copy()
    exclude = set(exclude_cols or [])

    if fairness_group_col is not None and fairness_group_col in df.columns:
        exclude.add(fairness_group_col)

    if sensitive_cols is None:
        sensitive_cols = (
            "race",
            "ethnicity",
            "gender",
            "sex",
            "anchor_age_group",
            "language",
            "marital_status",
            "insurance",
        )

    for col in sensitive_cols:
        if col in df.columns:
            exclude.add(col)

    for col in df.columns:
        lower = col.lower()
        if lower.startswith("newreward_r_action_"):
            exclude.add(col)
        if lower in {"chosen_action", "action", "old_reward", "realistic_reward"}:
            exclude.add(col)

    if feature_cols is None:
        feature_cols = select_newreward_feature_columns(
            df,
            exclude_cols=exclude,
            max_categorical_cardinality=60,
            include_free_text=False,
        )

    feature_cols = list(feature_cols)

    risk_cols = [
        "pred_p_hospitalized",
        "pred_p_critical",
        "pred_p_return_72h",
        "pred_p_expired",
        "pred_p_lwbs",
        "pred_los_score",
        "newreward_predicted_need_score",
        "newreward_scaled_need_score",
    ]

    if include_risk_scores:
        for col in risk_cols:
            if col in df.columns and col not in feature_cols and col not in exclude:
                feature_cols.append(col)

    preprocessor = _make_preprocessor(df, feature_cols)
    X_encoded = preprocessor.fit_transform(df[feature_cols])

    n_features_encoded = X_encoded.shape[1]
    if n_features_encoded > max_svd_features:
        n_components = min(max_svd_features, n_features_encoded - 1, len(df) - 1)
        if n_components < 2:
            X = X_encoded.toarray() if hasattr(X_encoded, "toarray") else np.asarray(X_encoded)
            pipeline = {
                "preprocessor": preprocessor,
                "svd": None,
                "normalizer": None,
                "used_feature_cols": feature_cols,
            }
        else:
            svd = TruncatedSVD(n_components=n_components, random_state=random_state)
            normalizer = Normalizer(copy=False)
            X = svd.fit_transform(X_encoded)
            X = normalizer.fit_transform(X)
            pipeline = {
                "preprocessor": preprocessor,
                "svd": svd,
                "normalizer": normalizer,
                "used_feature_cols": feature_cols,
            }
    else:
        X = X_encoded.toarray() if hasattr(X_encoded, "toarray") else np.asarray(X_encoded)
        pipeline = {
            "preprocessor": preprocessor,
            "svd": None,
            "normalizer": None,
            "used_feature_cols": feature_cols,
        }

    X = np.asarray(X, dtype=float)
    X = np.concatenate([np.ones((X.shape[0], 1), dtype=float), X], axis=1)

    return X, feature_cols, pipeline


# ---------------------------------------------------------------------
# LinUCB policies
# ---------------------------------------------------------------------

class ClinicalLinUCBNewReward:
    """
    Standard disjoint LinUCB for the predicted-outcome newreward experiment.

    For each action a, the policy maintains a ridge-regression reward model:

        theta_{a,t} = V_{a,t}^{-1} b_{a,t}.

    The non-fair score is:

        U_t(a) = z_t^T theta_{a,t}
                 + alpha sqrt(z_t^T V_{a,t}^{-1} z_t).
    """

    def __init__(
        self,
        n_actions: int,
        n_features: int,
        alpha: float = 0.50,
        ridge_lambda: float = 1.00,
        random_state: int = 42,
    ):
        self.n_actions = int(n_actions)
        self.n_features = int(n_features)
        self.alpha = float(alpha)
        self.ridge_lambda = float(ridge_lambda)
        self.rng = np.random.default_rng(random_state)

        self.A = np.zeros((self.n_actions, self.n_features, self.n_features), dtype=float)
        self.b = np.zeros((self.n_actions, self.n_features), dtype=float)
        self.counts = np.zeros(self.n_actions, dtype=int)

        for a in range(self.n_actions):
            self.A[a] = self.ridge_lambda * np.eye(self.n_features)

    def _score_action(self, x: np.ndarray, action: int) -> float:
        A_inv = np.linalg.inv(self.A[action])
        theta = A_inv @ self.b[action]
        mean = float(x @ theta)
        uncertainty = float(np.sqrt(max(x @ A_inv @ x, 0.0)))
        return mean + self.alpha * uncertainty

    def score_actions(self, x: np.ndarray) -> np.ndarray:
        return np.array([self._score_action(x, a) for a in range(self.n_actions)], dtype=float)

    def select_action(
        self,
        x: np.ndarray,
        group=None,
        candidate_rewards: Optional[Sequence[float]] = None,
    ) -> int:
        del group, candidate_rewards
        scores = self.score_actions(x)
        return int(np.argmax(scores))

    def update(self, x: np.ndarray, action: int, reward: float, group=None) -> None:
        del group
        action = int(action)
        reward = float(reward)
        self.A[action] += np.outer(x, x)
        self.b[action] += reward * x
        self.counts[action] += 1


class ClinicalSubgroupRelativeFairLinUCBNewReward(ClinicalLinUCBNewReward):
    """
    Risk-subgroup-relative fair LinUCB for the predicted-outcome newreward.

    The group must be a clinical risk group, not a sensitive-attribute group.

    For current patient t in risk group g_t, the policy tracks the running
    average reward previously achieved by the fair policy for the same risk group:

        Rbar_{g_t,t} = (1 / N_{g_t,t}) sum_{tau<t: g_tau=g_t} r_tau(a_tau).

    Candidate action a receives the subgroup-relative penalty:

        P_t(a) = max(Rbar_{g_t,t} - r_t(a), 0)^2.

    The fair score is:

        U_t^fair(a) = U_t(a) - gamma P_t(a).

    This does not force different risk levels to have the same average reward.
    It only discourages selecting actions whose predicted reward is below the
    historical average for clinically comparable patients.
    """

    def __init__(
        self,
        n_actions: int,
        n_features: int,
        alpha: float = 0.50,
        ridge_lambda: float = 1.00,
        fairness_gamma: float = 0.50,
        group_min_count: int = 20,
        random_state: int = 42,
    ):
        super().__init__(
            n_actions=n_actions,
            n_features=n_features,
            alpha=alpha,
            ridge_lambda=ridge_lambda,
            random_state=random_state,
        )
        self.fairness_gamma = float(fairness_gamma)
        self.group_min_count = int(group_min_count)
        self.group_reward_sum: Dict[object, float] = {}
        self.group_count: Dict[object, int] = {}

    def _group_average_reward(self, group) -> Optional[float]:
        count = self.group_count.get(group, 0)
        if count < self.group_min_count:
            return None
        return self.group_reward_sum[group] / count

    def subgroup_penalties(
        self,
        group,
        candidate_rewards: Optional[Sequence[float]],
    ) -> np.ndarray:
        penalties = np.zeros(self.n_actions, dtype=float)
        group_avg = self._group_average_reward(group)

        if group_avg is None or candidate_rewards is None:
            return penalties

        rewards = np.asarray(candidate_rewards, dtype=float)
        if rewards.shape[0] != self.n_actions:
            raise ValueError("candidate_rewards must have length n_actions.")

        penalties = np.maximum(group_avg - rewards, 0.0) ** 2
        return penalties

    def select_action(
        self,
        x: np.ndarray,
        group=None,
        candidate_rewards: Optional[Sequence[float]] = None,
    ) -> int:
        base_scores = self.score_actions(x)
        penalties = self.subgroup_penalties(group=group, candidate_rewards=candidate_rewards)
        scores = base_scores - self.fairness_gamma * penalties
        return int(np.argmax(scores))

    def update(self, x: np.ndarray, action: int, reward: float, group=None) -> None:
        super().update(x=x, action=action, reward=reward, group=group)
        if group not in self.group_reward_sum:
            self.group_reward_sum[group] = 0.0
            self.group_count[group] = 0
        self.group_reward_sum[group] += float(reward)
        self.group_count[group] += 1


# ---------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------

@dataclass
class NewRewardRiskGroupSubgroupFairExperimentConfig:
    n_actions: int = 3
    alpha: float = 0.50
    ridge_lambda: float = 1.00
    fairness_gamma: float = 0.50
    group_min_count: int = 20
    random_state: int = 42


# Alias for convenience/backward compatibility in notebooks.
NewRewardRiskGroupExperimentConfig = NewRewardRiskGroupSubgroupFairExperimentConfig


def run_newreward_riskgroup_bandit_experiment(
    X: np.ndarray,
    reward_matrix: np.ndarray,
    risk_groups: Optional[Sequence[object]] = None,
    config: NewRewardRiskGroupSubgroupFairExperimentConfig = NewRewardRiskGroupSubgroupFairExperimentConfig(),
) -> pd.DataFrame:
    """
    Run newreward bandit experiment.

    Policies included:
        - fixed_low
        - fixed_medium
        - fixed_high
        - random
        - linucb_newreward
        - fair_linucb_newreward
    """

    if reward_matrix.shape[0] != X.shape[0]:
        raise ValueError("X and reward_matrix must have the same number of rows.")
    if reward_matrix.shape[1] != config.n_actions:
        raise ValueError("reward_matrix columns must equal n_actions.")

    n = X.shape[0]
    if risk_groups is None:
        risk_groups = np.array(["all_risk"] * n, dtype=object)
    else:
        risk_groups = np.asarray(risk_groups, dtype=object)

    rng = np.random.default_rng(config.random_state)

    policies = {
        "fixed_low": None,
        "fixed_medium": None,
        "fixed_high": None,
        "random": None,
        "linucb_newreward": ClinicalLinUCBNewReward(
            n_actions=config.n_actions,
            n_features=X.shape[1],
            alpha=config.alpha,
            ridge_lambda=config.ridge_lambda,
            random_state=config.random_state,
        ),
        "fair_linucb_newreward": ClinicalSubgroupRelativeFairLinUCBNewReward(
            n_actions=config.n_actions,
            n_features=X.shape[1],
            alpha=config.alpha,
            ridge_lambda=config.ridge_lambda,
            fairness_gamma=config.fairness_gamma,
            group_min_count=config.group_min_count,
            random_state=config.random_state,
        ),
    }

    records = []

    for t in range(n):
        x_t = X[t]
        group_t = risk_groups[t]
        candidate_rewards_t = reward_matrix[t, :]

        for method_name, policy in policies.items():
            if method_name == "fixed_low":
                action = 0
            elif method_name == "fixed_medium":
                action = 1
            elif method_name == "fixed_high":
                action = 2
            elif method_name == "random":
                action = int(rng.integers(0, config.n_actions))
            else:
                action = policy.select_action(
                    x_t,
                    group=group_t,
                    candidate_rewards=candidate_rewards_t,
                )

            reward = float(reward_matrix[t, action])

            if policy is not None:
                policy.update(x=x_t, action=action, reward=reward, group=group_t)

            records.append(
                {
                    "t": t,
                    "method_name": method_name,
                    "risk_group": group_t,
                    "group": group_t,
                    "action": action,
                    "reward": reward,
                }
            )

    history = pd.DataFrame(records)
    history["cumulative_reward"] = history.groupby("method_name")["reward"].cumsum()
    history["average_reward_so_far"] = (
        history.groupby("method_name")["reward"].expanding().mean().reset_index(level=0, drop=True)
    )
    return history


# ---------------------------------------------------------------------
# Summaries and risk-group diagnostics
# ---------------------------------------------------------------------

def summarize_newreward_experiment(history: pd.DataFrame) -> pd.DataFrame:
    """Summarize average reward and low/medium/high priority rates by method."""
    rows = []
    for method_name, method_df in history.groupby("method_name"):
        rows.append(
            {
                "method_name": method_name,
                "n": len(method_df),
                "average_reward": method_df["reward"].mean(),
                "cumulative_reward": method_df["reward"].sum(),
                "low_priority_rate": (method_df["action"] == 0).mean(),
                "medium_priority_rate": (method_df["action"] == 1).mean(),
                "high_priority_rate": (method_df["action"] == 2).mean(),
                "action_0_rate": (method_df["action"] == 0).mean(),
                "action_1_rate": (method_df["action"] == 1).mean(),
                "action_2_rate": (method_df["action"] == 2).mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("average_reward", ascending=False).reset_index(drop=True)


def summarize_newreward_experiment_by_risk_group(history: pd.DataFrame) -> pd.DataFrame:
    """Summarize average reward and priority rates by method and risk group."""
    group_col = "risk_group" if "risk_group" in history.columns else "group"
    rows = []
    for (method_name, risk_group), group_df in history.groupby(["method_name", group_col]):
        rows.append(
            {
                "method_name": method_name,
                "risk_group": risk_group,
                "group": risk_group,
                "n": len(group_df),
                "average_reward": group_df["reward"].mean(),
                "low_priority_rate": (group_df["action"] == 0).mean(),
                "medium_priority_rate": (group_df["action"] == 1).mean(),
                "high_priority_rate": (group_df["action"] == 2).mean(),
                "action_0_rate": (group_df["action"] == 0).mean(),
                "action_1_rate": (group_df["action"] == 1).mean(),
                "action_2_rate": (group_df["action"] == 2).mean(),
            }
        )
    out = pd.DataFrame(rows)
    return _sort_risk_groups(out, risk_group_col="risk_group", method_col="method_name")


def summarize_newreward_experiment_by_group(history: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible alias for risk-group summary."""
    return summarize_newreward_experiment_by_risk_group(history)


def summarize_group_gap(history: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive reward-gap diagnostics across risk groups for each method.

    Because different risk levels can naturally have different rewards, this table
    should be interpreted as a diagnostic, not as the fairness objective.
    """
    group_summary = summarize_newreward_experiment_by_risk_group(history)
    rows = []
    for method_name, method_group_df in group_summary.groupby("method_name"):
        avg_rewards = method_group_df["average_reward"]
        rows.append(
            {
                "method_name": method_name,
                "min_group_reward": avg_rewards.min(),
                "max_group_reward": avg_rewards.max(),
                "reward_gap_max_minus_min": avg_rewards.max() - avg_rewards.min(),
                "group_reward_std": avg_rewards.std(),
                "n_groups": method_group_df["risk_group"].nunique(),
            }
        )
    return pd.DataFrame(rows).sort_values("reward_gap_max_minus_min").reset_index(drop=True)


def compare_fair_vs_nonfair_by_risk_group(
    history: pd.DataFrame,
    fair_method: str = "fair_linucb_newreward",
    nonfair_method: str = "linucb_newreward",
) -> pd.DataFrame:
    """
    Compute fair-minus-nonfair deltas across risk-based subgroups.

    Delta definition:
        Delta = result under fair_linucb_newreward - result under linucb_newreward.

    Returned delta columns:
        delta_low_priority_rate
        delta_medium_priority_rate
        delta_high_priority_rate
        delta_average_reward
    """
    summary = summarize_newreward_experiment_by_risk_group(history)
    summary = summary[summary["method_name"].isin([nonfair_method, fair_method])].copy()
    if summary.empty:
        raise ValueError("No matching fair/nonfair methods found in history.")

    metrics = [
        "low_priority_rate",
        "medium_priority_rate",
        "high_priority_rate",
        "average_reward",
    ]

    nonfair = summary[summary["method_name"] == nonfair_method].set_index("risk_group")
    fair = summary[summary["method_name"] == fair_method].set_index("risk_group")
    common_groups = nonfair.index.intersection(fair.index)
    if len(common_groups) == 0:
        raise ValueError("No common risk groups found between fair and nonfair methods.")

    rows = []
    for risk_group in common_groups:
        row = {"risk_group": risk_group, "n": int(fair.loc[risk_group, "n"])}
        for metric in metrics:
            row[f"linucb_{metric}"] = float(nonfair.loc[risk_group, metric])
            row[f"fair_linucb_{metric}"] = float(fair.loc[risk_group, metric])
            row[f"delta_{metric}"] = float(fair.loc[risk_group, metric] - nonfair.loc[risk_group, metric])
        rows.append(row)

    out = pd.DataFrame(rows)
    out = _sort_risk_groups(out, risk_group_col="risk_group", method_col=None)

    ordered_cols = [
        "risk_group",
        "n",
        "linucb_low_priority_rate",
        "fair_linucb_low_priority_rate",
        "delta_low_priority_rate",
        "linucb_medium_priority_rate",
        "fair_linucb_medium_priority_rate",
        "delta_medium_priority_rate",
        "linucb_high_priority_rate",
        "fair_linucb_high_priority_rate",
        "delta_high_priority_rate",
        "linucb_average_reward",
        "fair_linucb_average_reward",
        "delta_average_reward",
    ]
    return out[ordered_cols]



def add_subgroup_relative_fairness_evaluation_columns(
    history: pd.DataFrame,
    method_col: str = "method_name",
    group_col: Optional[str] = None,
    reward_col: str = "reward",
    time_col: str = "t",
    group_min_count: int = 20,
    gamma: float = 0.50,
) -> pd.DataFrame:
    """
    Add evaluation columns aligned with the subgroup-relative fairness objective.

    For each policy and risk group, compute the running average reward before
    time t:

        Rbar_{g_t,t} = mean of previous rewards in the same risk group.

    Then compute:

        shortfall_t = max(Rbar_{g_t,t} - r_t(a_t), 0),
        penalty_t   = shortfall_t^2,
        adjusted_t  = r_t(a_t) - gamma * penalty_t.

    For the first group_min_count observations in each method/group pair, the
    penalty is set to zero, matching the fair LinUCB implementation.
    """
    if group_col is None:
        group_col = "risk_group" if "risk_group" in history.columns else "group"

    required = [method_col, group_col, reward_col, time_col]
    missing = [col for col in required if col not in history.columns]
    if missing:
        raise ValueError(f"history is missing required columns: {missing}")

    df = history.copy()
    df = df.sort_values([method_col, group_col, time_col]).reset_index(drop=True)

    grouped = df.groupby([method_col, group_col], sort=False)
    df["subgroup_count_before"] = grouped.cumcount()
    df["subgroup_reward_sum_before"] = grouped[reward_col].cumsum() - df[reward_col]
    df["subgroup_reward_mean_before"] = np.where(
        df["subgroup_count_before"] > 0,
        df["subgroup_reward_sum_before"] / df["subgroup_count_before"],
        np.nan,
    )

    active = df["subgroup_count_before"] >= int(group_min_count)
    df["subgroup_relative_shortfall"] = 0.0
    df.loc[active, "subgroup_relative_shortfall"] = np.maximum(
        df.loc[active, "subgroup_reward_mean_before"] - df.loc[active, reward_col],
        0.0,
    )
    df["subgroup_relative_fairness_penalty"] = df["subgroup_relative_shortfall"] ** 2
    df["subgroup_shortfall_rate_indicator"] = (df["subgroup_relative_shortfall"] > 0).astype(int)
    df["fairness_adjusted_reward"] = df[reward_col] - float(gamma) * df["subgroup_relative_fairness_penalty"]

    return df


def summarize_aligned_fairness_metrics(
    history: pd.DataFrame,
    group_min_count: int = 20,
    gamma: float = 0.50,
    already_augmented: bool = False,
) -> pd.DataFrame:
    """
    Summarize metrics aligned with the subgroup-relative fairness objective.

    Lower is better for:
        mean_subgroup_relative_shortfall
        mean_subgroup_relative_fairness_penalty
        subgroup_shortfall_rate

    Higher is better for:
        average_reward
        fairness_adjusted_reward
    """
    if already_augmented:
        df = history.copy()
    else:
        df = add_subgroup_relative_fairness_evaluation_columns(
            history,
            group_min_count=group_min_count,
            gamma=gamma,
        )

    out = (
        df.groupby("method_name")
        .agg(
            n=("reward", "size"),
            average_reward=("reward", "mean"),
            cumulative_reward=("reward", "sum"),
            mean_subgroup_relative_shortfall=("subgroup_relative_shortfall", "mean"),
            mean_subgroup_relative_fairness_penalty=("subgroup_relative_fairness_penalty", "mean"),
            subgroup_shortfall_rate=("subgroup_shortfall_rate_indicator", "mean"),
            fairness_adjusted_reward=("fairness_adjusted_reward", "mean"),
            low_priority_rate=("action", lambda s: (s == 0).mean()),
            medium_priority_rate=("action", lambda s: (s == 1).mean()),
            high_priority_rate=("action", lambda s: (s == 2).mean()),
        )
        .reset_index()
        .sort_values("fairness_adjusted_reward", ascending=False)
        .reset_index(drop=True)
    )
    return out


def summarize_aligned_fairness_metrics_by_risk_group(
    history: pd.DataFrame,
    group_min_count: int = 20,
    gamma: float = 0.50,
    already_augmented: bool = False,
) -> pd.DataFrame:
    """Summarize aligned fairness metrics by policy and automatically selected risk group."""
    if already_augmented:
        df = history.copy()
    else:
        df = add_subgroup_relative_fairness_evaluation_columns(
            history,
            group_min_count=group_min_count,
            gamma=gamma,
        )

    group_col = "risk_group" if "risk_group" in df.columns else "group"
    out = (
        df.groupby(["method_name", group_col])
        .agg(
            n=("reward", "size"),
            average_reward=("reward", "mean"),
            mean_subgroup_relative_shortfall=("subgroup_relative_shortfall", "mean"),
            mean_subgroup_relative_fairness_penalty=("subgroup_relative_fairness_penalty", "mean"),
            subgroup_shortfall_rate=("subgroup_shortfall_rate_indicator", "mean"),
            fairness_adjusted_reward=("fairness_adjusted_reward", "mean"),
            low_priority_rate=("action", lambda s: (s == 0).mean()),
            medium_priority_rate=("action", lambda s: (s == 1).mean()),
            high_priority_rate=("action", lambda s: (s == 2).mean()),
        )
        .reset_index()
        .rename(columns={group_col: "risk_group"})
    )
    return _sort_risk_groups(out, risk_group_col="risk_group", method_col="method_name")


def compare_fair_vs_nonfair_aligned_fairness(
    history: pd.DataFrame,
    fair_method: str = "fair_linucb_newreward",
    nonfair_method: str = "linucb_newreward",
    group_min_count: int = 20,
    gamma: float = 0.50,
) -> pd.DataFrame:
    """
    Fair-minus-nonfair comparison using the fairness metrics aligned with the
    subgroup-relative objective.
    """
    summary = summarize_aligned_fairness_metrics(
        history,
        group_min_count=group_min_count,
        gamma=gamma,
    )
    fair_rows = summary[summary["method_name"] == fair_method]
    nonfair_rows = summary[summary["method_name"] == nonfair_method]
    if fair_rows.empty or nonfair_rows.empty:
        raise ValueError("Fair or nonfair method not found in history.")

    fair = fair_rows.iloc[0]
    nonfair = nonfair_rows.iloc[0]
    metrics = [
        "average_reward",
        "mean_subgroup_relative_shortfall",
        "mean_subgroup_relative_fairness_penalty",
        "subgroup_shortfall_rate",
        "fairness_adjusted_reward",
    ]

    rows = []
    for metric in metrics:
        rows.append(
            {
                "metric": metric,
                "linucb_newreward": float(nonfair[metric]),
                "fair_linucb_newreward": float(fair[metric]),
                "fair_minus_nonfair": float(fair[metric] - nonfair[metric]),
            }
        )
    return pd.DataFrame(rows)


def compare_fair_vs_nonfair_aligned_fairness_by_risk_group(
    history: pd.DataFrame,
    fair_method: str = "fair_linucb_newreward",
    nonfair_method: str = "linucb_newreward",
    group_min_count: int = 20,
    gamma: float = 0.50,
) -> pd.DataFrame:
    """
    Risk-group-level fair-minus-nonfair comparison using aligned fairness metrics.
    """
    summary = summarize_aligned_fairness_metrics_by_risk_group(
        history,
        group_min_count=group_min_count,
        gamma=gamma,
    )
    fair = summary[summary["method_name"] == fair_method].set_index("risk_group")
    nonfair = summary[summary["method_name"] == nonfair_method].set_index("risk_group")
    common_groups = nonfair.index.intersection(fair.index)
    if len(common_groups) == 0:
        raise ValueError("No common risk groups found between fair and nonfair methods.")

    metrics = [
        "average_reward",
        "mean_subgroup_relative_shortfall",
        "mean_subgroup_relative_fairness_penalty",
        "subgroup_shortfall_rate",
        "fairness_adjusted_reward",
    ]

    rows = []
    for risk_group in common_groups:
        row = {"risk_group": risk_group, "n": int(fair.loc[risk_group, "n"])}
        for metric in metrics:
            row[f"linucb_{metric}"] = float(nonfair.loc[risk_group, metric])
            row[f"fair_linucb_{metric}"] = float(fair.loc[risk_group, metric])
            row[f"delta_{metric}"] = float(fair.loc[risk_group, metric] - nonfair.loc[risk_group, metric])
        rows.append(row)

    out = pd.DataFrame(rows)
    out = _sort_risk_groups(out, risk_group_col="risk_group", method_col=None)
    ordered = [
        "risk_group",
        "n",
        "delta_average_reward",
        "delta_mean_subgroup_relative_shortfall",
        "delta_mean_subgroup_relative_fairness_penalty",
        "delta_subgroup_shortfall_rate",
        "delta_fairness_adjusted_reward",
    ]
    prefix_cols = [col for col in out.columns if col not in ordered]
    return out[ordered + prefix_cols]

def _sort_risk_groups(
    df: pd.DataFrame,
    risk_group_col: str = "risk_group",
    method_col: Optional[str] = "method_name",
) -> pd.DataFrame:
    if df.empty:
        return df
    import re

    default_order = [
        "very_low_risk",
        "low_risk",
        "moderate_low_risk",
        "moderate_risk",
        "moderate_high_risk",
        "high_risk",
        "very_high_risk",
    ]
    order_map = {name: i for i, name in enumerate(default_order)}

    def risk_order(value) -> int:
        value = str(value)
        if value in order_map:
            return order_map[value]
        match = re.search(r"risk_group_(\d+)", value)
        if match:
            return int(match.group(1))
        return 999

    out = df.copy()
    out["_risk_order"] = out[risk_group_col].map(risk_order).astype(int)
    sort_cols = []
    if method_col is not None and method_col in out.columns:
        sort_cols.append(method_col)
    sort_cols += ["_risk_order", risk_group_col]
    out = out.sort_values(sort_cols).drop(columns="_risk_order").reset_index(drop=True)
    return out
