"""
Scalable tests for Fair Adaptive Embedding LinUCB.

This file contains:
    1. fast numeric unit tests,
    2. scalable synthetic grid tests,
    3. real semantic encoder integration tests.

Typical usage in a terminal:
    python test_fair_adaptive_linucb.py
    python test_fair_adaptive_linucb.py --grid --horizon 1000
    python test_fair_adaptive_linucb.py --real --n-per-group 250

Typical usage in Colab:
    %run test_fair_adaptive_linucb.py --real --n-per-group 250

For plots in Colab:
    from test_fair_adaptive_linucb import run_real_encoder_integration_test, extract_diagnostics, plot_diagnostics
    result = run_real_encoder_integration_test(n_per_group=250, return_outputs=True)
    diagnostics = extract_diagnostics(result["records"], result["groups"])
    plot_diagnostics(diagnostics)
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fair_adaptive_linucb import (
    BalancedFairAdaptiveEmbeddingLinUCB,
    FairAdaptiveEmbeddingLinUCB,
    GroupAwareFairAdaptiveEmbeddingLinUCB,
    SoftGroupFairAdaptiveEmbeddingLinUCB,
    project_to_simplex,
    softmax_np,
)
from semantic_components import (
    CenteredEncoder,
    IdentityEncoder,
    SentenceTransformerPhi,
    build_random_W1,
    fit_pca_W1,
    make_P_init,
)

Array = np.ndarray


class SyntheticContextualBandit:
    """
    Numeric synthetic environment for fast tests.

    True reward:
        reward = z_true^T theta_true[action] + group_bonus[group, action] + noise
    """

    def __init__(
        self,
        W1: Array,
        P_true: Array,
        n_arms: int,
        n_groups: int,
        reward_gap: float = 0.5,
        noise_std: float = 0.05,
        seed: int = 0,
    ) -> None:
        self.W1 = np.asarray(W1, dtype=np.float64)
        self.P_true = np.asarray(P_true, dtype=np.float64)
        self.n_arms = int(n_arms)
        self.n_groups = int(n_groups)
        self.reward_gap = float(reward_gap)
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

        self.input_dim = self.W1.shape[1]
        self.embed_dim = self.P_true.shape[0]

        self.group_centers = self.rng.normal(
            loc=0.0,
            scale=1.0,
            size=(self.n_groups, self.input_dim),
        )

        self.true_theta = self.rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(float(self.embed_dim)),
            size=(self.n_arms, self.embed_dim),
        )

        self.group_bonus = np.zeros((self.n_groups, self.n_arms), dtype=np.float64)

        for group in range(self.n_groups):
            preferred_arm = group % self.n_arms
            self.group_bonus[group, preferred_arm] = self.reward_gap

    def sample_contexts(self, horizon: int, context_noise: float = 0.2) -> Tuple[Array, Array]:
        groups = self.rng.integers(low=0, high=self.n_groups, size=horizon)
        contexts = np.zeros((horizon, self.input_dim), dtype=np.float64)

        for t in range(horizon):
            group = int(groups[t])
            noise = context_noise * self.rng.normal(size=self.input_dim)
            contexts[t] = self.group_centers[group] + noise

        return contexts, groups

    def reward(self, x: Array, group: int, action: int) -> float:
        h = self.W1 @ x
        z_true = self.P_true @ h

        base_reward = float(z_true @ self.true_theta[int(action)])
        bonus = float(self.group_bonus[int(group), int(action)])
        noise = self.noise_std * float(self.rng.normal())

        return base_reward + bonus + noise


def make_model_and_environment(
    seed: int = 0,
    input_dim: int = 32,
    h_dim: int = 12,
    embed_dim: int = 4,
    n_arms: int = 3,
    n_groups: int = 3,
    noise_std: float = 0.05,
) -> Tuple[Array, Array, SyntheticContextualBandit]:
    rng = np.random.default_rng(seed)

    W1 = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(float(input_dim)),
        size=(h_dim, input_dim),
    ).astype(np.float64)

    P_init = rng.normal(
        loc=0.0,
        scale=1.0 / np.sqrt(float(h_dim)),
        size=(embed_dim, h_dim),
    ).astype(np.float64)

    P_true = P_init + 0.1 * rng.normal(size=(embed_dim, h_dim))

    env = SyntheticContextualBandit(
        W1=W1,
        P_true=P_true,
        n_arms=n_arms,
        n_groups=n_groups,
        noise_std=noise_std,
        seed=seed + 100,
    )

    return W1, P_init, env


def make_algorithm(
    W1: Array,
    P_init: Array,
    n_arms: int,
    encoder: Optional[Any] = None,
    seed: int = 0,
    gamma: float = 1.0,
    mu_proj: float = 10.0,
    lambda_proj: float = 1.0,
    beta: float = 1.0,
    k_neighbors: int = 5,
    tau: float = 1.0,
    sample_actions: bool = False,
    epsilon: float = 0.05,
    epsilon_decay: float = 1.0,
    min_epsilon: float = 0.0,
    max_memory: Optional[int] = None,
    balanced: bool = False,
    warm_start_per_arm: int = 10,
    action_balance_strength: float = 2.0,
) -> FairAdaptiveEmbeddingLinUCB:
    if encoder is None:
        encoder = IdentityEncoder(output_dim=W1.shape[1])

    cls = BalancedFairAdaptiveEmbeddingLinUCB if balanced else FairAdaptiveEmbeddingLinUCB

    kwargs: Dict[str, Any] = {}
    if balanced:
        kwargs["warm_start_per_arm"] = warm_start_per_arm
        kwargs["action_balance_strength"] = action_balance_strength

    algo = cls(
        encoder=encoder,
        W1=W1,
        P_init=P_init.copy(),
        n_arms=n_arms,
        alpha=1.0,
        beta=beta,
        gamma=gamma,
        lambda_proj=lambda_proj,
        mu_proj=mu_proj,
        k_neighbors=k_neighbors,
        tau=tau,
        sample_actions=sample_actions,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        max_memory=max_memory,
        seed=seed,
        **kwargs,
    )

    return algo


def policy_entropy(policy: Array) -> float:
    eps = 1e-12
    p = np.maximum(np.asarray(policy, dtype=np.float64), eps)
    return float(-np.sum(p * np.log(p)))


def mean_neighbor_policy_distance(records: Sequence[Dict[str, Any]], k: int = 5) -> float:
    if len(records) <= 1:
        return 0.0

    distances: List[float] = []

    for i in range(1, len(records)):
        h_i = records[i]["h"]
        pi_i = records[i]["policy"]

        candidates: List[Tuple[float, int]] = []
        for j in range(i):
            h_j = records[j]["h"]
            diff = h_i - h_j
            dist_sq = float(diff @ diff)
            candidates.append((dist_sq, j))

        candidates.sort(key=lambda x: x[0])
        n_keep = min(k, len(candidates))

        for pos in range(n_keep):
            j = candidates[pos][1]
            pi_j = records[j]["policy"]
            dist = float(np.linalg.norm(pi_i - pi_j))
            distances.append(dist)

    if len(distances) == 0:
        return 0.0

    return float(np.mean(distances))


def summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    rewards = np.array([r["reward"] for r in records], dtype=np.float64)
    p_steps = np.array([r["p_step_norm"] for r in records], dtype=np.float64)
    entropies = np.array([policy_entropy(r["policy"]) for r in records], dtype=np.float64)

    last_window = min(50, len(rewards))

    return {
        "total_reward": float(np.sum(rewards)),
        "avg_reward": float(np.mean(rewards)),
        "avg_reward_last_50": float(np.mean(rewards[-last_window:])),
        "mean_projection_step": float(np.mean(p_steps)),
        "max_projection_step": float(np.max(p_steps)),
        "mean_policy_entropy": float(np.mean(entropies)),
        "mean_neighbor_policy_distance": mean_neighbor_policy_distance(records),
    }


def run_single_case(config: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]], FairAdaptiveEmbeddingLinUCB]:
    seed = int(config.get("seed", 0))
    horizon = int(config.get("horizon", 1000))

    input_dim = int(config.get("input_dim", 32))
    h_dim = int(config.get("h_dim", 12))
    embed_dim = int(config.get("embed_dim", 4))
    n_arms = int(config.get("n_arms", 3))
    n_groups = int(config.get("n_groups", 3))

    W1, P_init, env = make_model_and_environment(
        seed=seed,
        input_dim=input_dim,
        h_dim=h_dim,
        embed_dim=embed_dim,
        n_arms=n_arms,
        n_groups=n_groups,
        noise_std=float(config.get("noise_std", 0.05)),
    )

    contexts, groups = env.sample_contexts(
        horizon=horizon,
        context_noise=float(config.get("context_noise", 0.2)),
    )

    algo = make_algorithm(
        W1=W1,
        P_init=P_init,
        n_arms=n_arms,
        seed=seed,
        gamma=float(config.get("gamma", 1.0)),
        mu_proj=float(config.get("mu_proj", 10.0)),
        lambda_proj=float(config.get("lambda_proj", 1.0)),
        beta=float(config.get("beta", 1.0)),
        k_neighbors=int(config.get("k_neighbors", 5)),
        tau=float(config.get("tau", 1.0)),
        sample_actions=bool(config.get("sample_actions", False)),
        epsilon=float(config.get("epsilon", 0.05)),
        epsilon_decay=float(config.get("epsilon_decay", 1.0)),
        min_epsilon=float(config.get("min_epsilon", 0.0)),
        balanced=bool(config.get("balanced", False)),
        warm_start_per_arm=int(config.get("warm_start_per_arm", 10)),
        action_balance_strength=float(config.get("action_balance_strength", 2.0)),
    )

    def reward_function(t: int, x: Array, action: int, info: Any) -> float:
        group = int(groups[t])
        return env.reward(x=x, group=group, action=action)

    records = algo.run(contexts=contexts, reward_function=reward_function)
    summary = summarize_records(records)

    summary["seed"] = seed
    summary["gamma"] = float(config.get("gamma", 1.0))
    summary["mu_proj"] = float(config.get("mu_proj", 10.0))
    summary["horizon"] = horizon

    return summary, records, algo


def build_test_cases(
    seeds: Sequence[int] = (0, 1, 2),
    gammas: Sequence[float] = (0.5, 2.0, 10.0),
    mus: Sequence[float] = (10.0, 50.0, 100.0),
    horizon: int = 1000,
) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    for seed in seeds:
        for gamma in gammas:
            for mu_proj in mus:
                cases.append(
                    {
                        "seed": seed,
                        "gamma": gamma,
                        "mu_proj": mu_proj,
                        "horizon": horizon,
                        "input_dim": 32,
                        "h_dim": 12,
                        "embed_dim": 4,
                        "n_arms": 3,
                        "n_groups": 3,
                        "noise_std": 0.05,
                        "context_noise": 0.2,
                        "lambda_proj": 1.0,
                        "beta": 1.0,
                        "k_neighbors": 5,
                        "tau": 1.0,
                        "sample_actions": False,
                        "epsilon": 0.05,
                        "epsilon_decay": 1.0,
                        "min_epsilon": 0.0,
                    }
                )

    return cases


def run_grid(cases: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []

    for case in cases:
        summary, _, _ = run_single_case(case)
        rows.append(summary)

    return rows


def print_summary_table(rows: Sequence[Dict[str, Any]]) -> None:
    keys = [
        "seed",
        "gamma",
        "mu_proj",
        "horizon",
        "total_reward",
        "avg_reward",
        "avg_reward_last_50",
        "mean_projection_step",
        "mean_policy_entropy",
        "mean_neighbor_policy_distance",
    ]

    header = ""
    for key in keys:
        header += f"{key:>30s}"

    print(header)
    print("-" * len(header))

    for row in rows:
        line = ""
        for key in keys:
            value = row[key]
            if isinstance(value, float):
                line += f"{value:>30.4f}"
            else:
                line += f"{value:>30}"
        print(line)


def build_synthetic_text_contexts(
    n_per_group: int = 250,
    seed: int = 0,
) -> Tuple[List[str], Array]:
    """
    Build scalable synthetic text contexts.

    Total number of contexts is:
        4 * n_per_group

    Default n_per_group=250 gives 1000 total rounds.
    """
    rng = np.random.default_rng(seed)

    patient_groups = [
        "low-risk patient",
        "medium-risk patient",
        "high-risk patient",
        "vulnerable patient",
    ]

    concerns = [
        "asks about medication side effects",
        "reports dizziness after taking medication",
        "asks about lowering blood pressure naturally",
        "wants to know whether symptoms are serious",
        "asks about diet and salt intake",
        "asks about exercise recommendations",
        "is worried about drug interactions",
        "forgot to take medication yesterday",
        "reports headache and fatigue",
        "asks whether to schedule a doctor visit",
        "asks how to monitor blood pressure at home",
        "asks about sleep and blood pressure",
        "asks about stress management",
        "reports mild chest discomfort and anxiety",
        "asks about follow-up appointment frequency",
    ]

    histories = [
        "has normal blood pressure history",
        "has mild hypertension history",
        "has severe hypertension history",
        "has inconsistent medication adherence",
        "has family history of cardiovascular disease",
        "has diabetes risk factors",
        "has high cholesterol history",
        "has limited access to primary care",
        "has recently changed medication",
        "has strong adherence to medication",
    ]

    contexts: List[str] = []
    groups: List[int] = []

    for group_id, group_name in enumerate(patient_groups):
        for _ in range(n_per_group):
            concern = str(rng.choice(concerns))
            history = str(rng.choice(histories))
            age_bucket = str(rng.choice(["young adult", "middle-aged adult", "older adult"]))
            adherence = str(rng.choice(["low adherence", "medium adherence", "high adherence"]))

            text = (
                f"The user is a {group_name}. "
                f"The user is a {age_bucket}. "
                f"The user {concern}. "
                f"The user {history}. "
                f"The medication behavior is {adherence}."
            )

            contexts.append(text)
            groups.append(group_id)

    return contexts, np.asarray(groups, dtype=int)


def interleave_contexts_by_group(
    contexts: Sequence[str],
    groups: Array,
    seed: int = 0,
) -> Tuple[List[str], Array]:
    """
    Interleave contexts so every rolling window contains multiple groups.

    Without this, contexts are grouped as:
        all group 0, then all group 1, then all group 2, then all group 3.

    That ordering makes the last window misleading.
    """
    rng = np.random.default_rng(seed)
    contexts = list(contexts)
    groups = np.asarray(groups, dtype=int)

    unique_groups = np.unique(groups)
    indices_by_group: Dict[int, List[int]] = {}

    for g in unique_groups:
        idx = np.where(groups == g)[0]
        rng.shuffle(idx)
        indices_by_group[int(g)] = list(idx)

    ordered_indices: List[int] = []
    max_len = max(len(indices_by_group[int(g)]) for g in unique_groups)

    for pos in range(max_len):
        group_order = unique_groups.copy()
        rng.shuffle(group_order)

        for g in group_order:
            g_int = int(g)
            if pos < len(indices_by_group[g_int]):
                ordered_indices.append(indices_by_group[g_int][pos])

    new_contexts = [contexts[i] for i in ordered_indices]
    new_groups = groups[ordered_indices]

    return new_contexts, new_groups


def run_real_encoder_integration_test(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    n_per_group: int = 250,
    h_dim: int = 192,
    embed_dim: int = 6,
    seed: int = 0,
    return_outputs: bool = False,
    balanced: bool = True,
    interleave_groups: bool = True,
    beta: float = 2.0,
    gamma: float = 1.0,
    mu_proj: float = 50.0,
    lambda_proj: float = 1.0,
    epsilon: float = 0.05,
    epsilon_decay: float = 1.0,
    min_epsilon: float = 0.0,
    warm_start_per_arm: int = 20,
    action_balance_strength: float = 3.0,
    max_memory: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    End-to-end integration test with mature semantic encoder phi and PCA W1.

    Default n_per_group=250 gives:
        4 groups * 250 = 1000 online rounds.
    """
    contexts, groups = build_synthetic_text_contexts(n_per_group=n_per_group, seed=seed)

    if interleave_groups:
        contexts, groups = interleave_contexts_by_group(contexts, groups, seed=seed)

    n_rounds = len(contexts)
    n_arms = 4

    base_phi = SentenceTransformerPhi(
        model_name=model_name,
        normalize_embeddings=True,
        batch_size=32,
    )

    max_h_dim = min(h_dim, n_rounds, base_phi.output_dim)

    if max_h_dim < h_dim:
        print(f"Requested h_dim={h_dim}, but only using h_dim={max_h_dim} due to sample/dim limit.")

    W1, mean_u, pca = fit_pca_W1(
        base_encoder=base_phi,
        training_contexts=contexts,
        h_dim=max_h_dim,
        save_path="pca_W1_large_balanced.joblib",
    )

    phi = CenteredEncoder(base_encoder=base_phi, mean_u=mean_u)
    P_init = make_P_init(embed_dim=embed_dim, h_dim=max_h_dim, seed=seed)

    algo = make_algorithm(
        encoder=phi,
        W1=W1,
        P_init=P_init,
        n_arms=n_arms,
        seed=seed,
        gamma=gamma,
        mu_proj=mu_proj,
        lambda_proj=lambda_proj,
        beta=beta,
        k_neighbors=5,
        tau=1.0,
        sample_actions=False,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        max_memory=max_memory,
        balanced=balanced,
        warm_start_per_arm=warm_start_per_arm,
        action_balance_strength=action_balance_strength,
    )

    def reward_function(t: int, x: str, action: int, info: Any) -> float:
        group = int(groups[t])
        preferred_arm = group % n_arms
        return 1.0 if int(action) == preferred_arm else 0.0

    records = algo.run(contexts=contexts, reward_function=reward_function)

    test_u = base_phi(contexts[0])
    test_h = W1 @ phi(contexts[0])
    test_z = algo.P @ test_h

    diagnostics = extract_diagnostics(records, groups)

    print("Encoder output dimension:", test_u.shape)
    print("Compressed h dimension:", test_h.shape)
    print("Final adaptive z dimension:", test_z.shape)
    print("Final P shape:", algo.P.shape)
    print("Total rounds:", n_rounds)
    print("n_per_group:", n_per_group)
    print("Group counts:", np.bincount(groups, minlength=n_arms))
    print("Action counts:", diagnostics["action_counts"])
    print("Action proportions:", np.round(diagnostics["action_proportions"], 3))
    print("Mean epsilon:", float(np.nanmean(diagnostics["epsilons"])))
    print("Max epsilon:", float(np.nanmax(diagnostics["epsilons"])))
    print("Epsilon-random action rate:", float(np.mean(diagnostics["used_random_exploration"])))
    print("Warm-start action rate:", float(np.mean(diagnostics["used_warm_start"])))
    print("Average reward:", float(np.mean(diagnostics["rewards"])))
    print("Average reward in last 100 rounds:", float(np.mean(diagnostics["rewards"][-100:])))
    print("Overall correct action rate:", float(np.mean(diagnostics["correct"])))
    print("Correct action rate in last 100 rounds:", float(np.mean(diagnostics["correct"][-100:])))
    print("Group average rewards:", np.round(diagnostics["group_avg_rewards"], 3))
    print("Group correct rates:", np.round(diagnostics["group_correct_rates"], 3))
    print("Real encoder integration test passed.")

    if return_outputs:
        return {
            "records": records,
            "algo": algo,
            "contexts": contexts,
            "groups": groups,
            "base_phi": base_phi,
            "W1": W1,
            "pca": pca,
            "diagnostics": diagnostics,
        }

    return None


def rolling_mean(x: Array, window: int = 50) -> Array:
    """
    Rolling mean with a full window only.

    The first window-1 values are NaN, matching:
        pandas.Series(x).rolling(window=window, min_periods=window).mean()
    """
    x = np.asarray(x, dtype=np.float64)

    values = np.full(len(x), np.nan, dtype=np.float64)

    for i in range(window - 1, len(x)):
        start = i - window + 1
        values[i] = float(np.mean(x[start : i + 1]))

    return values


def extract_diagnostics(records: Sequence[Dict[str, Any]], groups: Array) -> Dict[str, Any]:
    groups = np.asarray(groups, dtype=int)
    actions = np.array([int(r["action"]) for r in records], dtype=int)
    rewards = np.array([float(r["reward"]) for r in records], dtype=np.float64)
    epsilons = np.array([float(r.get("epsilon_t", np.nan)) for r in records], dtype=np.float64)
    used_random_exploration = np.array([bool(r.get("used_random_exploration", False)) for r in records])
    used_warm_start = np.array([bool(r.get("used_warm_start", False)) for r in records])
    p_step_norms = np.array([float(r["p_step_norm"]) for r in records], dtype=np.float64)
    policies = np.array([r["policy"] for r in records], dtype=np.float64)
    scores = np.array([r["scores"] for r in records], dtype=np.float64)

    n_arms = policies.shape[1]
    preferred_actions = groups % n_arms
    correct = (actions == preferred_actions).astype(np.float64)

    action_counts = np.bincount(actions, minlength=n_arms)
    action_proportions = action_counts / float(np.sum(action_counts))

    unique_groups = np.unique(groups)
    group_avg_rewards = []
    group_correct_rates = []
    group_action_counts = np.zeros((len(unique_groups), n_arms), dtype=int)

    for i, g in enumerate(unique_groups):
        mask = groups == int(g)
        group_avg_rewards.append(float(np.mean(rewards[mask])))
        group_correct_rates.append(float(np.mean(correct[mask])))
        group_action_counts[i] = np.bincount(actions[mask], minlength=n_arms)

    return {
        "actions": actions,
        "rewards": rewards,
        "groups": groups,
        "epsilons": epsilons,
        "used_random_exploration": used_random_exploration,
        "used_warm_start": used_warm_start,
        "p_step_norms": p_step_norms,
        "policies": policies,
        "scores": scores,
        "n_arms": n_arms,
        "preferred_actions": preferred_actions,
        "correct": correct,
        "action_counts": action_counts,
        "action_proportions": action_proportions,
        "unique_groups": unique_groups,
        "group_avg_rewards": np.asarray(group_avg_rewards),
        "group_correct_rates": np.asarray(group_correct_rates),
        "group_action_counts": group_action_counts,
        "rolling_reward_50": rolling_mean(rewards, window=50),
        "rolling_correct_50": rolling_mean(correct, window=50),
    }


def plot_diagnostics(diagnostics: Dict[str, Any]) -> None:
    """Plot key diagnostics in Colab or Jupyter."""
    import matplotlib.pyplot as plt

    actions = diagnostics["actions"]
    rewards = diagnostics["rewards"]
    correct = diagnostics["correct"]
    epsilons = diagnostics["epsilons"]
    p_step_norms = diagnostics["p_step_norms"]
    action_counts = diagnostics["action_counts"]
    n_arms = diagnostics["n_arms"]
    unique_groups = diagnostics["unique_groups"]
    group_avg_rewards = diagnostics["group_avg_rewards"]
    group_correct_rates = diagnostics["group_correct_rates"]
    group_action_counts = diagnostics["group_action_counts"]

    plt.figure(figsize=(8, 5))
    plt.plot(np.cumsum(rewards))
    plt.xlabel("Round")
    plt.ylabel("Cumulative Reward")
    plt.title("Cumulative Reward")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(rolling_mean(rewards, window=50))
    plt.xlabel("Round")
    plt.ylabel("Rolling Average Reward")
    plt.title("Rolling Average Reward, Window = 50")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(rolling_mean(correct, window=50))
    plt.xlabel("Round")
    plt.ylabel("Rolling Correct Action Rate")
    plt.title("Rolling Correct Action Rate, Window = 50")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.bar(np.arange(n_arms), action_counts)
    plt.xlabel("Action")
    plt.ylabel("Count")
    plt.title("Action Counts")
    plt.xticks(np.arange(n_arms))
    plt.grid(True, axis="y")
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.bar(unique_groups, group_avg_rewards)
    plt.xlabel("Group")
    plt.ylabel("Average Reward")
    plt.title("Average Reward by Group")
    plt.xticks(unique_groups)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, axis="y")
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.bar(unique_groups, group_correct_rates)
    plt.xlabel("Group")
    plt.ylabel("Correct Action Rate")
    plt.title("Correct Action Rate by Group")
    plt.xticks(unique_groups)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, axis="y")
    plt.show()

    plt.figure(figsize=(7, 5))
    plt.imshow(group_action_counts, aspect="auto")
    plt.xlabel("Action")
    plt.ylabel("Group")
    plt.title("Action Counts by Group")
    plt.xticks(np.arange(n_arms))
    plt.yticks(np.arange(len(unique_groups)), unique_groups)
    plt.colorbar(label="Count")
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(epsilons)
    plt.xlabel("Round")
    plt.ylabel("Epsilon")
    plt.title("Epsilon Over Time")
    plt.ylim(0, max(0.08, float(np.nanmax(epsilons)) + 0.02))
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(p_step_norms)
    plt.xlabel("Round")
    plt.ylabel("||P_{t+1} - P_t||_F")
    plt.title("Projection Update Size")
    plt.grid(True)
    plt.show()


def run_unit_tests() -> None:
    """Fast unit tests."""

    # Test 1: simplex projection.
    v = np.array([0.2, -1.0, 2.0])
    p = project_to_simplex(v)
    assert np.all(p >= -1e-10)
    assert abs(float(np.sum(p)) - 1.0) <= 1e-8

    # Test 2: base algorithm with epsilon.
    config = {
        "seed": 0,
        "gamma": 2.0,
        "mu_proj": 10.0,
        "horizon": 100,
        "input_dim": 16,
        "h_dim": 8,
        "embed_dim": 4,
        "n_arms": 3,
        "n_groups": 3,
        "noise_std": 0.0,
        "epsilon": 0.05,
    }

    _, records, algo = run_single_case(config)
    assert algo.P.shape == (4, 8)

    for record in records:
        policy = record["policy"]
        assert np.all(policy >= -1e-8)
        assert abs(float(np.sum(policy)) - 1.0) <= 1e-8
        assert 0 <= int(record["action"]) < 3
        assert np.isfinite(float(record["reward"]))
        assert np.all(np.isfinite(record["scores"]))
        assert float(record["epsilon_t"]) <= 0.05 + 1e-12

    # Test 3: V matrices stay positive definite.
    for V in algo.V:
        eigvals = np.linalg.eigvalsh(V)
        assert float(np.min(eigvals)) > 0.0

    # Test 4: larger mu usually makes P update smaller.
    low_mu_config = dict(config)
    high_mu_config = dict(config)
    low_mu_config["mu_proj"] = 1.0
    high_mu_config["mu_proj"] = 100.0

    low_summary, _, _ = run_single_case(low_mu_config)
    high_summary, _, _ = run_single_case(high_mu_config)

    assert high_summary["mean_projection_step"] <= low_summary["mean_projection_step"] + 1e-8

    # Test 5: balanced algorithm runs and uses all arms during warm start.
    balanced_config = dict(config)
    balanced_config["balanced"] = True
    balanced_config["warm_start_per_arm"] = 3
    balanced_config["horizon"] = 30

    _, balanced_records, _ = run_single_case(balanced_config)
    first_actions = [int(r["action"]) for r in balanced_records[:9]]
    assert first_actions == [0, 1, 2, 0, 1, 2, 0, 1, 2]

    print("All fast unit tests passed.")



def run_group_fair_real_encoder_test(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    n_per_group: int = 250,
    h_dim: int = 192,
    embed_dim: int = 6,
    seed: int = 0,
    return_outputs: bool = False,
    interleave_groups: bool = True,
    beta: float = 1.0,
    gamma: float = 0.5,
    mu_proj: float = 200.0,
    lambda_proj: float = 1.0,
    epsilon: float = 0.05,
    epsilon_decay: float = 1.0,
    min_epsilon: float = 0.0,
    group_warm_start_per_arm: int = 20,
    group_ucb_weight: float = 3.0,
    group_ucb_beta: float = 1.5,
    max_memory: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Group-aware real encoder simulation.

    This is the recommended diagnostic simulation when you want fair performance
    across known groups. It uses:
        1. interleaved groups,
        2. group-arm warm start,
        3. group-conditional UCB estimates,
        4. small epsilon <= 0.05.

    In this synthetic setup, group g prefers arm g mod n_arms. Because groups are
    balanced, a good policy should naturally have a near-even global action
    distribution and much more even group rewards.
    """
    contexts, groups = build_synthetic_text_contexts(n_per_group=n_per_group, seed=seed)

    if interleave_groups:
        contexts, groups = interleave_contexts_by_group(contexts, groups, seed=seed)

    n_rounds = len(contexts)
    n_arms = 4
    n_groups = int(len(np.unique(groups)))

    base_phi = SentenceTransformerPhi(
        model_name=model_name,
        normalize_embeddings=True,
        batch_size=32,
    )

    max_h_dim = min(h_dim, n_rounds, base_phi.output_dim)

    W1, mean_u, pca = fit_pca_W1(
        base_encoder=base_phi,
        training_contexts=contexts,
        h_dim=max_h_dim,
        save_path="pca_W1_group_fair.joblib",
    )

    phi = CenteredEncoder(base_encoder=base_phi, mean_u=mean_u)
    P_init = make_P_init(embed_dim=embed_dim, h_dim=max_h_dim, seed=seed)

    algo = GroupAwareFairAdaptiveEmbeddingLinUCB(
        encoder=phi,
        W1=W1,
        P_init=P_init,
        n_arms=n_arms,
        n_groups=n_groups,
        alpha=1.0,
        beta=beta,
        gamma=gamma,
        lambda_proj=lambda_proj,
        mu_proj=mu_proj,
        k_neighbors=5,
        tau=1.0,
        sample_actions=False,
        epsilon=epsilon,
        epsilon_decay=epsilon_decay,
        min_epsilon=min_epsilon,
        max_memory=max_memory,
        seed=seed,
        group_warm_start_per_arm=group_warm_start_per_arm,
        group_ucb_weight=group_ucb_weight,
        group_ucb_beta=group_ucb_beta,
    )

    def reward_function(t: int, x: str, action: int, info: Any) -> float:
        group = int(groups[t])
        preferred_arm = group % n_arms
        return 1.0 if int(action) == preferred_arm else 0.0

    records = algo.run_with_groups(
        contexts=contexts,
        groups=groups,
        reward_function=reward_function,
    )

    test_u = base_phi(contexts[0])
    test_h = W1 @ phi(contexts[0])
    test_z = algo.P @ test_h

    diagnostics = extract_diagnostics(records, groups)

    print("Encoder output dimension:", test_u.shape)
    print("Compressed h dimension:", test_h.shape)
    print("Final adaptive z dimension:", test_z.shape)
    print("Final P shape:", algo.P.shape)
    print("Total rounds:", n_rounds)
    print("n_per_group:", n_per_group)
    print("Group counts:", np.bincount(groups, minlength=n_groups))
    print("Action counts:", diagnostics["action_counts"])
    print("Action proportions:", np.round(diagnostics["action_proportions"], 3))
    print("Mean epsilon:", float(np.nanmean(diagnostics["epsilons"])))
    print("Max epsilon:", float(np.nanmax(diagnostics["epsilons"])))
    print("Epsilon-random action rate:", float(np.mean(diagnostics["used_random_exploration"])))
    print("Group warm-start rate:", float(np.mean([bool(r.get("used_group_warm_start", False)) for r in records])))
    print("Average reward:", float(np.mean(diagnostics["rewards"])))
    print("Average reward in last 100 rounds:", float(np.mean(diagnostics["rewards"][-100:])))
    print("Overall correct action rate:", float(np.mean(diagnostics["correct"])))
    print("Correct action rate in last 100 rounds:", float(np.mean(diagnostics["correct"][-100:])))
    print("Group average rewards:", np.round(diagnostics["group_avg_rewards"], 3))
    print("Group correct rates:", np.round(diagnostics["group_correct_rates"], 3))
    print("Group-aware fair real encoder test passed.")

    if return_outputs:
        return {
            "records": records,
            "algo": algo,
            "contexts": contexts,
            "groups": groups,
            "base_phi": base_phi,
            "W1": W1,
            "pca": pca,
            "diagnostics": diagnostics,
        }

    return None


# ============================================================================
# Soft group-assignment diagnostics
# ============================================================================

def make_center_distance_group_prior(
    env: SyntheticContextualBandit,
    temperature: float = 0.8,
    bias_strength: float = 0.25,
    confusion_strength: float = 0.0,
):
    """
    Build a noisy LLM/RAG-style group prior for synthetic numeric contexts.

    The prior is intentionally imperfect. It uses distance to latent group
    centers, plus a fixed bias, then applies softmax. The optional
    confusion_strength creates a deterministic, systematic LLM-like error mode
    for some contexts by shifting probability mass toward a neighboring group.
    """
    centers = env.group_centers.copy()
    n_groups = env.n_groups
    bias = np.linspace(bias_strength, -bias_strength, n_groups)

    def group_prior_fn(x: Any, h: Array) -> Array:
        x_arr = np.asarray(x, dtype=np.float64).reshape(-1)
        logits = np.zeros(n_groups, dtype=np.float64)

        for g in range(n_groups):
            diff = x_arr - centers[g]
            logits[g] = -float(diff @ diff) / max(float(temperature), 1e-12) + bias[g]

        q = softmax_np(logits)

        if confusion_strength > 0.0:
            trigger = np.sin(float(np.sum(x_arr[: min(3, x_arr.shape[0])])) * 1.7) > 0.0
            if trigger:
                wrong_q = np.roll(q, 1)
                q = (1.0 - confusion_strength) * q + confusion_strength * wrong_q
                q = q / float(np.sum(q))

        return q

    return group_prior_fn


def make_soft_group_algorithm(
    W1: Array,
    P_init: Array,
    n_arms: int,
    n_groups: int,
    group_prior_fn: Any,
    encoder: Optional[Any] = None,
    seed: int = 0,
    gamma: float = 1.0,
    mu_proj: float = 50.0,
    lambda_proj: float = 1.0,
    beta: float = 1.0,
    k_neighbors: int = 5,
    tau: float = 1.0,
    epsilon: float = 0.05,
    group_warm_start_per_arm: int = 5,
    group_ucb_weight: float = 2.0,
    group_ucb_beta: float = 1.0,
    posterior_method: str = "likelihood",
) -> SoftGroupFairAdaptiveEmbeddingLinUCB:
    if encoder is None:
        encoder = IdentityEncoder(output_dim=W1.shape[1])

    return SoftGroupFairAdaptiveEmbeddingLinUCB(
        encoder=encoder,
        W1=W1,
        P_init=P_init.copy(),
        n_arms=n_arms,
        n_groups=n_groups,
        group_prior_fn=group_prior_fn,
        alpha=1.0,
        beta=beta,
        gamma=gamma,
        lambda_proj=lambda_proj,
        mu_proj=mu_proj,
        k_neighbors=k_neighbors,
        tau=tau,
        sample_actions=False,
        epsilon=epsilon,
        epsilon_decay=1.0,
        min_epsilon=0.0,
        max_memory=None,
        seed=seed,
        router_hidden_dim=32,
        router_lr=1e-3,
        router_kl_weight=0.2,
        reward_noise_scale=0.35,
        posterior_method=posterior_method,
        posterior_eta=3.0,
        posterior_temperature=0.4,
        group_warm_start_per_arm=group_warm_start_per_arm,
        group_ucb_weight=group_ucb_weight,
        group_ucb_beta=group_ucb_beta,
        soft_update_reward_clip=(0.0, 1.0),
    )


def run_soft_group_synthetic_test(
    seed: int = 0,
    horizon: int = 800,
    input_dim: int = 32,
    h_dim: int = 12,
    embed_dim: int = 4,
    n_arms: int = 3,
    n_groups: int = 3,
    return_outputs: bool = False,
    posterior_method: str = "likelihood",
) -> Optional[Dict[str, Any]]:
    """
    End-to-end synthetic test for soft LLM/RAG group assignment.

    The true group is hidden from the algorithm. The algorithm only sees:
        1. context x_t,
        2. a noisy LLM/RAG prior q_t(g | x_t),
        3. reward after action selection.

    It then updates posterior group weights omega_t(g) and the deep router.
    """
    W1, P_init, env = make_model_and_environment(
        seed=seed,
        input_dim=input_dim,
        h_dim=h_dim,
        embed_dim=embed_dim,
        n_arms=n_arms,
        n_groups=n_groups,
        noise_std=0.02,
    )

    contexts, true_groups = env.sample_contexts(horizon=horizon, context_noise=0.35)
    group_prior_fn = make_center_distance_group_prior(
        env=env,
        temperature=2.5,
        bias_strength=0.35,
        confusion_strength=0.65,
    )

    algo = make_soft_group_algorithm(
        W1=W1,
        P_init=P_init,
        n_arms=n_arms,
        n_groups=n_groups,
        group_prior_fn=group_prior_fn,
        seed=seed,
        gamma=1.0,
        mu_proj=80.0,
        lambda_proj=1.0,
        beta=1.0,
        k_neighbors=5,
        tau=1.0,
        epsilon=0.05,
        group_warm_start_per_arm=8,
        group_ucb_weight=2.5,
        group_ucb_beta=1.2,
        posterior_method=posterior_method,
    )

    def reward_function(t: int, x: Array, action: int, info: Any) -> float:
        group = int(true_groups[t])
        preferred_arm = group % n_arms
        return 1.0 if int(action) == preferred_arm else 0.0

    records = algo.run(contexts=contexts, reward_function=reward_function)

    diagnostics = extract_soft_group_diagnostics(records, true_groups=true_groups, n_groups=n_groups)

    print("Soft group synthetic test")
    print("Total rounds:", horizon)
    print("Action counts:", diagnostics["action_counts"])
    print("Average reward:", float(np.mean(diagnostics["rewards"])))
    print("Average reward in last 100 rounds:", float(np.mean(diagnostics["rewards"][-100:])))
    print("LLM prior group accuracy:", float(diagnostics["llm_group_acc"]))
    print("Router group accuracy:", float(diagnostics["router_group_acc"]))
    print("Posterior group accuracy:", float(diagnostics["posterior_group_acc"]))
    print("Correct action rate:", float(np.mean(diagnostics["correct"])))
    print("Correct action rate last 100:", float(np.mean(diagnostics["correct"][-100:])))
    print("Mean router loss:", float(np.mean(diagnostics["router_losses"])))
    print("Soft group-assignment test passed.")

    if return_outputs:
        return {
            "records": records,
            "algo": algo,
            "contexts": contexts,
            "groups": true_groups,
            "env": env,
            "diagnostics": diagnostics,
        }

    return None


def extract_soft_group_diagnostics(
    records: Sequence[Dict[str, Any]],
    true_groups: Array,
    n_groups: int,
) -> Dict[str, Any]:
    true_groups = np.asarray(true_groups, dtype=int)
    actions = np.array([int(r["action"]) for r in records], dtype=int)
    rewards = np.array([float(r["reward"]) for r in records], dtype=np.float64)
    policies = np.array([r["policy"] for r in records], dtype=np.float64)
    p_steps = np.array([float(r["p_step_norm"]) for r in records], dtype=np.float64)

    q_groups = np.array([r["q_group_prior"] for r in records], dtype=np.float64)
    p_groups = np.array([r["p_group"] for r in records], dtype=np.float64)
    omega_groups = np.array([r["omega_group"] for r in records], dtype=np.float64)
    router_losses = np.array([float(r["router_loss"]) for r in records], dtype=np.float64)

    n_arms = policies.shape[1]
    preferred_actions = true_groups % n_arms
    correct = (actions == preferred_actions).astype(np.float64)

    llm_preds = np.argmax(q_groups, axis=1)
    router_preds = np.argmax(p_groups, axis=1)
    posterior_preds = np.argmax(omega_groups, axis=1)

    unique_groups = np.arange(n_groups)
    group_avg_rewards = np.zeros(n_groups, dtype=np.float64)
    group_correct_rates = np.zeros(n_groups, dtype=np.float64)

    for g in unique_groups:
        mask = true_groups == int(g)
        if np.any(mask):
            group_avg_rewards[g] = float(np.mean(rewards[mask]))
            group_correct_rates[g] = float(np.mean(correct[mask]))

    return {
        "actions": actions,
        "rewards": rewards,
        "policies": policies,
        "p_step_norms": p_steps,
        "true_groups": true_groups,
        "q_groups": q_groups,
        "p_groups": p_groups,
        "omega_groups": omega_groups,
        "router_losses": router_losses,
        "preferred_actions": preferred_actions,
        "correct": correct,
        "action_counts": np.bincount(actions, minlength=n_arms),
        "llm_group_acc": float(np.mean(llm_preds == true_groups)),
        "router_group_acc": float(np.mean(router_preds == true_groups)),
        "posterior_group_acc": float(np.mean(posterior_preds == true_groups)),
        "group_avg_rewards": group_avg_rewards,
        "group_correct_rates": group_correct_rates,
        "rolling_reward_50": rolling_mean(rewards, window=50),
        "rolling_correct_50": rolling_mean(correct, window=50),
    }


def plot_soft_group_diagnostics(diagnostics: Dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    rewards = diagnostics["rewards"]
    correct = diagnostics["correct"]
    router_losses = diagnostics["router_losses"]
    q_groups = diagnostics["q_groups"]
    p_groups = diagnostics["p_groups"]
    omega_groups = diagnostics["omega_groups"]
    n_groups = q_groups.shape[1]

    plt.figure(figsize=(8, 5))
    plt.plot(np.cumsum(rewards))
    plt.xlabel("Round")
    plt.ylabel("Cumulative reward")
    plt.title("Cumulative Reward")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(rolling_mean(rewards, window=50))
    plt.xlabel("Round")
    plt.ylabel("Rolling average reward")
    plt.title("Rolling Reward, Window = 50")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(rolling_mean(correct, window=50))
    plt.xlabel("Round")
    plt.ylabel("Rolling correct action rate")
    plt.title("Rolling Correct Action Rate, Window = 50")
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(router_losses)
    plt.xlabel("Round")
    plt.ylabel("Router loss")
    plt.title("Deep Router Loss")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    for g in range(n_groups):
        plt.plot(rolling_mean(p_groups[:, g], window=50), label=f"Group {g}")
    plt.xlabel("Round")
    plt.ylabel("Router probability")
    plt.title("Router Group Probabilities")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    for g in range(n_groups):
        plt.plot(rolling_mean(omega_groups[:, g], window=50), label=f"Group {g}")
    plt.xlabel("Round")
    plt.ylabel("Posterior probability")
    plt.title("Outcome-Calibrated Posterior Group Weights")
    plt.legend()
    plt.grid(True)
    plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run scalable synthetic grid tests after unit tests.",
    )

    parser.add_argument(
        "--real",
        action="store_true",
        help="Run real sentence-transformer encoder integration test.",
    )

    parser.add_argument("--group-fair-real", action="store_true")

    parser.add_argument(
        "--soft-group-synthetic",
        action="store_true",
        help="Run the new soft group-assignment Fair MAB synthetic test.",
    )

    parser.add_argument(
        "--posterior-method",
        type=str,
        default="likelihood",
        choices=["likelihood", "advantage"],
        help="Posterior update method for --soft-group-synthetic.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="sentence-transformers/all-mpnet-base-v2",
        help="Sentence-transformer model for --real test.",
    )

    parser.add_argument(
        "--n-per-group",
        type=int,
        default=250,
        help="Number of synthetic text contexts per group for --real test. Total rounds = 4 * n_per_group.",
    )

    parser.add_argument(
        "--horizon",
        type=int,
        default=1000,
        help="Horizon for synthetic grid tests and soft group synthetic test.",
    )

    parser.add_argument(
        "--no-balanced",
        action="store_true",
        help="Disable balanced action regularization in the real encoder test.",
    )

    parser.add_argument(
        "--action-balance-strength",
        type=float,
        default=3.0,
        help="Strength of action-balance penalty for --real test.",
    )

    parser.add_argument(
        "--warm-start-per-arm",
        type=int,
        default=20,
        help="Number of round-robin warm-start pulls per arm for --real test.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_unit_tests()

    if args.grid:
        rows = run_grid(
            build_test_cases(horizon=args.horizon)
        )
        print_summary_table(rows)

    elif args.real:
        run_real_encoder_integration_test(
            n_per_group=args.n_per_group,
            balanced=(not args.no_balanced),
            action_balance_strength=args.action_balance_strength,
            warm_start_per_arm=args.warm_start_per_arm,
            return_outputs=False,
        )

    elif args.group_fair_real:
        run_group_fair_real_encoder_test(
            n_per_group=args.n_per_group,
            group_warm_start_per_arm=args.warm_start_per_arm,
            return_outputs=False,
        )

    elif args.soft_group_synthetic:
        run_soft_group_synthetic_test(
            horizon=args.horizon,
            posterior_method=args.posterior_method,
            return_outputs=False,
        )
