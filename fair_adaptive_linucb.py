"""
Fair Adaptive Embedding LinUCB.

This file contains the online bandit algorithm.

Pipeline:
    raw context x_t
        -> frozen semantic encoder phi(x_t) = u_t
        -> fixed compression h_t = W1 u_t
        -> adaptive projection z_t = P_t h_t
        -> LinUCB scores
        -> fairness-smoothed policy
        -> reward observation
        -> LinUCB update + light P_t update

This version includes:
    1. random tie-breaking,
    2. small epsilon-greedy exploration,
    3. an optional balanced variant to avoid action collapse in simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


@dataclass
class StepInfo:
    """Cached values produced when choosing an action."""

    u: Array
    h: Array
    z: Array
    scores: Array
    policy: Array
    neighbor_indices: List[int]
    neighbor_weights: Array

    # Optional diagnostics.
    target_policy: Optional[Array] = None
    behavior_policy: Optional[Array] = None
    raw_scores: Optional[Array] = None
    balanced_scores: Optional[Array] = None
    balance_penalty: Optional[Array] = None
    empirical_action_freq: Optional[Array] = None
    epsilon_t: float = 0.0
    used_random_exploration: bool = False
    used_warm_start: bool = False


def project_to_simplex(v: Array) -> Array:
    """
    Project vector v onto the probability simplex:

        Delta_K = {p in R^K : p_i >= 0, sum_i p_i = 1}.
    """
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    n = v.shape[0]

    if n == 0:
        raise ValueError("Cannot project an empty vector onto the simplex.")

    if not np.all(np.isfinite(v)):
        raise ValueError("Input vector contains NaN or infinity.")

    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)

    theta = 0.0
    found = False

    for i in range(n):
        candidate = (cssv[i] - 1.0) / float(i + 1)
        if u[i] - candidate > 0:
            theta = candidate
            found = True

    if not found:
        return np.ones(n, dtype=np.float64) / n

    w = np.maximum(v - theta, 0.0)
    total = float(np.sum(w))

    if total <= 0.0:
        return np.ones(n, dtype=np.float64) / n

    return w / total


def one_hot(index: int, size: int) -> Array:
    """Return a one-hot vector."""
    vec = np.zeros(size, dtype=np.float64)
    vec[int(index)] = 1.0
    return vec


def safe_solve(A: Array, B: Array, jitter: float = 1e-8) -> Array:
    """
    Solve A X = B with a small diagonal jitter fallback.

    This is safer than explicitly computing A^{-1}.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    try:
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        A_jittered = A + jitter * np.eye(A.shape[0], dtype=np.float64)
        return np.linalg.solve(A_jittered, B)


class FairAdaptiveEmbeddingLinUCB:
    """
    Fair Adaptive Embedding LinUCB.

    Main embedding pipeline:
        u_t = phi(x_t)
        h_t = W1 u_t
        z_t = P_t h_t

    Main LinUCB update for arm a:
        V_a <- V_a + z_t z_t^T
        b_a <- b_a + r_t z_t
        theta_hat_a = V_a^{-1} b_a

    Epsilon is intentionally small by default because LinUCB already explores
    through the UCB bonus beta.
    """

    def __init__(
        self,
        encoder: Callable[[Any], Array],
        W1: Array,
        P_init: Array,
        n_arms: int,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        lambda_proj: float = 1.0,
        mu_proj: float = 10.0,
        k_neighbors: int = 5,
        tau: float = 1.0,
        sample_actions: bool = False,
        epsilon: float = 0.05,
        epsilon_decay: float = 1.0,
        min_epsilon: float = 0.0,
        max_memory: Optional[int] = None,
        seed: int = 0,
    ) -> None:
        self.encoder = encoder

        self.W1 = np.asarray(W1, dtype=np.float64)
        self.P = np.asarray(P_init, dtype=np.float64)

        self.n_arms = int(n_arms)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.lambda_proj = float(lambda_proj)
        self.mu_proj = float(mu_proj)
        self.k_neighbors = int(k_neighbors)
        self.tau = float(tau)
        self.sample_actions = bool(sample_actions)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.max_memory = max_memory

        self.rng = np.random.default_rng(seed)

        if self.W1.ndim != 2:
            raise ValueError("W1 must be a 2D matrix.")

        if self.P.ndim != 2:
            raise ValueError("P_init must be a 2D matrix.")

        self.h_dim = self.W1.shape[0]
        self.input_dim = self.W1.shape[1]
        self.embed_dim = self.P.shape[0]

        if self.P.shape[1] != self.h_dim:
            raise ValueError(
                "P_init must have shape (embed_dim, h_dim), where h_dim = W1.shape[0]."
            )

        if self.n_arms <= 0:
            raise ValueError("n_arms must be positive.")

        if self.alpha <= 0:
            raise ValueError("alpha must be positive.")

        if self.mu_proj <= 0:
            raise ValueError("mu_proj must be positive.")

        if self.tau <= 0:
            raise ValueError("tau must be positive.")

        if self.epsilon < 0.0 or self.epsilon > 1.0:
            raise ValueError("epsilon must be between 0 and 1.")

        if self.min_epsilon < 0.0 or self.min_epsilon > 1.0:
            raise ValueError("min_epsilon must be between 0 and 1.")

        if self.epsilon_decay <= 0.0 or self.epsilon_decay > 1.0:
            raise ValueError("epsilon_decay must be in the interval (0, 1].")

        self.V: List[Array] = []
        self.b: List[Array] = []

        for _ in range(self.n_arms):
            self.V.append(self.alpha * np.eye(self.embed_dim, dtype=np.float64))
            self.b.append(np.zeros(self.embed_dim, dtype=np.float64))

        self.memory: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.t = 0

    def encode_context(self, x: Any) -> Tuple[Array, Array, Array]:
        """
        Compute:
            u_t = phi(x_t)
            h_t = W1 u_t
            z_t = P_t h_t
        """
        u = np.asarray(self.encoder(x), dtype=np.float64).reshape(-1)

        if u.shape[0] != self.input_dim:
            raise ValueError(
                f"Encoder output dimension is {u.shape[0]}, but W1 expects {self.input_dim}."
            )

        h = self.W1 @ u
        z = self.P @ h

        return u, h, z

    def get_theta(self, arm: int) -> Array:
        """Return theta_hat_a = V_a^{-1} b_a."""
        arm = int(arm)
        return safe_solve(self.V[arm], self.b[arm])

    def compute_ucb_scores(self, z: Array) -> Array:
        """
        Compute LinUCB scores for all arms:
            U_a = z^T theta_hat_a + beta sqrt(z^T V_a^{-1} z).
        """
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        scores = np.zeros(self.n_arms, dtype=np.float64)

        for arm in range(self.n_arms):
            theta = self.get_theta(arm)
            exploit = float(z @ theta)

            V_inv_z = safe_solve(self.V[arm], z)
            variance = float(z @ V_inv_z)
            variance = max(variance, 0.0)

            explore = self.beta * np.sqrt(variance)
            scores[arm] = exploit + explore

        return scores

    def find_neighbors(self, h: Array) -> Tuple[List[int], Array]:
        """
        Find nearest historical contexts in h-space.

        The weight is:
            w_tj = exp(-||h_t - h_j||^2 / tau^2).
        """
        h = np.asarray(h, dtype=np.float64).reshape(-1)

        if len(self.memory) == 0 or self.k_neighbors <= 0:
            return [], np.array([], dtype=np.float64)

        distances: List[Tuple[float, int]] = []

        for i, item in enumerate(self.memory):
            diff = h - item["h"]
            dist_sq = float(diff @ diff)
            distances.append((dist_sq, i))

        distances.sort(key=lambda pair: pair[0])
        n_keep = min(self.k_neighbors, len(distances))
        chosen = distances[:n_keep]

        tau_sq = max(self.tau * self.tau, 1e-12)

        neighbor_indices: List[int] = []
        weights: List[float] = []

        for dist_sq, idx in chosen:
            weight = float(np.exp(-dist_sq / tau_sq))
            neighbor_indices.append(idx)
            weights.append(weight)

        return neighbor_indices, np.asarray(weights, dtype=np.float64)

    def current_epsilon(self) -> float:
        """Return epsilon_t after multiplicative decay."""
        eps = self.epsilon * (self.epsilon_decay ** self.t)
        eps = max(self.min_epsilon, eps)
        eps = min(max(eps, 0.0), 1.0)
        return float(eps)

    def random_argmax(self, values: Array) -> int:
        """Argmax with random tie-breaking."""
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        max_value = float(np.max(values))
        candidates = np.where(np.isclose(values, max_value))[0]
        return int(self.rng.choice(candidates))

    def fair_policy_from_scores(
        self,
        scores: Array,
        neighbor_indices: Sequence[int],
        weights: Array,
    ) -> Array:
        """
        Compute fairness-smoothed policy.

        Objective:
            max_pi  pi^T scores - gamma sum_j w_j ||pi - pi_j||_2^2
            s.t.    pi in probability simplex.
        """
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)

        if scores.shape[0] != self.n_arms:
            raise ValueError("scores must have length n_arms.")

        if self.gamma <= 0 or len(neighbor_indices) == 0:
            return one_hot(self.random_argmax(scores), self.n_arms)

        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        weight_sum = float(np.sum(weights))

        if weight_sum <= 1e-12:
            return one_hot(self.random_argmax(scores), self.n_arms)

        p_bar = np.zeros(self.n_arms, dtype=np.float64)

        for idx, weight in zip(neighbor_indices, weights):
            p_bar += float(weight) * self.memory[int(idx)]["policy"]

        p_bar = p_bar / weight_sum

        centered_scores = scores - float(np.mean(scores))
        raw_policy = p_bar + centered_scores / (2.0 * self.gamma * weight_sum)

        return project_to_simplex(raw_policy)

    def choose_action(self, x: Any) -> Tuple[int, StepInfo]:
        """Choose an action and return cached information for update."""
        u, h, z = self.encode_context(x)
        scores = self.compute_ucb_scores(z)
        neighbor_indices, weights = self.find_neighbors(h)

        target_policy = self.fair_policy_from_scores(
            scores=scores,
            neighbor_indices=neighbor_indices,
            weights=weights,
        )

        epsilon_t = self.current_epsilon()
        uniform_policy = np.ones(self.n_arms, dtype=np.float64) / self.n_arms
        behavior_policy = (1.0 - epsilon_t) * target_policy + epsilon_t * uniform_policy
        behavior_policy = behavior_policy / float(np.sum(behavior_policy))

        used_random_exploration = False

        if self.rng.random() < epsilon_t:
            action = int(self.rng.integers(low=0, high=self.n_arms))
            used_random_exploration = True
        else:
            if self.sample_actions:
                action = int(self.rng.choice(self.n_arms, p=target_policy))
            else:
                action = self.random_argmax(target_policy)

        info = StepInfo(
            u=u,
            h=h,
            z=z,
            scores=scores,
            policy=behavior_policy,
            target_policy=target_policy,
            behavior_policy=behavior_policy,
            raw_scores=scores,
            balanced_scores=scores,
            epsilon_t=epsilon_t,
            used_random_exploration=used_random_exploration,
            used_warm_start=False,
            neighbor_indices=list(neighbor_indices),
            neighbor_weights=weights,
        )

        return action, info

    def build_smoothness_matrix(
        self,
        h: Array,
        neighbor_indices: Sequence[int],
        weights: Array,
    ) -> Array:
        """
        Build:
            C_t = sum_j w_tj (h_t - h_j)(h_t - h_j)^T.
        """
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)

        C = np.zeros((self.h_dim, self.h_dim), dtype=np.float64)

        for idx, weight in zip(neighbor_indices, weights):
            h_j = self.memory[int(idx)]["h"]
            diff = h - h_j
            C += float(weight) * np.outer(diff, diff)

        return C

    def projection_update(self, h: Array, theta: Array, reward: float, C: Array) -> Array:
        """
        Closed-form light update for P.

        Objective:
            min_P (r - theta^T P h)^2
                  + lambda_proj * tr(P C P^T)
                  + mu_proj * ||P - P_t||_F^2.

        First-order condition:
            P A + theta theta^T P h h^T = B,

        where:
            A = lambda_proj * C + mu_proj * I,
            B = r theta h^T + mu_proj * P_t.
        """
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        C = np.asarray(C, dtype=np.float64)
        reward = float(reward)

        if h.shape[0] != self.h_dim:
            raise ValueError("h has wrong dimension.")

        if theta.shape[0] != self.embed_dim:
            raise ValueError("theta has wrong dimension.")

        A = self.lambda_proj * C + self.mu_proj * np.eye(self.h_dim, dtype=np.float64)
        B = reward * np.outer(theta, h) + self.mu_proj * self.P

        # X = B A^{-1}; computed by solving A X^T = B^T.
        X = safe_solve(A, B.T).T

        # v = A^{-1} h.
        v = safe_solve(A, h)

        # c = h^T A^{-1} h.
        c = float(h @ v)

        # g = B A^{-1} h.
        g = B @ v

        theta_norm_sq = float(theta @ theta)
        denom = 1.0 + c * theta_norm_sq

        if abs(denom) <= 1e-12:
            denom += 1e-8

        # y = (I + c theta theta^T)^{-1} g via Sherman-Morrison.
        theta_dot_g = float(theta @ g)
        y = g - (c * theta * theta_dot_g) / denom

        theta_dot_y = float(theta @ y)

        # P = X - theta theta^T y v^T.
        correction = np.outer(theta * theta_dot_y, v)
        P_next = X - correction

        return P_next

    def update(self, action: int, reward: float, info: StepInfo) -> Dict[str, Any]:
        """Update selected arm and adaptive projection P."""
        action = int(action)
        reward = float(reward)

        if action < 0 or action >= self.n_arms:
            raise ValueError("action is out of range.")

        old_P = self.P.copy()

        # 1. LinUCB update for selected arm.
        self.V[action] += np.outer(info.z, info.z)
        self.b[action] += reward * info.z

        theta = self.get_theta(action)

        # 2. Light adaptive projection update.
        C = self.build_smoothness_matrix(
            h=info.h,
            neighbor_indices=info.neighbor_indices,
            weights=info.neighbor_weights,
        )

        self.P = self.projection_update(
            h=info.h,
            theta=theta,
            reward=reward,
            C=C,
        )

        p_step_norm = float(np.linalg.norm(self.P - old_P, ord="fro"))

        record: Dict[str, Any] = {
            "t": self.t,
            "h": info.h.copy(),
            "z": info.z.copy(),
            "action": action,
            "reward": reward,
            "policy": info.policy.copy(),
            "target_policy": None if info.target_policy is None else info.target_policy.copy(),
            "behavior_policy": None if info.behavior_policy is None else info.behavior_policy.copy(),
            "scores": info.scores.copy(),
            "raw_scores": None if info.raw_scores is None else info.raw_scores.copy(),
            "balanced_scores": None if info.balanced_scores is None else info.balanced_scores.copy(),
            "balance_penalty": None if info.balance_penalty is None else info.balance_penalty.copy(),
            "empirical_action_freq": None if info.empirical_action_freq is None else info.empirical_action_freq.copy(),
            "epsilon_t": float(info.epsilon_t),
            "used_random_exploration": bool(info.used_random_exploration),
            "explored": bool(info.used_random_exploration),
            "used_warm_start": bool(info.used_warm_start),
            "p_step_norm": p_step_norm,
            "neighbor_count": len(info.neighbor_indices),
        }

        self.memory.append(record)
        self.history.append(record)

        if self.max_memory is not None:
            while len(self.memory) > self.max_memory:
                self.memory.pop(0)

        self.t += 1

        return record

    def step(self, x: Any, reward_function: Callable[[int, Any, int, StepInfo], float]) -> Dict[str, Any]:
        """
        Run one online step.

        reward_function should have signature:
            reward = reward_function(t, x, action, info)
        """
        action, info = self.choose_action(x)
        reward = reward_function(self.t, x, action, info)
        return self.update(action=action, reward=reward, info=info)

    def run(
        self,
        contexts: Sequence[Any],
        reward_function: Callable[[int, Any, int, StepInfo], float],
    ) -> List[Dict[str, Any]]:
        """Run the algorithm over many contexts."""
        records: List[Dict[str, Any]] = []

        for x in contexts:
            record = self.step(x=x, reward_function=reward_function)
            records.append(record)

        return records

    def get_action_counts(self) -> Array:
        """Return how often each arm has been selected."""
        counts = np.zeros(self.n_arms, dtype=int)

        for record in self.history:
            counts[int(record["action"])] += 1

        return counts


class BalancedFairAdaptiveEmbeddingLinUCB(FairAdaptiveEmbeddingLinUCB):
    """
    Balanced version for simulation/debugging.

    It adds:
        1. round-robin warm start so every arm receives early observations,
        2. an action-balance penalty that discourages collapse to one arm.

    The balance penalty is mainly a simulation diagnostic tool. In a paper,
    you can describe it as a mild exposure regularizer or use it only to test
    whether the method can learn under balanced online coverage.
    """

    def __init__(
        self,
        *args: Any,
        warm_start_per_arm: int = 10,
        action_balance_strength: float = 2.0,
        target_action_dist: Optional[Array] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.warm_start_per_arm = int(warm_start_per_arm)
        self.action_balance_strength = float(action_balance_strength)

        if self.warm_start_per_arm < 0:
            raise ValueError("warm_start_per_arm must be nonnegative.")

        if self.action_balance_strength < 0:
            raise ValueError("action_balance_strength must be nonnegative.")

        if target_action_dist is None:
            self.target_action_dist = np.ones(self.n_arms, dtype=np.float64) / self.n_arms
        else:
            target_action_dist = np.asarray(target_action_dist, dtype=np.float64).reshape(-1)
            if target_action_dist.shape[0] != self.n_arms:
                raise ValueError("target_action_dist must have length n_arms.")
            if np.any(target_action_dist < 0) or float(np.sum(target_action_dist)) <= 0:
                raise ValueError("target_action_dist must be nonnegative with positive sum.")
            self.target_action_dist = target_action_dist / float(np.sum(target_action_dist))

        self.balanced_action_counts = np.zeros(self.n_arms, dtype=int)

    def compute_action_balance_penalty(self) -> Tuple[Array, Array]:
        """
        Penalize arms that are currently over-represented.

        empirical_freq[a] > target_action_dist[a] gives a positive penalty.
        empirical_freq[a] < target_action_dist[a] gives a negative penalty,
        which mildly encourages under-used arms.
        """
        smoothed_counts = self.balanced_action_counts.astype(np.float64) + 1.0
        smoothed_total = float(np.sum(smoothed_counts))
        empirical_freq = smoothed_counts / smoothed_total

        penalty = self.action_balance_strength * (empirical_freq - self.target_action_dist)

        return penalty, empirical_freq

    def choose_action(self, x: Any) -> Tuple[int, StepInfo]:
        """Choose action with warm start, balanced scores, and small epsilon."""
        u, h, z = self.encode_context(x)

        raw_scores = self.compute_ucb_scores(z)
        balance_penalty, empirical_action_freq = self.compute_action_balance_penalty()
        balanced_scores = raw_scores - balance_penalty

        neighbor_indices, weights = self.find_neighbors(h)

        target_policy = self.fair_policy_from_scores(
            scores=balanced_scores,
            neighbor_indices=neighbor_indices,
            weights=weights,
        )

        epsilon_t = self.current_epsilon()
        uniform_policy = np.ones(self.n_arms, dtype=np.float64) / self.n_arms
        behavior_policy = (1.0 - epsilon_t) * target_policy + epsilon_t * uniform_policy
        behavior_policy = behavior_policy / float(np.sum(behavior_policy))

        used_warm_start = False
        used_random_exploration = False

        warm_start_rounds = self.warm_start_per_arm * self.n_arms

        if self.t < warm_start_rounds:
            action = self.t % self.n_arms
            used_warm_start = True
        elif self.rng.random() < epsilon_t:
            action = int(self.rng.integers(low=0, high=self.n_arms))
            used_random_exploration = True
        else:
            if self.sample_actions:
                action = int(self.rng.choice(self.n_arms, p=target_policy))
            else:
                action = self.random_argmax(target_policy)

        info = StepInfo(
            u=u,
            h=h,
            z=z,
            scores=balanced_scores,
            policy=behavior_policy,
            target_policy=target_policy,
            behavior_policy=behavior_policy,
            raw_scores=raw_scores,
            balanced_scores=balanced_scores,
            balance_penalty=balance_penalty,
            empirical_action_freq=empirical_action_freq,
            epsilon_t=epsilon_t,
            used_random_exploration=used_random_exploration,
            used_warm_start=used_warm_start,
            neighbor_indices=list(neighbor_indices),
            neighbor_weights=weights,
        )

        return int(action), info

    def update(self, action: int, reward: float, info: StepInfo) -> Dict[str, Any]:
        """Update base algorithm and then balanced action counts."""
        record = super().update(action=action, reward=reward, info=info)

        self.balanced_action_counts[int(action)] += 1
        record["balanced_action_counts_after"] = self.balanced_action_counts.copy()

        return record



class GroupAwareFairAdaptiveEmbeddingLinUCB(FairAdaptiveEmbeddingLinUCB):
    """
    Group-aware diagnostic version for fairness simulations.

    This class is useful when the simulation has known groups. It fixes a common
    failure mode of contextual bandits: if one group-action pair gets lucky early,
    the algorithm may keep exploiting it and never collect enough data for other
    groups.

    Main additions:
        1. group-arm warm start: for each group, try every arm a minimum number
           of times;
        2. group-conditional UCB: maintain empirical reward estimates for each
           (group, arm) pair and add a group-specific UCB score;
        3. optional low-performing-group exploration bonus.

    In real applications, group_id can be a protected group, risk stratum, or a
    cluster id obtained from the semantic embedding h_t.
    """

    def __init__(
        self,
        *args: Any,
        n_groups: int,
        group_warm_start_per_arm: int = 10,
        group_ucb_weight: float = 2.0,
        group_ucb_beta: float = 1.0,
        low_group_bonus_weight: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.n_groups = int(n_groups)
        self.group_warm_start_per_arm = int(group_warm_start_per_arm)
        self.group_ucb_weight = float(group_ucb_weight)
        self.group_ucb_beta = float(group_ucb_beta)
        self.low_group_bonus_weight = float(low_group_bonus_weight)

        if self.n_groups <= 0:
            raise ValueError("n_groups must be positive.")
        if self.group_warm_start_per_arm < 0:
            raise ValueError("group_warm_start_per_arm must be nonnegative.")
        if self.group_ucb_weight < 0:
            raise ValueError("group_ucb_weight must be nonnegative.")
        if self.group_ucb_beta < 0:
            raise ValueError("group_ucb_beta must be nonnegative.")

        self.group_arm_counts = np.zeros((self.n_groups, self.n_arms), dtype=int)
        self.group_arm_reward_sums = np.zeros((self.n_groups, self.n_arms), dtype=np.float64)
        self.group_counts = np.zeros(self.n_groups, dtype=int)
        self.group_reward_sums = np.zeros(self.n_groups, dtype=np.float64)

    def _validate_group_id(self, group_id: int) -> int:
        group_id = int(group_id)
        if group_id < 0 or group_id >= self.n_groups:
            raise ValueError("group_id is out of range.")
        return group_id

    def compute_group_ucb_scores(self, group_id: int) -> Tuple[Array, Array, Array]:
        """
        Return group-specific UCB scores for all arms.

        mean[g, a] = observed average reward for group g and arm a.
        bonus[g, a] = sqrt(log(N_g + 2) / (N_{g,a} + 1)).

        The +1 terms avoid division by zero and keep untried arms optimistic.
        """
        group_id = self._validate_group_id(group_id)

        counts = self.group_arm_counts[group_id].astype(np.float64)
        sums = self.group_arm_reward_sums[group_id]

        means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums, dtype=np.float64),
            where=counts > 0,
        )

        total_g = float(np.sum(counts))
        log_term = np.log(total_g + 2.0)
        bonuses = self.group_ucb_beta * np.sqrt(log_term / (counts + 1.0))

        group_ucb_scores = means + bonuses

        return group_ucb_scores, means, bonuses

    def compute_low_group_bonus(self, group_id: int) -> float:
        """
        Optional scalar bonus for under-performing groups.

        This does not change action ranking by itself, but it is logged and can
        be useful when extending the objective to prioritization. The actual
        action-level fairness signal comes from the group-arm UCB scores.
        """
        group_id = self._validate_group_id(group_id)

        counts = self.group_counts.astype(np.float64)
        means = np.divide(
            self.group_reward_sums,
            counts,
            out=np.zeros_like(self.group_reward_sums, dtype=np.float64),
            where=counts > 0,
        )

        observed = counts > 0
        if not np.any(observed):
            return 0.0

        best_mean = float(np.max(means[observed]))
        current_mean = float(means[group_id]) if self.group_counts[group_id] > 0 else 0.0
        gap = max(0.0, best_mean - current_mean)

        return self.low_group_bonus_weight * gap

    def choose_action_with_group(self, x: Any, group_id: int) -> Tuple[int, StepInfo]:
        """
        Choose an action using both semantic LinUCB and group-conditional UCB.
        """
        group_id = self._validate_group_id(group_id)

        u, h, z = self.encode_context(x)

        raw_scores = self.compute_ucb_scores(z)
        group_ucb_scores, group_means, group_bonuses = self.compute_group_ucb_scores(group_id)
        low_group_bonus = self.compute_low_group_bonus(group_id)

        combined_scores = raw_scores + self.group_ucb_weight * group_ucb_scores

        # This scalar is mainly diagnostic; it does not change within-group action ranking.
        combined_scores = combined_scores + low_group_bonus

        neighbor_indices, weights = self.find_neighbors(h)

        target_policy = self.fair_policy_from_scores(
            scores=combined_scores,
            neighbor_indices=neighbor_indices,
            weights=weights,
        )

        epsilon_t = self.current_epsilon()
        uniform_policy = np.ones(self.n_arms, dtype=np.float64) / self.n_arms
        behavior_policy = (1.0 - epsilon_t) * target_policy + epsilon_t * uniform_policy
        behavior_policy = behavior_policy / float(np.sum(behavior_policy))

        used_group_warm_start = False
        used_random_exploration = False

        # Structured exploration: within the current group, force each arm to be
        # tried group_warm_start_per_arm times before pure exploitation.
        under_sampled = np.where(
            self.group_arm_counts[group_id] < self.group_warm_start_per_arm
        )[0]

        if len(under_sampled) > 0:
            min_count = np.min(self.group_arm_counts[group_id, under_sampled])
            candidates = under_sampled[
                self.group_arm_counts[group_id, under_sampled] == min_count
            ]
            action = int(self.rng.choice(candidates))
            used_group_warm_start = True
        elif self.rng.random() < epsilon_t:
            action = int(self.rng.integers(low=0, high=self.n_arms))
            used_random_exploration = True
        else:
            if self.sample_actions:
                action = int(self.rng.choice(self.n_arms, p=target_policy))
            else:
                action = self.random_argmax(target_policy)

        info = StepInfo(
            u=u,
            h=h,
            z=z,
            scores=combined_scores,
            policy=behavior_policy,
            target_policy=target_policy,
            behavior_policy=behavior_policy,
            raw_scores=raw_scores,
            balanced_scores=combined_scores,
            balance_penalty=None,
            empirical_action_freq=None,
            epsilon_t=epsilon_t,
            used_random_exploration=used_random_exploration,
            used_warm_start=used_group_warm_start,
            neighbor_indices=list(neighbor_indices),
            neighbor_weights=weights,
        )

        # Attach extra diagnostics to StepInfo dynamically. StepInfo is a normal
        # dataclass object, so this is safe in Python.
        info.group_id = group_id
        info.group_ucb_scores = group_ucb_scores.copy()
        info.group_means = group_means.copy()
        info.group_bonuses = group_bonuses.copy()
        info.low_group_bonus = float(low_group_bonus)
        info.used_group_warm_start = bool(used_group_warm_start)

        return int(action), info

    def update_with_group(
        self,
        action: int,
        reward: float,
        info: StepInfo,
        group_id: int,
    ) -> Dict[str, Any]:
        """Update base model plus group-specific diagnostics."""
        group_id = self._validate_group_id(group_id)
        action = int(action)
        reward = float(reward)

        record = super().update(action=action, reward=reward, info=info)

        self.group_arm_counts[group_id, action] += 1
        self.group_arm_reward_sums[group_id, action] += reward
        self.group_counts[group_id] += 1
        self.group_reward_sums[group_id] += reward

        record["group_id"] = group_id
        record["group_arm_counts_after"] = self.group_arm_counts.copy()
        record["group_arm_reward_means_after"] = np.divide(
            self.group_arm_reward_sums,
            self.group_arm_counts,
            out=np.zeros_like(self.group_arm_reward_sums, dtype=np.float64),
            where=self.group_arm_counts > 0,
        )
        record["group_ucb_scores"] = getattr(info, "group_ucb_scores", None)
        record["group_means"] = getattr(info, "group_means", None)
        record["group_bonuses"] = getattr(info, "group_bonuses", None)
        record["low_group_bonus"] = getattr(info, "low_group_bonus", 0.0)
        record["used_group_warm_start"] = getattr(info, "used_group_warm_start", False)

        return record

    def run_with_groups(
        self,
        contexts: Sequence[Any],
        groups: Sequence[int],
        reward_function: Callable[[int, Any, int, StepInfo], float],
    ) -> List[Dict[str, Any]]:
        """Run online learning when group ids are available."""
        if len(contexts) != len(groups):
            raise ValueError("contexts and groups must have the same length.")

        records: List[Dict[str, Any]] = []

        for x, group_id in zip(contexts, groups):
            action, info = self.choose_action_with_group(x=x, group_id=int(group_id))
            reward = reward_function(self.t, x, action, info)
            record = self.update_with_group(
                action=action,
                reward=reward,
                info=info,
                group_id=int(group_id),
            )
            records.append(record)

        return records


# ============================================================================
# Soft group-assignment extension
# ============================================================================

def softmax_np(logits: Array, axis: int = -1) -> Array:
    """Numerically stable softmax for NumPy arrays."""
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - np.max(logits, axis=axis, keepdims=True)
    exp_logits = np.exp(logits)
    denom = np.sum(exp_logits, axis=axis, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return exp_logits / denom


def normalize_probability_vector(values: Array, size: Optional[int] = None) -> Array:
    """Normalize a nonnegative vector and fall back to uniform if needed."""
    p = np.asarray(values, dtype=np.float64).reshape(-1)

    if size is not None and p.shape[0] != int(size):
        raise ValueError(f"Probability vector must have length {size}.")

    if not np.all(np.isfinite(p)):
        raise ValueError("Probability vector contains NaN or infinity.")

    p = np.maximum(p, 0.0)
    total = float(np.sum(p))

    if total <= 1e-12:
        return np.ones_like(p, dtype=np.float64) / float(p.shape[0])

    return p / total


class DeepSoftmaxGroupRouter:
    """
    Deep softmax router for outcome-calibrated group assignment.

    The LLM/RAG module gives a frozen group prior q_t(g | x_t). The router learns
    a nonlinear correction from bandit feedback:

        p_psi(g | h_t, q_t)
        = softmax(log q_t(g) + f_psi(h_t)_g).

    This class is a thin wrapper around PyTorch so the main bandit class can stay
    NumPy-based.
    """

    def __init__(
        self,
        input_dim: int,
        n_groups: int,
        hidden_dim: int = 32,
        lr: float = 1e-3,
        seed: int = 0,
        device: Optional[str] = None,
    ) -> None:
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
        except ImportError as exc:
            raise ImportError(
                "DeepSoftmaxGroupRouter requires PyTorch. Install it with: pip install torch"
            ) from exc

        self.torch = torch
        self.nn = nn
        self.optim = optim
        self.input_dim = int(input_dim)
        self.n_groups = int(n_groups)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.device = torch.device(device if device is not None else "cpu")

        torch.manual_seed(int(seed))

        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_groups),
        ).to(self.device)

        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)

    def _to_tensor(self, values: Array):
        return self.torch.tensor(values, dtype=self.torch.float32, device=self.device)

    def forward_tensor(self, h_tensor, q_tensor):
        correction_logits = self.net(h_tensor)
        logits = self.torch.log(q_tensor + 1e-12) + correction_logits
        return self.torch.softmax(logits, dim=-1)

    def predict(self, h: Array, q_prior: Array) -> Array:
        h_arr = np.asarray(h, dtype=np.float64).reshape(-1)
        q_arr = normalize_probability_vector(q_prior, size=self.n_groups)

        if h_arr.shape[0] != self.input_dim:
            raise ValueError("Router input h has wrong dimension.")

        self.net.eval()
        with self.torch.no_grad():
            h_tensor = self._to_tensor(h_arr)
            q_tensor = self._to_tensor(q_arr)
            p_tensor = self.forward_tensor(h_tensor, q_tensor)
        return p_tensor.detach().cpu().numpy().astype(np.float64)

    def update(
        self,
        h: Array,
        q_prior: Array,
        posterior: Array,
        alpha_kl: float = 0.2,
    ) -> float:
        """
        One stochastic-gradient update toward posterior group weights.

        Loss:
            CE(omega_t, p_psi) + alpha_kl KL(p_psi || q_t).
        """
        h_arr = np.asarray(h, dtype=np.float64).reshape(-1)
        q_arr = normalize_probability_vector(q_prior, size=self.n_groups)
        omega_arr = normalize_probability_vector(posterior, size=self.n_groups)

        self.net.train()
        h_tensor = self._to_tensor(h_arr)
        q_tensor = self._to_tensor(q_arr)
        omega_tensor = self._to_tensor(omega_arr)

        p_tensor = self.forward_tensor(h_tensor, q_tensor)
        log_p = self.torch.log(p_tensor + 1e-12)
        log_q = self.torch.log(q_tensor + 1e-12)

        ce_loss = -self.torch.sum(omega_tensor * log_p)
        kl_loss = self.torch.sum(p_tensor * (log_p - log_q))
        loss = ce_loss + float(alpha_kl) * kl_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return float(loss.detach().cpu().item())


class SoftGroupFairAdaptiveEmbeddingLinUCB(FairAdaptiveEmbeddingLinUCB):
    """
    Fair Adaptive Embedding LinUCB with soft LLM/RAG group assignment.

    This class replaces the previous fixed-group interface

        choose_action_with_group(x_t, group_id)

    with a soft lower-cycle interface:

        q_t(g) = Q_LLM(g | x_t)                         # frozen LLM/RAG prior
        p_t(g) = softmax(log q_t(g) + f_psi(h_t)_g)     # router-calibrated prior
        action uses sum_g p_t(g) U_t(a,g)               # group uncertainty
        reward r_t induces omega_t(g)                   # posterior group weights
        f_psi is updated toward omega_t                 # lower closed loop

    The base LinUCB and adaptive projection update are kept intact.
    """

    def __init__(
        self,
        *args: Any,
        n_groups: int,
        group_prior_fn: Optional[Callable[[Any, Array], Array]] = None,
        router: Optional[DeepSoftmaxGroupRouter] = None,
        router_hidden_dim: int = 32,
        router_lr: float = 1e-3,
        router_kl_weight: float = 0.2,
        reward_noise_scale: float = 0.35,
        posterior_method: str = "likelihood",
        posterior_eta: float = 3.0,
        posterior_temperature: float = 0.4,
        group_warm_start_per_arm: int = 10,
        group_ucb_weight: float = 2.0,
        group_ucb_beta: float = 1.0,
        soft_update_reward_clip: Optional[Tuple[float, float]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.n_groups = int(n_groups)
        self.group_prior_fn = group_prior_fn
        self.router_kl_weight = float(router_kl_weight)
        self.reward_noise_scale = float(reward_noise_scale)
        self.posterior_method = str(posterior_method)
        self.posterior_eta = float(posterior_eta)
        self.posterior_temperature = float(posterior_temperature)
        self.group_warm_start_per_arm = int(group_warm_start_per_arm)
        self.group_ucb_weight = float(group_ucb_weight)
        self.group_ucb_beta = float(group_ucb_beta)
        self.soft_update_reward_clip = soft_update_reward_clip

        if self.n_groups <= 0:
            raise ValueError("n_groups must be positive.")
        if self.reward_noise_scale <= 0:
            raise ValueError("reward_noise_scale must be positive.")
        if self.posterior_temperature <= 0:
            raise ValueError("posterior_temperature must be positive.")
        if self.group_warm_start_per_arm < 0:
            raise ValueError("group_warm_start_per_arm must be nonnegative.")
        if self.group_ucb_weight < 0:
            raise ValueError("group_ucb_weight must be nonnegative.")
        if self.group_ucb_beta < 0:
            raise ValueError("group_ucb_beta must be nonnegative.")
        if self.posterior_method not in {"likelihood", "advantage"}:
            raise ValueError("posterior_method must be either 'likelihood' or 'advantage'.")

        if router is None:
            self.router = DeepSoftmaxGroupRouter(
                input_dim=self.h_dim,
                n_groups=self.n_groups,
                hidden_dim=router_hidden_dim,
                lr=router_lr,
                seed=int(self.rng.integers(0, 2**31 - 1)),
            )
        else:
            self.router = router

        # Soft counts because every observation contributes fractionally to all groups.
        self.group_arm_counts = np.zeros((self.n_groups, self.n_arms), dtype=np.float64)
        self.group_arm_reward_sums = np.zeros((self.n_groups, self.n_arms), dtype=np.float64)
        self.group_counts = np.zeros(self.n_groups, dtype=np.float64)
        self.group_reward_sums = np.zeros(self.n_groups, dtype=np.float64)

    def compute_group_prior(self, x: Any, h: Array) -> Array:
        """
        Return q_t(g) from the LLM/RAG prior module.

        group_prior_fn may have signature either:
            q = group_prior_fn(x, h)
        or:
            q = group_prior_fn(x)

        If no prior function is provided, the method falls back to a uniform
        prior. In real use, group_prior_fn should call the LLM/RAG classifier or
        use its stored probability output.
        """
        if self.group_prior_fn is None:
            return np.ones(self.n_groups, dtype=np.float64) / float(self.n_groups)

        try:
            q = self.group_prior_fn(x, h)
        except TypeError:
            q = self.group_prior_fn(x)  # type: ignore[misc]

        return normalize_probability_vector(q, size=self.n_groups)

    def compute_all_group_ucb_scores(self) -> Tuple[Array, Array, Array]:
        """
        Return group UCB scores, empirical means, and bonuses.

        Shapes are all (n_groups, n_arms).
        """
        counts = self.group_arm_counts
        sums = self.group_arm_reward_sums

        means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums, dtype=np.float64),
            where=counts > 0,
        )

        total_by_group = np.sum(counts, axis=1, keepdims=True)
        bonuses = self.group_ucb_beta * np.sqrt(
            np.log(total_by_group + 2.0) / (counts + 1.0)
        )

        group_ucb_scores = means + bonuses
        return group_ucb_scores, means, bonuses

    def compute_outcome_posterior(
        self,
        p_group: Array,
        predicted_rewards: Array,
        reward: float,
    ) -> Array:
        """
        Compute posterior group weights omega_t(g) from bandit feedback.

        likelihood method:
            omega(g) proportional to p(g) exp(-(r - R_hat_g)^2 / (2 sigma^2)).

        advantage method:
            omega(g) proportional to p(g) exp(eta * advantage * support_g),
            where support is softmax(R_hat_g / temperature).
        """
        p = normalize_probability_vector(p_group, size=self.n_groups)
        pred = np.asarray(predicted_rewards, dtype=np.float64).reshape(-1)

        if pred.shape[0] != self.n_groups:
            raise ValueError("predicted_rewards must have length n_groups.")

        r = float(reward)
        if self.soft_update_reward_clip is not None:
            lo, hi = self.soft_update_reward_clip
            r = float(np.clip(r, lo, hi))

        if self.posterior_method == "likelihood":
            sigma_sq = max(self.reward_noise_scale ** 2, 1e-12)
            log_omega = np.log(p + 1e-12) - ((r - pred) ** 2) / (2.0 * sigma_sq)
        else:
            expected_reward = float(p @ pred)
            advantage = r - expected_reward
            support = softmax_np(pred / self.posterior_temperature)
            log_omega = np.log(p + 1e-12) + self.posterior_eta * advantage * support

        return softmax_np(log_omega)

    def choose_action(self, x: Any) -> Tuple[int, StepInfo]:
        """Choose an action using soft group assignment and group-marginalized UCB."""
        u, h, z = self.encode_context(x)

        q_group = self.compute_group_prior(x=x, h=h)
        p_group = self.router.predict(h=h, q_prior=q_group)
        p_group = normalize_probability_vector(p_group, size=self.n_groups)

        raw_scores = self.compute_ucb_scores(z)
        group_ucb_scores, group_means, group_bonuses = self.compute_all_group_ucb_scores()
        marginalized_group_scores = p_group @ group_ucb_scores
        combined_scores = raw_scores + self.group_ucb_weight * marginalized_group_scores

        neighbor_indices, weights = self.find_neighbors(h)

        target_policy = self.fair_policy_from_scores(
            scores=combined_scores,
            neighbor_indices=neighbor_indices,
            weights=weights,
        )

        epsilon_t = self.current_epsilon()
        uniform_policy = np.ones(self.n_arms, dtype=np.float64) / self.n_arms
        behavior_policy = (1.0 - epsilon_t) * target_policy + epsilon_t * uniform_policy
        behavior_policy = behavior_policy / float(np.sum(behavior_policy))

        used_group_warm_start = False
        used_random_exploration = False

        effective_arm_counts = p_group @ self.group_arm_counts
        under_sampled = np.where(effective_arm_counts < self.group_warm_start_per_arm)[0]

        if len(under_sampled) > 0:
            min_count = float(np.min(effective_arm_counts[under_sampled]))
            candidates = under_sampled[np.isclose(effective_arm_counts[under_sampled], min_count)]
            action = int(self.rng.choice(candidates))
            target_policy = one_hot(action, self.n_arms)
            behavior_policy = target_policy.copy()
            used_group_warm_start = True
        elif self.rng.random() < epsilon_t:
            action = int(self.rng.integers(low=0, high=self.n_arms))
            used_random_exploration = True
        else:
            if self.sample_actions:
                action = int(self.rng.choice(self.n_arms, p=target_policy))
            else:
                action = self.random_argmax(target_policy)

        info = StepInfo(
            u=u,
            h=h,
            z=z,
            scores=combined_scores,
            policy=behavior_policy,
            target_policy=target_policy,
            behavior_policy=behavior_policy,
            raw_scores=raw_scores,
            balanced_scores=combined_scores,
            balance_penalty=None,
            empirical_action_freq=None,
            epsilon_t=epsilon_t,
            used_random_exploration=used_random_exploration,
            used_warm_start=used_group_warm_start,
            neighbor_indices=list(neighbor_indices),
            neighbor_weights=weights,
        )

        # Dynamic diagnostics for the soft group-assignment extension.
        info.q_group_prior = q_group.copy()
        info.p_group = p_group.copy()
        info.group_ucb_scores = group_ucb_scores.copy()
        info.group_means = group_means.copy()
        info.group_bonuses = group_bonuses.copy()
        info.marginalized_group_scores = marginalized_group_scores.copy()
        info.effective_arm_counts = effective_arm_counts.copy()
        info.used_group_warm_start = bool(used_group_warm_start)
        info.llm_group_pred = int(np.argmax(q_group))
        info.router_group_pred = int(np.argmax(p_group))

        return int(action), info

    def update(self, action: int, reward: float, info: StepInfo) -> Dict[str, Any]:
        """Update router, soft group statistics, LinUCB, and projection."""
        action = int(action)
        reward = float(reward)

        q_group = normalize_probability_vector(getattr(info, "q_group_prior"), size=self.n_groups)
        p_group = normalize_probability_vector(getattr(info, "p_group"), size=self.n_groups)
        group_means = np.asarray(getattr(info, "group_means"), dtype=np.float64)
        group_ucb_scores = np.asarray(getattr(info, "group_ucb_scores"), dtype=np.float64)

        # Use group empirical means as the reward model when available; fall back
        # to UCB scores for unseen group-arm pairs. The semantic term is common
        # across groups for fixed action, so it does not affect the posterior.
        predicted_rewards = group_means[:, action].copy()
        unseen = self.group_arm_counts[:, action] <= 0
        if np.any(unseen):
            predicted_rewards[unseen] = group_ucb_scores[unseen, action]

        omega_group = self.compute_outcome_posterior(
            p_group=p_group,
            predicted_rewards=predicted_rewards,
            reward=reward,
        )

        router_loss = self.router.update(
            h=info.h,
            q_prior=q_group,
            posterior=omega_group,
            alpha_kl=self.router_kl_weight,
        )

        # Base update handles LinUCB, projection P, memory, and history.
        record = super().update(action=action, reward=reward, info=info)

        # Soft group-arm update after observing reward.
        self.group_arm_counts[:, action] += omega_group
        self.group_arm_reward_sums[:, action] += omega_group * reward
        self.group_counts += omega_group
        self.group_reward_sums += omega_group * reward

        group_reward_means = np.divide(
            self.group_arm_reward_sums,
            self.group_arm_counts,
            out=np.zeros_like(self.group_arm_reward_sums, dtype=np.float64),
            where=self.group_arm_counts > 0,
        )

        record.update(
            {
                "q_group_prior": q_group.copy(),
                "p_group": p_group.copy(),
                "omega_group": omega_group.copy(),
                "group_posterior": omega_group.copy(),
                "predicted_group_rewards": predicted_rewards.copy(),
                "router_loss": float(router_loss),
                "llm_group_pred": int(np.argmax(q_group)),
                "router_group_pred": int(np.argmax(p_group)),
                "posterior_group_pred": int(np.argmax(omega_group)),
                "group_arm_counts_after": self.group_arm_counts.copy(),
                "group_arm_reward_means_after": group_reward_means,
                "used_group_warm_start": bool(getattr(info, "used_group_warm_start", False)),
            }
        )

        return record

    def run(
        self,
        contexts: Sequence[Any],
        reward_function: Callable[[int, Any, int, StepInfo], float],
    ) -> List[Dict[str, Any]]:
        """Run the soft group-assignment algorithm over many contexts."""
        records: List[Dict[str, Any]] = []

        for x in contexts:
            record = self.step(x=x, reward_function=reward_function)
            records.append(record)

        return records
