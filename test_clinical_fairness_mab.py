"""Smoke tests for the clinical-fairness MAB utilities."""

from __future__ import annotations

import numpy as np

from clinical_fairness_notebook_utils import run_baseline_suite_with_clinical_fairness


def test_clinical_fairness_suite_smoke() -> None:
    rng = np.random.default_rng(0)
    n = 300

    X1 = rng.normal(size=(n, 5))
    X2 = np.hstack([X1, rng.normal(size=(n, 3))])

    logits = 0.8 * X1[:, 0] - 0.4 * X1[:, 1]
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n) < p).astype(int)

    groups = rng.choice(["White", "Black", "Hispanic/Latino", "Other"], size=n)

    suite = run_baseline_suite_with_clinical_fairness(
        X_baseline1=X1,
        X_baseline2=X2,
        y=y,
        groups=groups,
        reward_setting="stronger_stress_test",
        fairness_group_name="race_group",
        clinical_lambda=1.0,
        seed=123,
    )

    summary = suite["summary"]
    assert summary.shape[0] == 4
    assert "average_reward" in summary.columns
    assert "baseline2_clinical_fair_linucb" in set(summary["method"])
    assert suite["delta_baseline2"].shape[0] > 0


if __name__ == "__main__":
    test_clinical_fairness_suite_smoke()
    print("Clinical fairness MAB smoke test passed.")
