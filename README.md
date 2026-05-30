# Fair MAB for LLM with Soft Group Assignment

This codebase updates the original Fair Adaptive Embedding LinUCB implementation so the group assignment is no longer fixed.

The new lower loop is:

```text
LLM/RAG group prior q_t(g | x_t)
    -> deep softmax router p_t(g | h_t, q_t)
    -> Fair MAB action a_t
    -> reward r_t
    -> posterior group weights omega_t(g)
    -> router update
```

## Main files

- `fair_adaptive_linucb.py`
  - Original `FairAdaptiveEmbeddingLinUCB`
  - Original `BalancedFairAdaptiveEmbeddingLinUCB`
  - Original fixed-group `GroupAwareFairAdaptiveEmbeddingLinUCB`
  - New `DeepSoftmaxGroupRouter`
  - New `SoftGroupFairAdaptiveEmbeddingLinUCB`

- `semantic_components.py`
  - Frozen encoder utilities
  - PCA compression utilities
  - synthetic `IdentityEncoder`

- `test_fair_adaptive_linucb.py`
  - Original unit tests
  - Original fixed-group tests
  - New soft group-assignment synthetic test

- `Fair_MAB_Soft_Group_Assignment_Demo.ipynb`
  - Colab/Jupyter demo for the new soft group-assignment Fair MAB algorithm

## Quick test

```bash
python -m py_compile fair_adaptive_linucb.py semantic_components.py test_fair_adaptive_linucb.py
python test_fair_adaptive_linucb.py
python test_fair_adaptive_linucb.py --soft-group-synthetic --horizon 1000
```

## New class to use

```python
from fair_adaptive_linucb import SoftGroupFairAdaptiveEmbeddingLinUCB
```

The key new constructor arguments are:

```python
n_groups=4,
group_prior_fn=my_llm_group_prior_fn,
router_hidden_dim=32,
router_lr=1e-3,
router_kl_weight=0.2,
reward_noise_scale=0.35,
posterior_method="likelihood",   # or "advantage"
group_warm_start_per_arm=10,
group_ucb_weight=2.0,
group_ucb_beta=1.0,
```

`group_prior_fn` should return the LLM/RAG prior group probability vector:

```python
def group_prior_fn(x, h):
    # q[g] = P_LLM(group=g | x)
    return q
```

If no `group_prior_fn` is given, the algorithm uses a uniform group prior.
