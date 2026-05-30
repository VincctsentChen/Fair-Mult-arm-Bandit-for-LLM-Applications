"""
mimic_iv_ed_newreward_riskgroups_adaptiveK_subgroupfair.py

Outcome-prediction-based reward modeling plus adaptive risk-based clinical subgroups
for Fair MAB experiments on MIMIC-IV-ED with subgroup-relative fairness.

Main changes relative to the old classification-style setup
-----------------------------------------------------------
1. Reward is based on predicted clinical outcomes, not on matching a triage label.
   The pipeline estimates predicted risks such as critical outcome, hospitalization,
   72-hour ED return, ED death/LWBS, and LOS score, then combines them into a
   predicted clinical need score.

2. Fairness subgroups are based on predicted clinical risk/need, not sensitive
   attributes such as race, ethnicity, or gender.

   A typical definition is:
       G_i^risk = g  iff  tau_{g-1} < s_hat_i <= tau_g,
   where risk groups are chosen by clustering predicted clinical risk representations.
   The number of risk groups can be selected automatically by minimizing
   the clustering loss over a candidate set of K values.

3. The fairness-aware bandit should use these risk groups for subgroup-relative
   fairness. It should not force different risk strata to have equal rewards,
   because different risk levels naturally have different achievable outcomes.
   Instead, the bandit penalty is defined within each clinical risk subgroup,
   comparing a candidate action reward to the running average reward previously
   achieved for patients in the same risk subgroup. Sensitive attributes can
   still be kept out of the feature matrix and out of the subgroup definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass
class NewRewardConfig:
    """
    Configuration for the predicted-risk reward mechanism.

    Actions:
        0 = low priority
        1 = medium priority
        2 = high priority

    Intensities:
        c(0) = 0.0
        c(1) = 0.5
        c(2) = 1.0
    """

    actions: Tuple[int, ...] = (0, 1, 2)
    action_intensities: Tuple[float, ...] = (0.0, 0.5, 1.0)

    # Weights for predicted need score.
    w_critical: float = 0.60
    w_hospitalized: float = 0.30
    w_return_72h: float = 0.25
    w_los: float = 0.15
    w_expired: float = 0.50
    w_lwbs: float = 0.10

    # Penalty weights.
    lambda_under: float = 2.50
    lambda_over: float = 0.40
    lambda_critical_miss: float = 1.00
    lambda_return_low: float = 0.40
    lambda_lwbs: float = 0.30

    # Reward clipping keeps LinUCB updates numerically stable.
    reward_min: float = -2.00
    reward_max: float = 1.00

    # LOS normalization.
    los_cap_quantile: float = 0.95

    def action_to_intensity(self) -> Dict[int, float]:
        return dict(zip(self.actions, self.action_intensities))


DEFAULT_CONFIG = NewRewardConfig()


# ---------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------

def _first_existing_column(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Return the first candidate column that exists in df."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _as_binary(series: pd.Series) -> pd.Series:
    """Convert common boolean/string/numeric values into 0/1."""
    if series.dtype == bool:
        return series.astype(int)

    values = series.copy()

    if pd.api.types.is_numeric_dtype(values):
        return values.fillna(0).astype(float).gt(0).astype(int)

    normalized = values.astype(str).str.strip().str.upper()
    positive_values = {"1", "TRUE", "T", "YES", "Y", "ADMITTED", "EXPIRED"}
    return normalized.isin(positive_values).astype(int)


def _safe_to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


# ---------------------------------------------------------------------
# Outcome construction
# ---------------------------------------------------------------------

def add_newreward_outcome_labels(
    df: pd.DataFrame,
    config: NewRewardConfig = DEFAULT_CONFIG,
    copy: bool = True,
) -> pd.DataFrame:
    """
    Add observed outcome columns used to train the prediction models.

    Output columns:
        y_hospitalized
        y_ed_expired
        y_transferred
        y_left_without_being_seen
        y_critical
        y_return_72h
        ed_los_hours
        y_los_score

    Notes:
        - If benchmark-style outcome columns already exist, they are used.
        - If they do not exist, this function derives conservative proxies from
          ED disposition, hadm_id, subject_id, intime, and outtime when available.
        - The strongest paper version should use benchmark-defined outcomes,
          especially critical outcome = inpatient mortality OR ICU transfer within
          12 hours, if those columns have already been derived in your pipeline.
    """

    if copy:
        df = df.copy()

    # ---------- disposition-based signals ----------
    disp_col = _first_existing_column(df, ["disposition", "ed_disposition", "ED_disposition"])
    if disp_col is not None:
        disposition = df[disp_col].astype(str).str.strip().str.upper()
    else:
        disposition = pd.Series("", index=df.index)

    # ---------- hospitalization ----------
    hospitalization_col = _first_existing_column(
        df,
        [
            "hospitalization",
            "hospitalized",
            "outcome_hospitalization",
            "y_hospitalization",
            "admitted",
        ],
    )

    if hospitalization_col is not None:
        df["y_hospitalized"] = _as_binary(df[hospitalization_col])
    else:
        admitted_by_disp = disposition.eq("ADMITTED")
        admitted_by_hadm = df["hadm_id"].notna() if "hadm_id" in df.columns else pd.Series(False, index=df.index)
        df["y_hospitalized"] = (admitted_by_disp | admitted_by_hadm).astype(int)

    # ---------- ED disposition outcomes ----------
    df["y_ed_expired"] = disposition.eq("EXPIRED").astype(int)
    df["y_transferred"] = disposition.eq("TRANSFER").astype(int)
    df["y_left_without_being_seen"] = disposition.eq("LEFT WITHOUT BEING SEEN").astype(int)

    # ---------- critical outcome ----------
    critical_col = _first_existing_column(
        df,
        [
            "critical_outcome",
            "outcome_critical",
            "critical",
            "icu_or_mortality_12h",
            "mortality_or_icu_12h",
        ],
    )

    if critical_col is not None:
        df["y_critical"] = _as_binary(df[critical_col])
    else:
        # Fallback proxy if the benchmark-defined critical outcome is not available.
        # This is intentionally conservative and should be replaced by the true
        # MIMIC-IV-ED benchmark critical outcome when possible.
        df["y_critical"] = ((df["y_ed_expired"] == 1) | (df["y_transferred"] == 1)).astype(int)

    # ---------- 72-hour ED reattendance ----------
    return_col = _first_existing_column(
        df,
        [
            "ed_reattend_72h",
            "reattend_72h",
            "return_72h",
            "ed_return_72h",
            "outcome_72h_return",
            "y_return_72h",
        ],
    )

    if return_col is not None:
        df["y_return_72h"] = _as_binary(df[return_col])
    else:
        # Derive return within 72 hours using subject_id and ED times if possible.
        subject_col = _first_existing_column(df, ["subject_id", "patient_id"])
        intime_col = _first_existing_column(df, ["intime", "ed_intime", "arrival_time"])
        outtime_col = _first_existing_column(df, ["outtime", "ed_outtime", "departure_time"])

        if subject_col is not None and intime_col is not None:
            tmp = df[[subject_col, intime_col]].copy()
            tmp["_orig_index"] = df.index
            tmp["_intime"] = _safe_to_datetime(tmp[intime_col])

            if outtime_col is not None:
                tmp["_outtime"] = _safe_to_datetime(df[outtime_col])
            else:
                tmp["_outtime"] = tmp["_intime"]

            tmp = tmp.sort_values([subject_col, "_intime"])
            tmp["_next_intime"] = tmp.groupby(subject_col)["_intime"].shift(-1)
            tmp["_hours_to_next_ed"] = (
                tmp["_next_intime"] - tmp["_outtime"]
            ).dt.total_seconds() / 3600.0

            tmp["_return_72h"] = (
                tmp["_hours_to_next_ed"].ge(0)
                & tmp["_hours_to_next_ed"].le(72)
            ).astype(int)

            df["y_return_72h"] = 0
            df.loc[tmp["_orig_index"], "y_return_72h"] = tmp["_return_72h"].values
            df["y_return_72h"] = df["y_return_72h"].astype(int)
        else:
            df["y_return_72h"] = 0

    # ---------- ED length of stay ----------
    los_col = _first_existing_column(df, ["ed_los_hours", "los_hours", "length_of_stay_hours"])

    if los_col is not None:
        los_hours = pd.to_numeric(df[los_col], errors="coerce")
        df["ed_los_hours"] = los_hours.clip(lower=0)
    else:
        intime_col = _first_existing_column(df, ["intime", "ed_intime", "arrival_time"])
        outtime_col = _first_existing_column(df, ["outtime", "ed_outtime", "departure_time"])

        if intime_col is not None and outtime_col is not None:
            intime = _safe_to_datetime(df[intime_col])
            outtime = _safe_to_datetime(df[outtime_col])
            los_hours = (outtime - intime).dt.total_seconds() / 3600.0
            df["ed_los_hours"] = los_hours.clip(lower=0)
        else:
            df["ed_los_hours"] = np.nan

    los_cap = df["ed_los_hours"].quantile(config.los_cap_quantile)

    if pd.isna(los_cap) or los_cap <= 0:
        df["y_los_score"] = 0.0
    else:
        df["y_los_score"] = (df["ed_los_hours"] / los_cap).clip(0, 1).fillna(0.0)

    return df


# ---------------------------------------------------------------------
# Feature selection and cross-fitted outcome prediction
# ---------------------------------------------------------------------

def default_newreward_exclude_columns(df: pd.DataFrame) -> List[str]:
    """
    Columns that should usually not be used as features for the outcome models.

    This intentionally excludes labels, rewards, obvious identifiers, and times.
    """

    substrings = [
        "reward",
        "outcome",
        "return_72h",
        "reattend",
        "hospitalized",
        "hospitalization",
        "critical",
        "expired",
        "transferred",
        "left_without",
        "los",
        "intime",
        "outtime",
        "charttime",
        "storetime",
        "subject_id",
        "hadm_id",
        "stay_id",
        "patient_id",
    ]

    exclude = []
    for col in df.columns:
        lower = col.lower()
        if any(token in lower for token in substrings):
            exclude.append(col)

    return sorted(set(exclude))


def select_newreward_feature_columns(
    df: pd.DataFrame,
    exclude_cols: Optional[Iterable[str]] = None,
    max_categorical_cardinality: int = 80,
    include_free_text: bool = False,
) -> List[str]:
    """
    Select practical feature columns for prediction models.

    Rules:
        - Numeric and boolean columns are kept unless excluded.
        - Categorical columns are kept only if cardinality is not too high.
        - Datetime columns are excluded.
        - Free-text/high-cardinality strings are excluded by default.

    You can pass your own feature_cols directly in the notebook if you want
    tighter control.
    """

    exclude = set(default_newreward_exclude_columns(df))
    if exclude_cols is not None:
        exclude.update(exclude_cols)

    feature_cols: List[str] = []

    for col in df.columns:
        if col in exclude:
            continue

        series = df[col]

        if pd.api.types.is_datetime64_any_dtype(series):
            continue

        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            feature_cols.append(col)
            continue

        # Object/category columns.
        nunique = series.nunique(dropna=True)

        if include_free_text:
            feature_cols.append(col)
        else:
            if nunique <= max_categorical_cardinality:
                feature_cols.append(col)

    return feature_cols


def _make_one_hot_encoder():
    """
    Create OneHotEncoder compatible with multiple scikit-learn versions.
    """
    from sklearn.preprocessing import OneHotEncoder

    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _make_preprocessor(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
):
    """
    Build a ColumnTransformer for mixed numeric/categorical data.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    numeric_cols = []
    categorical_cols = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )

    transformers = []

    if len(numeric_cols) > 0:
        transformers.append(("num", numeric_pipe, numeric_cols))

    if len(categorical_cols) > 0:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    if len(transformers) == 0:
        raise ValueError("No usable feature columns were selected.")

    return ColumnTransformer(transformers=transformers)


def _constant_prediction(y: pd.Series, kind: str) -> np.ndarray:
    y_num = pd.to_numeric(y, errors="coerce").fillna(0.0).astype(float)
    if kind == "binary":
        value = float(y_num.mean())
    else:
        value = float(y_num.mean())
    return np.full(shape=len(y), fill_value=value, dtype=float)


def crossfit_newreward_outcome_predictions(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    n_splits: int = 5,
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Add out-of-fold predictions for the outcome components.

    Output prediction columns:
        pred_p_hospitalized
        pred_p_critical
        pred_p_return_72h
        pred_p_expired
        pred_p_lwbs
        pred_los_score

    Why cross-fitting?
        The reward should not use an outcome model prediction generated by a model
        trained on the exact same row. Cross-fitting gives an out-of-sample
        prediction for every patient.
    """

    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import Pipeline

    df = df.copy()

    binary_targets = {
        "pred_p_hospitalized": "y_hospitalized",
        "pred_p_critical": "y_critical",
        "pred_p_return_72h": "y_return_72h",
        "pred_p_expired": "y_ed_expired",
        "pred_p_lwbs": "y_left_without_being_seen",
    }

    continuous_targets = {
        "pred_los_score": "y_los_score",
    }

    X = df[list(feature_cols)].copy()

    # Binary targets.
    for pred_col, target_col in binary_targets.items():
        if target_col not in df.columns:
            warnings.warn(f"Missing {target_col}; filling {pred_col} with zeros.")
            df[pred_col] = 0.0
            continue

        y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)

        # If the target has only one class, cross-fitting is not possible.
        if y.nunique() < 2:
            if verbose:
                print(f"[newreward] {target_col}: one class only; using constant prediction.")
            df[pred_col] = _constant_prediction(y, kind="binary")
            continue

        preds = np.zeros(len(df), dtype=float)

        # StratifiedKFold can fail if the minority class is smaller than n_splits.
        min_class_count = y.value_counts().min()
        actual_splits = int(min(n_splits, min_class_count))

        if actual_splits < 2:
            if verbose:
                print(f"[newreward] {target_col}: too few minority examples; using constant prediction.")
            df[pred_col] = _constant_prediction(y, kind="binary")
            continue

        splitter = StratifiedKFold(
            n_splits=actual_splits,
            shuffle=True,
            random_state=random_state,
        )

        for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(X, y), start=1):
            preprocessor = _make_preprocessor(df.iloc[train_idx], feature_cols)

            model = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                solver="liblinear",
                random_state=random_state,
            )

            pipe = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds[valid_idx] = pipe.predict_proba(X.iloc[valid_idx])[:, 1]

        df[pred_col] = np.clip(preds, 0.0, 1.0)

        if verbose:
            print(
                f"[newreward] {target_col} -> {pred_col}: "
                f"mean={df[pred_col].mean():.4f}, min={df[pred_col].min():.4f}, max={df[pred_col].max():.4f}"
            )

    # Continuous targets.
    for pred_col, target_col in continuous_targets.items():
        if target_col not in df.columns:
            warnings.warn(f"Missing {target_col}; filling {pred_col} with zeros.")
            df[pred_col] = 0.0
            continue

        y = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0).astype(float)

        if y.nunique() < 2:
            if verbose:
                print(f"[newreward] {target_col}: constant target; using constant prediction.")
            df[pred_col] = _constant_prediction(y, kind="continuous")
            continue

        actual_splits = min(n_splits, len(df))
        splitter = KFold(
            n_splits=actual_splits,
            shuffle=True,
            random_state=random_state,
        )

        preds = np.zeros(len(df), dtype=float)

        for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(X), start=1):
            preprocessor = _make_preprocessor(df.iloc[train_idx], feature_cols)

            model = Ridge(alpha=1.0, random_state=random_state)

            pipe = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

            pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds[valid_idx] = pipe.predict(X.iloc[valid_idx])

        df[pred_col] = np.clip(preds, 0.0, 1.0)

        if verbose:
            print(
                f"[newreward] {target_col} -> {pred_col}: "
                f"mean={df[pred_col].mean():.4f}, min={df[pred_col].min():.4f}, max={df[pred_col].max():.4f}"
            )

    return df


# ---------------------------------------------------------------------
# New reward mechanism
# ---------------------------------------------------------------------

def add_predicted_need_score(
    df: pd.DataFrame,
    config: NewRewardConfig = DEFAULT_CONFIG,
    output_col: str = "newreward_predicted_need_score",
    copy: bool = True,
) -> pd.DataFrame:
    """
    Add predicted clinical need score s_hat(x).
    """

    if copy:
        df = df.copy()

    def get_col(col: str, fallback: Optional[str] = None) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
        if fallback is not None and fallback in df.columns:
            return pd.to_numeric(df[fallback], errors="coerce").fillna(0.0).astype(float)
        return pd.Series(0.0, index=df.index)

    p_crit = get_col("pred_p_critical", "y_critical")
    p_admit = get_col("pred_p_hospitalized", "y_hospitalized")
    p_return = get_col("pred_p_return_72h", "y_return_72h")
    p_expired = get_col("pred_p_expired", "y_ed_expired")
    p_lwbs = get_col("pred_p_lwbs", "y_left_without_being_seen")
    pred_los = get_col("pred_los_score", "y_los_score")

    score = (
        config.w_critical * p_crit
        + config.w_hospitalized * p_admit
        + config.w_return_72h * p_return
        + config.w_los * pred_los
        + config.w_expired * p_expired
        + config.w_lwbs * p_lwbs
    )

    df[output_col] = score.clip(0.0, 1.0)

    return df


def map_actions_to_intensity(
    actions: Sequence[int],
    config: NewRewardConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """
    Map discrete actions into care/resource intensities c(a).
    """
    action_map = config.action_to_intensity()

    intensities = []
    for action in actions:
        if int(action) not in action_map:
            raise ValueError(f"Unknown action {action}. Valid actions are {list(action_map)}.")
        intensities.append(action_map[int(action)])

    return np.asarray(intensities, dtype=float)


def compute_newreward_for_actions(
    df: pd.DataFrame,
    actions: Sequence[int],
    config: NewRewardConfig = DEFAULT_CONFIG,
    need_col: str = "newreward_predicted_need_score",
) -> np.ndarray:
    """
    Compute predicted-risk clinical utility reward for the selected actions.

    This computes r_hat(x_i, a_i) for a vector of chosen actions.
    """

    if len(actions) != len(df):
        raise ValueError("actions must have the same length as df.")

    if need_col not in df.columns:
        raise ValueError(
            f"{need_col} is missing. Run add_predicted_need_score(...) first."
        )

    c = map_actions_to_intensity(actions, config=config)
    s = pd.to_numeric(df[need_col], errors="coerce").fillna(0.0).astype(float).to_numpy()

    p_crit = pd.to_numeric(df.get("pred_p_critical", 0.0), errors="coerce").fillna(0.0).astype(float).to_numpy()
    p_return = pd.to_numeric(df.get("pred_p_return_72h", 0.0), errors="coerce").fillna(0.0).astype(float).to_numpy()
    p_lwbs = pd.to_numeric(df.get("pred_p_lwbs", 0.0), errors="coerce").fillna(0.0).astype(float).to_numpy()

    under_gap = np.maximum(s - c, 0.0)
    over_gap = np.maximum(c - s, 0.0)

    reward = (
        1.0
        - config.lambda_under * under_gap ** 2
        - config.lambda_over * over_gap ** 2
        - config.lambda_critical_miss * p_crit * (c < 1.0).astype(float)
        - config.lambda_return_low * p_return * (c == 0.0).astype(float)
        - config.lambda_lwbs * p_lwbs * (c < 1.0).astype(float)
    )

    reward = np.clip(reward, config.reward_min, config.reward_max)

    return reward


def add_newreward_action_reward_matrix(
    df: pd.DataFrame,
    config: NewRewardConfig = DEFAULT_CONFIG,
    need_col: str = "newreward_predicted_need_score",
    prefix: str = "newreward_r_action_",
    copy: bool = True,
) -> pd.DataFrame:
    """
    Add one reward column per possible action.

    Example output columns:
        newreward_r_action_0
        newreward_r_action_1
        newreward_r_action_2
    """

    if copy:
        df = df.copy()

    for action in config.actions:
        actions = np.full(len(df), action, dtype=int)
        df[f"{prefix}{action}"] = compute_newreward_for_actions(
            df=df,
            actions=actions,
            config=config,
            need_col=need_col,
        )

    return df


def make_newreward_matrix(
    df: pd.DataFrame,
    config: NewRewardConfig = DEFAULT_CONFIG,
    prefix: str = "newreward_r_action_",
) -> np.ndarray:
    """
    Return reward matrix with columns ordered by config.actions.
    """
    cols = [f"{prefix}{action}" for action in config.actions]

    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing reward matrix columns: {missing}")

    return df[cols].to_numpy(dtype=float)


def attach_newreward_modeling_columns(
    df: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    config: NewRewardConfig = DEFAULT_CONFIG,
    n_splits: int = 5,
    random_state: int = 42,
    max_categorical_cardinality: int = 80,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Full pipeline:
        1. derive observed outcome labels
        2. select features if needed
        3. cross-fit outcome predictors
        4. compute predicted need score
        5. compute action-specific reward matrix

    Returns:
        df_new, metadata
    """

    df_new = add_newreward_outcome_labels(df, config=config, copy=True)

    if feature_cols is None:
        feature_cols = select_newreward_feature_columns(
            df_new,
            max_categorical_cardinality=max_categorical_cardinality,
            include_free_text=False,
        )

    if verbose:
        print(f"[newreward] selected {len(feature_cols)} outcome-prediction features.")

    df_new = crossfit_newreward_outcome_predictions(
        df_new,
        feature_cols=feature_cols,
        n_splits=n_splits,
        random_state=random_state,
        verbose=verbose,
    )

    df_new = add_predicted_need_score(df_new, config=config, copy=False)
    df_new = add_newreward_action_reward_matrix(df_new, config=config, copy=False)

    metadata: Dict[str, object] = {
        "feature_cols": list(feature_cols),
        "config": config,
        "reward_cols": [f"newreward_r_action_{a}" for a in config.actions],
        "need_col": "newreward_predicted_need_score",
    }

    return df_new, metadata




# ---------------------------------------------------------------------
# Risk-based subgroup construction
# ---------------------------------------------------------------------

def scale_newreward_need_score(
    df: pd.DataFrame,
    need_col: str = "newreward_predicted_need_score",
    output_col: str = "newreward_scaled_need_score",
    lower_q: float = 0.05,
    upper_q: float = 0.95,
    copy: bool = True,
) -> pd.DataFrame:
    """
    Robustly rescale the predicted need score to [0, 1].

    This is useful when the raw predicted need score is compressed into a narrow
    range, which can make the action-specific reward matrix insensitive.

    Formula:
        s_tilde_i = clip((s_hat_i - Q_lower) / (Q_upper - Q_lower), 0, 1)
    """

    if copy:
        df = df.copy()

    if need_col not in df.columns:
        raise ValueError(f"{need_col} is missing from df.")

    need = pd.to_numeric(df[need_col], errors="coerce").fillna(0.0).astype(float)

    q_low = float(need.quantile(lower_q))
    q_high = float(need.quantile(upper_q))

    if np.isfinite(q_low) and np.isfinite(q_high) and q_high > q_low:
        scaled = ((need - q_low) / (q_high - q_low)).clip(0.0, 1.0)
    else:
        scaled = need.clip(0.0, 1.0)

    df[output_col] = scaled
    df.attrs["newreward_need_scaling"] = {
        "raw_need_col": need_col,
        "scaled_need_col": output_col,
        "lower_q": lower_q,
        "upper_q": upper_q,
        "q_low_value": q_low,
        "q_high_value": q_high,
    }

    return df


def _default_risk_group_labels(n_groups: int) -> List[str]:
    if n_groups == 3:
        return ["low_risk", "medium_risk", "high_risk"]
    if n_groups == 4:
        return ["low_risk", "moderate_low_risk", "moderate_high_risk", "high_risk"]
    if n_groups == 5:
        return ["very_low_risk", "low_risk", "moderate_risk", "high_risk", "very_high_risk"]
    return [f"risk_group_{i}" for i in range(n_groups)]


def add_newreward_risk_groups(
    df: pd.DataFrame,
    need_col: str = "newreward_scaled_need_score",
    group_col: str = "newreward_risk_group",
    group_code_col: str = "newreward_risk_group_code",
    n_groups: int = 5,
    labels: Optional[Sequence[str]] = None,
    copy: bool = True,
) -> pd.DataFrame:
    """
    Define fairness subgroups from predicted clinical need/risk.

    Mathematical definition:
        Let s_i be the predicted need score and let tau_g be empirical quantiles.
        Patient i belongs to risk group g if

            tau_{g-1} < s_i <= tau_g.

    This avoids defining fairness groups by sensitive attributes. The resulting
    group column is intended for fairness monitoring and fair LinUCB control.
    """

    if copy:
        df = df.copy()

    if need_col not in df.columns:
        raise ValueError(f"{need_col} is missing from df.")

    if n_groups < 2:
        raise ValueError("n_groups must be at least 2.")

    need = pd.to_numeric(df[need_col], errors="coerce").fillna(0.0).astype(float)

    # rank(method='first') ensures quantile groups are well-defined even when many
    # patients have identical predicted need scores.
    ranked = need.rank(method="first")
    codes = pd.qcut(
        ranked,
        q=min(n_groups, len(df)),
        labels=False,
        duplicates="drop",
    )

    codes = pd.Series(codes, index=df.index).astype(int)
    actual_n_groups = int(codes.max()) + 1

    if labels is None:
        labels = _default_risk_group_labels(actual_n_groups)
    else:
        labels = list(labels)
        if len(labels) != actual_n_groups:
            raise ValueError(
                f"labels has length {len(labels)}, but actual_n_groups is {actual_n_groups}."
            )

    label_map = {i: labels[i] for i in range(actual_n_groups)}

    df[group_code_col] = codes
    df[group_col] = codes.map(label_map).astype(str)

    return df


def summarize_newreward_risk_groups(
    df: pd.DataFrame,
    group_col: str = "newreward_risk_group",
    need_col: str = "newreward_scaled_need_score",
    reward_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Summarize patient counts, predicted need, outcome risks, and action rewards
    by risk-based subgroup.
    """

    if group_col not in df.columns:
        raise ValueError(f"{group_col} is missing from df.")
    if need_col not in df.columns:
        raise ValueError(f"{need_col} is missing from df.")

    if reward_cols is None:
        reward_cols = [col for col in df.columns if col.startswith("newreward_r_action_")]

    risk_cols = [
        "pred_p_critical",
        "pred_p_hospitalized",
        "pred_p_return_72h",
        "pred_p_expired",
        "pred_p_lwbs",
        "pred_los_score",
    ]
    available_risk_cols = [col for col in risk_cols if col in df.columns]
    available_reward_cols = [col for col in reward_cols if col in df.columns]

    agg_spec = {
        need_col: ["mean", "min", "max"],
    }
    for col in available_risk_cols + available_reward_cols:
        agg_spec[col] = "mean"

    out = df.groupby(group_col).agg(agg_spec)
    out.columns = ["_".join([str(x) for x in col if str(x) != ""]) for col in out.columns]
    out = out.reset_index()

    counts = df[group_col].value_counts().rename_axis(group_col).reset_index(name="n")
    out = counts.merge(out, on=group_col, how="left")

    if "newreward_r_action_0_mean" in out.columns:
        reward_mean_cols = [col for col in out.columns if col.startswith("newreward_r_action_") and col.endswith("_mean")]
        if reward_mean_cols:
            action_ids = [int(col.replace("newreward_r_action_", "").replace("_mean", "")) for col in reward_mean_cols]
            reward_values = out[reward_mean_cols].to_numpy(dtype=float)
            out["best_action_by_mean_reward"] = [action_ids[int(i)] for i in reward_values.argmax(axis=1)]

    # Sort by risk code if available.
    code_col = group_col.replace("risk_group", "risk_group_code")
    if code_col in df.columns:
        order = df[[group_col, code_col]].drop_duplicates().sort_values(code_col)
        out = order[[group_col]].merge(out, on=group_col, how="left")

    return out


def summarize_newreward_policy_by_risk_group(
    df: pd.DataFrame,
    action_col: str,
    reward_col: str,
    group_col: str = "newreward_risk_group",
    need_col: str = "newreward_scaled_need_score",
) -> pd.DataFrame:
    """
    Summarize a policy's selected actions and realized newreward by risk group.
    """

    if group_col not in df.columns:
        raise ValueError(f"{group_col} is missing from df.")

    rows = []
    for group_value, group_df in df.groupby(group_col):
        row = {
            "risk_group": group_value,
            "n": len(group_df),
            "average_reward": group_df[reward_col].mean(),
            "average_need": group_df[need_col].mean() if need_col in group_df.columns else np.nan,
            "low_priority_rate": (group_df[action_col] == 0).mean(),
            "medium_priority_rate": (group_df[action_col] == 1).mean(),
            "high_priority_rate": (group_df[action_col] == 2).mean(),
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values("average_need").reset_index(drop=True)



# ---------------------------------------------------------------------
# Adaptive risk-group selection by clustering loss
# ---------------------------------------------------------------------

def _default_risk_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Choose a clinically meaningful risk representation u_i for clustering.

    Preference order:
        1. Predicted outcome-risk vector and scaled need score.
        2. Scaled need score alone.
        3. Raw predicted need score.
    """
    preferred = [
        "newreward_scaled_need_score",
        "pred_p_critical",
        "pred_p_hospitalized",
        "pred_p_return_72h",
        "pred_p_expired",
        "pred_p_lwbs",
        "pred_los_score",
    ]
    cols = [col for col in preferred if col in df.columns]
    if cols:
        return cols
    if "newreward_predicted_need_score" in df.columns:
        return ["newreward_predicted_need_score"]
    raise ValueError(
        "No risk feature columns found. Expected newreward_scaled_need_score, "
        "newreward_predicted_need_score, or predicted outcome-risk columns."
    )


def _risk_group_labels_for_k(k: int) -> List[str]:
    """Labels ordered from lowest to highest clinical risk."""
    if k == 2:
        return ["low_risk", "high_risk"]
    if k == 3:
        return ["low_risk", "moderate_risk", "high_risk"]
    if k == 4:
        return ["low_risk", "moderate_low_risk", "moderate_high_risk", "high_risk"]
    if k == 5:
        return ["very_low_risk", "low_risk", "moderate_risk", "high_risk", "very_high_risk"]
    return [f"risk_group_{j:02d}" for j in range(k)]


def select_risk_group_number_by_clustering_loss(
    df: pd.DataFrame,
    risk_feature_cols: Optional[Sequence[str]] = None,
    candidate_k_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    need_col_for_ordering: str = "newreward_scaled_need_score",
    random_state: int = 42,
    n_init: int = 20,
    standardize: bool = True,
) -> Dict[str, object]:
    """
    Select the number of risk-based subgroups by clustering loss.

    For each candidate K, K-means clusters the risk representation u_i and computes

        L(K) = sum_k sum_{i:G_i=k} ||u_i - mu_k||_2^2.

    The selected number of groups is

        K* = argmin_{K in candidate_k_values} L(K).

    Important note:
        Raw K-means inertia is monotone non-increasing in K. Therefore, this
        criterion will usually select the largest candidate K. This function
        implements the requested criterion exactly and also returns the full loss
        table so an elbow-style rule can be inspected later if desired.

    Returns a dictionary with:
        selected_k
        loss_table
        labels
        label_codes
        clustering_model
        scaler
        risk_feature_cols
        ordered_cluster_to_code
        code_to_label
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    if risk_feature_cols is None:
        risk_feature_cols = _default_risk_feature_cols(df)
    risk_feature_cols = list(risk_feature_cols)

    missing = [col for col in risk_feature_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing risk feature columns: {missing}")

    candidate_k_values = sorted({int(k) for k in candidate_k_values if int(k) >= 2})
    if not candidate_k_values:
        raise ValueError("candidate_k_values must contain at least one K >= 2.")

    U_raw = df[risk_feature_cols].apply(pd.to_numeric, errors="coerce")
    U_raw = U_raw.replace([np.inf, -np.inf], np.nan)
    U_raw = U_raw.fillna(U_raw.median(numeric_only=True)).fillna(0.0)
    U_raw_np = U_raw.to_numpy(dtype=float)

    if len(df) < max(candidate_k_values):
        candidate_k_values = [k for k in candidate_k_values if k <= len(df)]
        if not candidate_k_values:
            raise ValueError("Not enough rows to fit any candidate K.")

    scaler = None
    if standardize:
        scaler = StandardScaler()
        U = scaler.fit_transform(U_raw_np)
    else:
        U = U_raw_np

    rows = []
    fitted = {}
    for k in candidate_k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        raw_labels = model.fit_predict(U)
        loss = float(model.inertia_)
        rows.append(
            {
                "K": int(k),
                "clustering_loss": loss,
                "loss_per_patient": loss / len(df),
                "risk_feature_cols": ", ".join(risk_feature_cols),
            }
        )
        fitted[k] = (model, raw_labels)

    loss_table = pd.DataFrame(rows).sort_values("K").reset_index(drop=True)
    selected_idx = int(loss_table["clustering_loss"].idxmin())
    selected_k = int(loss_table.loc[selected_idx, "K"])
    selected_model, raw_labels = fitted[selected_k]

    # Order cluster codes from lowest clinical risk to highest clinical risk.
    if need_col_for_ordering in df.columns:
        ordering_signal = pd.to_numeric(df[need_col_for_ordering], errors="coerce").fillna(0.0).to_numpy()
    elif "newreward_predicted_need_score" in df.columns:
        ordering_signal = pd.to_numeric(df["newreward_predicted_need_score"], errors="coerce").fillna(0.0).to_numpy()
    else:
        ordering_signal = U_raw_np.mean(axis=1)

    cluster_risk_means = []
    for raw_cluster in range(selected_k):
        mask = raw_labels == raw_cluster
        if mask.any():
            cluster_risk_means.append((raw_cluster, float(np.mean(ordering_signal[mask]))))
        else:
            cluster_risk_means.append((raw_cluster, np.inf))

    ordered_clusters = [c for c, _ in sorted(cluster_risk_means, key=lambda x: x[1])]
    ordered_cluster_to_code = {raw_cluster: code for code, raw_cluster in enumerate(ordered_clusters)}
    ordered_codes = np.array([ordered_cluster_to_code[c] for c in raw_labels], dtype=int)

    label_names = _risk_group_labels_for_k(selected_k)
    code_to_label = {code: label_names[code] for code in range(selected_k)}
    labels = np.array([code_to_label[code] for code in ordered_codes], dtype=object)

    return {
        "selected_k": selected_k,
        "loss_table": loss_table,
        "labels": labels,
        "label_codes": ordered_codes,
        "clustering_model": selected_model,
        "scaler": scaler,
        "risk_feature_cols": risk_feature_cols,
        "ordered_cluster_to_code": ordered_cluster_to_code,
        "code_to_label": code_to_label,
    }


def add_newreward_adaptive_risk_groups_by_clustering_loss(
    df: pd.DataFrame,
    risk_feature_cols: Optional[Sequence[str]] = None,
    candidate_k_values: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
    group_col: str = "newreward_risk_group",
    group_code_col: str = "newreward_risk_group_code",
    need_col_for_ordering: str = "newreward_scaled_need_score",
    random_state: int = 42,
    n_init: int = 20,
    standardize: bool = True,
    copy: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Add risk-based subgroup labels using the automatically selected K.

    This is the recommended replacement for hard-coding n_groups=5 in
    add_newreward_risk_groups(...). It keeps the subgroup definition clinical
    because clusters are formed from predicted outcome risks and/or predicted
    need score, not from sensitive attributes.
    """
    if copy:
        df = df.copy()

    result = select_risk_group_number_by_clustering_loss(
        df=df,
        risk_feature_cols=risk_feature_cols,
        candidate_k_values=candidate_k_values,
        need_col_for_ordering=need_col_for_ordering,
        random_state=random_state,
        n_init=n_init,
        standardize=standardize,
    )

    df[group_code_col] = result["label_codes"]
    df[group_col] = result["labels"]

    meta = dict(result)
    meta["group_col"] = group_col
    meta["group_code_col"] = group_code_col
    return df, meta

# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def summarize_newreward_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Quick summary of the new reward and prediction columns.
    """
    cols = [
        "y_hospitalized",
        "y_critical",
        "y_return_72h",
        "y_ed_expired",
        "y_left_without_being_seen",
        "y_los_score",
        "pred_p_hospitalized",
        "pred_p_critical",
        "pred_p_return_72h",
        "pred_p_expired",
        "pred_p_lwbs",
        "pred_los_score",
        "newreward_predicted_need_score",
        "newreward_r_action_0",
        "newreward_r_action_1",
        "newreward_r_action_2",
    ]

    available = [col for col in cols if col in df.columns]

    rows = []
    for col in available:
        values = pd.to_numeric(df[col], errors="coerce")
        rows.append(
            {
                "column": col,
                "mean": values.mean(),
                "std": values.std(),
                "min": values.min(),
                "q25": values.quantile(0.25),
                "median": values.median(),
                "q75": values.quantile(0.75),
                "max": values.max(),
                "missing_rate": values.isna().mean(),
            }
        )

    return pd.DataFrame(rows)


def summarize_newreward_policy_by_group(
    df: pd.DataFrame,
    action_col: str,
    reward_col: str,
    group_col: str = "newreward_risk_group",
) -> pd.DataFrame:
    """
    Summarize policy actions and rewards by group.
    """

    if group_col not in df.columns:
        raise ValueError(f"{group_col} is missing from df.")

    rows = []

    for group_value, group_df in df.groupby(group_col):
        actions = group_df[action_col]

        row = {
            "risk_group": group_value,
            "n": len(group_df),
            "average_reward": group_df[reward_col].mean(),
            "average_need": group_df["newreward_predicted_need_score"].mean()
            if "newreward_predicted_need_score" in group_df.columns
            else np.nan,
        }

        for action in sorted(actions.dropna().unique()):
            row[f"action_{int(action)}_rate"] = (actions == action).mean()

        rows.append(row)

    out = pd.DataFrame(rows)
    out = out.sort_values("n", ascending=False).reset_index(drop=True)

    return out
