"""
E1 — MIMIC-III propensity / confounding estimate vs. Cancer simulator gamma scale.

Question: where does MIMIC-III's observed treatment-predictability-from-state
land on the Cancer simulator's gamma in {1, 2, 3, 4} confounding scale?

Method:
  1. MIMIC: load (vaso or vent) treatment indicator + time-varying vitals +
     statics for ~1000 patients. Fit logistic regression to predict treatment
     from covariates at each hour. Compute AUC.
  2. Cancer: the simulator's treatment assignment propensity at hour t is
     p = sigmoid((gamma / D_MAX) * (diameter_t - D_MAX/2)). Monte-Carlo
     sample (diameter, treatment) pairs from this parametric model and
     compute the AUC of the logistic regression diameter -> treatment at
     each gamma. This is the "pure propensity AUC" the Cancer benchmark
     achieves by construction.
  3. Report both and locate MIMIC on the Cancer gamma scale.

Run with the clvenv Python:
    /opt/homebrew/anaconda3/envs/clvenv/bin/python e1_mimic_propensity.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


MIMIC_DATA = Path(
    "/Users/anisiomlacerda/code/target-counterfactual/"
    "results_remote/mimic_extract/all_hourly_data.h5"
)
OUT_PATH = Path(
    "/Users/anisiomlacerda/code/target-counterfactual/"
    "results_remote/e1_mimic_propensity_results.json"
)


# ---------------------------------------------------------------------------
# Part 1: MIMIC propensity AUC
# ---------------------------------------------------------------------------


def load_mimic_propensity_features(max_patients: int = 2000, random_seed: int = 100):
    """Return (X, y_vaso, y_vent) aligned at the hour level for up to max_patients."""
    print(f"Loading MIMIC HDF store from {MIMIC_DATA} ...")
    h5 = pd.HDFStore(str(MIMIC_DATA), "r")
    try:
        treatments_df = h5["/interventions"][["vaso", "vent"]]
        vitals_df = h5["/vitals_labs_mean"]
        static_df = h5["/patients"][["gender", "ethnicity", "age"]]
    finally:
        h5.close()

    # Pandas multi-index: (subject_id, hadm_id, icustay_id, hours_in)
    # Drop intermediate levels.
    treatments_df = treatments_df.droplevel(["hadm_id", "icustay_id"])
    vitals_df = vitals_df.droplevel(["hadm_id", "icustay_id"])
    static_df = static_df.droplevel(["hadm_id", "icustay_id"])

    # vitals columns have a multi-level; take the top-level name only
    if isinstance(vitals_df.columns, pd.MultiIndex):
        vitals_df.columns = [c[0] if isinstance(c, tuple) else c for c in vitals_df.columns]

    # Drop columns that are all-NaN or entirely constant
    vitals_df = vitals_df.dropna(axis=1, how="all")
    vitals_df = vitals_df.ffill().bfill()
    vitals_df = vitals_df.fillna(0.0)

    # Select a subset of patients
    all_subjects = vitals_df.index.get_level_values("subject_id").unique()
    rng = np.random.default_rng(random_seed)
    chosen = rng.choice(
        all_subjects,
        size=min(max_patients, len(all_subjects)),
        replace=False,
    )
    vitals_df = vitals_df.loc[vitals_df.index.get_level_values("subject_id").isin(chosen)]
    treatments_df = treatments_df.loc[
        treatments_df.index.get_level_values("subject_id").isin(chosen)
    ]
    static_df = static_df.loc[static_df.index.get_level_values("subject_id").isin(chosen)]

    # Align treatments with vitals (inner join on index)
    aligned = vitals_df.join(treatments_df, how="inner")

    # One-hot encode statics then broadcast to each hour
    static_one_hot = pd.get_dummies(static_df, columns=["gender", "ethnicity"], drop_first=True)
    static_one_hot["age"] = (
        static_one_hot["age"] - static_one_hot["age"].mean()
    ) / static_one_hot["age"].std()

    aligned = aligned.join(static_one_hot, on="subject_id", how="inner")

    # Split into X and y. Treatment is vaso / vent at the CURRENT hour.
    y_vaso = aligned["vaso"].astype(int).values
    y_vent = aligned["vent"].astype(int).values

    feature_cols = [c for c in aligned.columns if c not in ("vaso", "vent")]
    X = aligned[feature_cols].astype(float)
    X = (X - X.mean()) / (X.std().replace(0, 1.0))
    X = X.fillna(0.0)

    print(
        f"  aligned rows={len(aligned)}, features={len(feature_cols)}, "
        f"vaso rate={y_vaso.mean():.3f}, vent rate={y_vent.mean():.3f}"
    )
    return X.values, y_vaso, y_vent, feature_cols


def mimic_propensity_auc(X, y, label: str):
    """Fit a logistic regression and return the test-set AUC."""
    if y.sum() < 10 or (len(y) - y.sum()) < 10:
        print(f"  [{label}] skipping — insufficient positive/negative examples.")
        return None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, probs)
    print(f"  [{label}] AUC = {auc:.4f} (n_train={len(y_tr)}, n_test={len(y_te)})")
    return float(auc)


# ---------------------------------------------------------------------------
# Part 2: Cancer simulator propensity AUC (analytical + MC)
# ---------------------------------------------------------------------------


def cancer_propensity_auc(gamma: float, n_samples: int = 100_000, random_seed: int = 0):
    """
    Compute the AUC of the Cancer-simulator treatment-propensity model
        logit(P(T=1|d)) = (gamma / D_MAX) * (d - D_MAX / 2)
    under a realistic distribution of d in [0, D_MAX].

    Because AUC of logistic(P(T=1|X)) is invariant to the choice of scale/shift
    on X, we work in normalized units u = (d - D_MAX/2) / D_MAX in [-0.5, 0.5].
    The logit is then gamma * u. We sample u uniformly over the full range.
    """
    rng = np.random.default_rng(random_seed)
    u = rng.uniform(-0.5, 0.5, size=n_samples)
    logit = gamma * u
    prob = 1.0 / (1.0 + np.exp(-logit))
    t = rng.binomial(1, prob)
    # Fit a logistic model on u -> t and report AUC.
    if t.sum() == 0 or t.sum() == n_samples:
        return None
    X = u.reshape(-1, 1)
    X_tr, X_te, t_tr, t_te = train_test_split(
        X, t, test_size=0.3, random_state=42, stratify=t
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, t_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(t_te, probs)
    return float(auc)


def cancer_propensity_auc_realistic_dist(gamma: float, n_samples: int = 100_000):
    """
    Same as above but sample u from a truncated-normal distribution centered
    at 0 with std 0.25, truncated to [-0.5, 0.5]. This better matches how
    tumor diameters evolve in the simulator's Gompertz dynamics — most
    patients hover near mid-range, not at the extremes.
    """
    from scipy.stats import truncnorm

    a, b = (-0.5 - 0) / 0.25, (0.5 - 0) / 0.25
    u = truncnorm.rvs(a, b, loc=0, scale=0.25, size=n_samples, random_state=0)
    logit = gamma * u
    prob = 1.0 / (1.0 + np.exp(-logit))
    rng = np.random.default_rng(0)
    t = rng.binomial(1, prob)
    if t.sum() == 0 or t.sum() == n_samples:
        return None
    X = u.reshape(-1, 1)
    X_tr, X_te, t_tr, t_te = train_test_split(
        X, t, test_size=0.3, random_state=42, stratify=t
    )
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(X_tr, t_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(t_te, probs)
    return float(auc)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    print("=" * 70)
    print("E1 — MIMIC vs. Cancer propensity AUC")
    print("=" * 70)

    # --- Cancer ---
    print("\nCancer simulator (analytic + MC, uniform diameter):")
    cancer_uniform = {}
    for gamma in [1.0, 2.0, 3.0, 4.0]:
        auc = cancer_propensity_auc(gamma)
        cancer_uniform[gamma] = auc
        print(f"  gamma = {gamma:.1f}  ->  AUC = {auc:.4f}")

    print("\nCancer simulator (analytic + MC, truncated-normal diameter):")
    cancer_truncnorm = {}
    for gamma in [1.0, 2.0, 3.0, 4.0]:
        auc = cancer_propensity_auc_realistic_dist(gamma)
        cancer_truncnorm[gamma] = auc
        print(f"  gamma = {gamma:.1f}  ->  AUC = {auc:.4f}")

    # --- MIMIC ---
    print("\nMIMIC-III (vaso / vent propensity from vitals + statics):")
    try:
        X, y_vaso, y_vent, feature_cols = load_mimic_propensity_features(max_patients=2000)
        vaso_auc = mimic_propensity_auc(X, y_vaso, "vaso")
        vent_auc = mimic_propensity_auc(X, y_vent, "vent")

        # Univariate sanity check — pick the single most informative vital
        # for each treatment, fit logistic regression on it alone, and report.
        # This is the apples-to-apples comparison with Cancer's univariate
        # diameter -> treatment propensity.
        print("\n  [univariate sanity check] best single-feature AUC for vaso/vent:")
        univariate = {"vaso": {}, "vent": {}}
        for feat_idx, feat_name in enumerate(feature_cols):
            for label, y in [("vaso", y_vaso), ("vent", y_vent)]:
                if y.sum() < 10 or (len(y) - y.sum()) < 10:
                    continue
                Xi = X[:, feat_idx].reshape(-1, 1)
                X_tr, X_te, y_tr, y_te = train_test_split(
                    Xi, y, test_size=0.3, random_state=42, stratify=y
                )
                clf = LogisticRegression(max_iter=200, solver="lbfgs")
                clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_te)[:, 1]
                auc = roc_auc_score(y_te, probs)
                univariate[label][feat_name] = float(auc)
        for label in ("vaso", "vent"):
            top5 = sorted(univariate[label].items(), key=lambda x: -x[1])[:5]
            print(f"    {label} top-5 single-feature AUCs:")
            for name, auc in top5:
                print(f"      {auc:.4f}  {name}")
    except Exception as e:
        print(f"  FAILED to load MIMIC: {e!r}")
        vaso_auc = None
        vent_auc = None
        feature_cols = []
        univariate = {}

    # --- Save ---
    out = {
        "cancer_uniform_auc_by_gamma": cancer_uniform,
        "cancer_truncnorm_auc_by_gamma": cancer_truncnorm,
        "mimic_vaso_auc_multivariate": vaso_auc,
        "mimic_vent_auc_multivariate": vent_auc,
        "mimic_n_features": len(feature_cols),
        "mimic_feature_names": feature_cols,
        "mimic_univariate_aucs": univariate if "univariate" in dir() else {},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nWrote results to {OUT_PATH}")


if __name__ == "__main__":
    main()
