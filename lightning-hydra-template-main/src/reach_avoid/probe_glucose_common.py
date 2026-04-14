"""Shared helpers for the E4 glucose wrong-sign probes.

These functions are dataset-specific (glucose) and are reused by the
per-baseline probe wrappers:

    probe_e4_vcip_glucose.py
    probe_e4_crn_glucose.py
    probe_e4_ct_glucose.py
    probe_e4_rmsn_glucose.py
    probe_e4_actin_glucose.py

Design note: the Cancer probes use a fixed (a0, a1) = ((0,0), (1,1)) contrast.
Glucose insulin is 1-dimensional and doses are per-patient (depend on body
weight), so a fixed normalized contrast would be biased. Instead, for each
test patient we pick the minimum-mean and maximum-mean insulin sequences from
the 100 pre-generated counterfactual candidates in test_cf_tau6.pkl. This
yields a per-patient "low insulin" vs "high insulin" contrast whose ground-truth
sign is known (high insulin should lower glucose, so oracle delta < 0).

This keeps the wrong-sign logic directly comparable to Cancer: a model is
"wrong-signed" if its decoded delta has the opposite sign from the oracle
delta. The per-patient contrasts are per-patient instead of fixed, but the
interpretation (fraction of patients whose directional prediction is flipped)
is the same.

Run context: this module is imported by per-baseline probe scripts on the
remote instance (/root/VCIP/). All file paths are remote-absolute.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import torch


GLUCOSE_DATA_DIR_DEFAULT = "/root/VCIP/glucose_data"
TAU_DEFAULT = 6


def load_glucose_cf_oracle(data_dir: str = GLUCOSE_DATA_DIR_DEFAULT,
                           gamma: int = 4,
                           tau: int = TAU_DEFAULT):
    """Load the pre-generated counterfactual glucose oracle for a given tau.

    Returns a dict with:
        all_sequences: ndarray (N, K, tau)           — insulin sequences (normalized, as in training)
        true_glucose_trajectories: ndarray (N, K, tau) — oracle glucose (in mg/dL, unscaled)
        branch_points: ndarray (N,)                    — time-step indices

    Note: the glucose CF data was generated with the factual simulator at a
    patient-specific branch point. The "sequences" stored here are the raw
    insulin doses in mU/min — NOT the normalized training-space treatments.
    The caller must scale them to normalized space before feeding the decoder.
    """
    path = Path(data_dir) / f"gamma_{gamma}" / f"test_cf_tau{tau}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing glucose CF pickle: {path}")
    with open(path, "rb") as f:
        cf = pickle.load(f)
    return cf


def load_glucose_scaling(data_dir: str = GLUCOSE_DATA_DIR_DEFAULT, gamma: int = 4):
    """Load the glucose-specific scaling parameters (means, stds)."""
    path = Path(data_dir) / f"gamma_{gamma}" / "scaling.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing glucose scaling.pkl: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def unscale_glucose(g_scaled: float, scaling: dict) -> float:
    """Convert normalized glucose output back to mg/dL."""
    return float(g_scaled) * float(scaling["glucose_std"]) + float(scaling["glucose_mean"])


def scale_insulin(insulin_raw, scaling: dict):
    """Convert raw insulin (mU/min) to the normalized training space.

    Accepts scalar, 1-D, 2-D, or 3-D arrays. Returns same shape.
    """
    mean = float(scaling["insulin_mean"])
    std = float(scaling["insulin_std"]) or 1.0
    return (np.asarray(insulin_raw) - mean) / std


def pick_contrast_candidates(cf, i: int):
    """For patient i, pick the (low_insulin_idx, high_insulin_idx) candidate pair.

    Returns:
        (j_low, j_high, insulin_low, insulin_high, glucose_low, glucose_high)

    insulin_low / insulin_high are (tau,) arrays in RAW insulin units (mU/min).
    glucose_low / glucose_high are (tau,) arrays in RAW glucose units (mg/dL).
    The caller is responsible for scaling insulin to normalized training space
    before feeding the model.
    """
    seqs = cf["all_sequences"][i]                  # (K, tau) raw insulin
    trajs = cf["true_glucose_trajectories"][i]     # (K, tau) raw glucose
    seq_means = seqs.mean(axis=1)
    j_low = int(np.argmin(seq_means))
    j_high = int(np.argmax(seq_means))
    return j_low, j_high, seqs[j_low], seqs[j_high], trajs[j_low], trajs[j_high]


def random_contrast_pair(cf, i: int, rng: np.random.Generator):
    """For patient i, pick two random distinct candidate indices and return
    their raw insulin sequences and oracle glucose trajectories.

    Used by the Delta_Y / action-dispersion computation.
    """
    seqs = cf["all_sequences"][i]
    trajs = cf["true_glucose_trajectories"][i]
    K = seqs.shape[0]
    j1, j2 = rng.choice(K, size=2, replace=False)
    return int(j1), int(j2), seqs[j1], seqs[j2], trajs[j1], trajs[j2]


def const_action_sequence_1d(a_value: float, tau: int, batch_size: int = 1,
                               device: str = "cpu") -> torch.Tensor:
    """1-D constant action tensor — insulin version (shape: batch, tau, 1)."""
    a = torch.tensor([a_value], dtype=torch.float32, device=device)
    return a.view(1, 1, 1).expand(batch_size, tau, 1).contiguous()


def sequence_to_tensor(a_seq_1d: np.ndarray, batch_size: int = 1,
                       device: str = "cpu") -> torch.Tensor:
    """Convert a 1-D numpy insulin sequence (tau,) into a (batch, tau, 1) torch tensor."""
    a_t = torch.tensor(a_seq_1d, dtype=torch.float32, device=device).view(1, -1, 1)
    return a_t.expand(batch_size, -1, -1).contiguous()


def summary_from_per_patient(per_patient_ratios: np.ndarray) -> dict:
    """Collapse per-patient decoded/oracle ratios to a summary dict."""
    if len(per_patient_ratios) == 0:
        return {
            "per_patient_median_signed": float("nan"),
            "per_patient_mean_signed": float("nan"),
            "per_patient_wrong_sign_frac": float("nan"),
            "n_patients_with_nonzero_oracle": 0,
        }
    return {
        "per_patient_median_signed": float(np.median(per_patient_ratios)),
        "per_patient_mean_signed": float(np.mean(per_patient_ratios)),
        "per_patient_wrong_sign_frac": float(np.mean(per_patient_ratios < 0)),
        "n_patients_with_nonzero_oracle": int(len(per_patient_ratios)),
    }
