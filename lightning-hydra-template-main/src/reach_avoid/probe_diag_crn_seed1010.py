#!/usr/bin/env python3
"""Appendix diagnostic: per-patient decoded/oracle diffs for CRN seed 1010.

The CRN full sweep reported rho_signed = +6.374 for seed 1010. That is the
largest magnitude in the entire Phase 1 study and is suspicious — it could be
driven by one extreme patient dominating a 100-patient mean. This script
reproduces the rho computation for that specific (baseline, seed) and dumps
the per-patient decoded_diff and oracle_diff so we can inspect the distribution
directly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

for p in ("/root/VCIP", "/root/VCIP/src", "."):
    if p not in sys.path:
        sys.path.insert(0, p)

from probe_action_invariance_v1b_crn import (
    load_crn, const_action_sequence, decode_terminal_crn,
    unscale_cv, oracle_terminal_cv, TAU,
)
from src.data.cip_dataset import CIPDataset, get_dataloader


def main():
    encoder, decoder, dsc = load_crn(seed=1010, gamma=4)
    scaling_params = dsc.train_scaling_params
    a0 = const_action_sequence((0.0, 0.0), TAU)
    a1 = const_action_sequence((1.0, 1.0), TAU)

    cfg = decoder.config
    dataloader = get_dataloader(CIPDataset(dsc.val_f.data, cfg), batch_size=1, shuffle=False)

    rows = []
    for i, batch in enumerate(dataloader):
        if i >= 100:
            break
        H_t, targets = batch
        for k in H_t:
            H_t[k] = H_t[k].to("cuda")
        for k in targets:
            targets[k] = targets[k].to("cuda")
        Y_targets = targets["outputs"][:, :TAU, :]

        y0 = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a0)
        y1 = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a1)
        dec_diff = unscale_cv(y1, scaling_params) - unscale_cv(y0, scaling_params)
        orac_diff = (oracle_terminal_cv(dsc, H_t, a1, scaling_params)
                     - oracle_terminal_cv(dsc, H_t, a0, scaling_params))
        ratio = dec_diff / orac_diff if abs(orac_diff) > 1e-4 else float("nan")
        rows.append({
            "patient": i,
            "decoded_diff": dec_diff,
            "oracle_diff": orac_diff,
            "signed_ratio": ratio,
            "right_sign": bool((dec_diff * orac_diff) > 0),
        })

    dec_arr = np.array([r["decoded_diff"] for r in rows])
    orac_arr = np.array([r["oracle_diff"] for r in rows])
    ratios = np.array([r["signed_ratio"] for r in rows if not np.isnan(r["signed_ratio"])])

    summary = {
        "baseline": "CRN",
        "seed": 1010,
        "n_patients": len(rows),
        "mean_decoded_diff": float(dec_arr.mean()),
        "mean_oracle_diff": float(orac_arr.mean()),
        "rho_signed_aggregate": float(dec_arr.mean() / orac_arr.mean()),
        "per_patient_median_signed": float(np.median(ratios)),
        "per_patient_mean_signed": float(np.mean(ratios)),
        "per_patient_wrong_sign_frac": float(np.mean(ratios < 0)),
        "decoded_diff_min": float(dec_arr.min()),
        "decoded_diff_max": float(dec_arr.max()),
        "decoded_diff_p1": float(np.percentile(dec_arr, 1)),
        "decoded_diff_p99": float(np.percentile(dec_arr, 99)),
        "trimmed_mean_decoded_5pct": float(np.mean(sorted(dec_arr)[5:-5])),
        "rho_signed_trimmed_5pct": float(
            np.mean(sorted(dec_arr)[5:-5]) / np.mean(sorted(orac_arr)[5:-5])
        ),
    }

    out = {"summary": summary, "per_patient": rows}
    out_path = Path("/root/phase1b_out/crn_seed1010_diagnostic.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"\n[wrote] {out_path}")


if __name__ == "__main__":
    main()
