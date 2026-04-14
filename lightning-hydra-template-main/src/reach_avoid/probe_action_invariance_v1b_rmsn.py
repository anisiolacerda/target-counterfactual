#!/usr/bin/env python3
"""Phase 1b (RMSN): extend action-invariance probe to Recurrent Marginal
Structural Networks.

RMSN has a 4-checkpoint training pipeline:
    propensity_treatment.ckpt   (numerator)
    propensity_history.ckpt     (denominator)
    encoder.ckpt
    decoder.ckpt

Forward for tau-step-ahead prediction reuses the same
time_varying_model.get_predictions_after_tau_steps(..., encoder=encoder) branch
that CRN uses — with the RMSN-name check inside that function selecting the
RMSN-specific encoder call. So the only thing that differs from the CRN probe
is the loading sequence.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from hydra.utils import instantiate

for p in ("/root/VCIP", "/root/VCIP/src", "."):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data.cancer_sim_cont.dataset import SyntheticCancerDatasetCollectionCont
from src.utils.utils import set_seed, to_float, repeat_static
from src.data.cip_dataset import CIPDataset, get_dataloader

OmegaConf.register_new_resolver("sum", lambda x, y: x + y, replace=True)


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
N_PAIRS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_rmsn(seed: int, gamma: int):
    hydra_cfg_path = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
                      f"RMSN/train/True/.hydra/config.yaml")
    args = OmegaConf.load(hydra_cfg_path)
    args.exp.seed = seed
    args.exp.logging = False
    set_seed(seed)

    dataset_collection = SyntheticCancerDatasetCollectionCont(
        chemo_coeff=gamma, radio_coeff=gamma,
        num_patients={"train": 1000, "val": 100, "test": 100},
        seed=seed, window_size=15, max_seq_length=60,
        projection_horizon=5, lag=0,
        cf_seq_mode="sliding_treatment", treatment_mode="continuous",
    )
    dataset_collection.process_data_encoder()
    dataset_collection = to_float(dataset_collection)
    # RMSN used process_data_encoder (2D static); do NOT call repeat_static.

    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = (dataset_collection.train_f.data["vitals"].shape[-1]
                             if dataset_collection.has_vitals else 0)
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]

    base = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
            f"RMSN/train/True/models/{seed}")

    prop_t = instantiate(args.model.propensity_treatment, args, dataset_collection, _recursive_=False)
    prop_t.load_state_dict(torch.load(f"{base}/propensity_treatment.ckpt",
                                      map_location=DEVICE, weights_only=False))
    prop_t.to(DEVICE).eval()

    prop_h = instantiate(args.model.propensity_history, args, dataset_collection, _recursive_=False)
    prop_h.load_state_dict(torch.load(f"{base}/propensity_history.ckpt",
                                      map_location=DEVICE, weights_only=False))
    prop_h.to(DEVICE).eval()

    encoder = instantiate(args.model.encoder, args, prop_t, prop_h, dataset_collection,
                          _recursive_=False)
    encoder.load_state_dict(torch.load(f"{base}/encoder.ckpt",
                                       map_location=DEVICE, weights_only=False))
    encoder.to(DEVICE).eval()

    decoder = instantiate(args.model.decoder, args, encoder, dataset_collection, _recursive_=False)
    decoder.load_state_dict(torch.load(f"{base}/decoder.ckpt",
                                       map_location=DEVICE, weights_only=False))
    decoder.to(DEVICE).eval()
    decoder.tau = TAU
    decoder.config.exp.tau = TAU

    return encoder, decoder, dataset_collection


def decode_terminal(encoder, decoder, H_t, Y_targets, a_seq):
    with torch.no_grad():
        last = decoder.get_predictions_after_tau_steps(H_t, Y_targets, a_seq, encoder=encoder)
        return float(last.detach().cpu().flatten()[0])


def const_action_sequence(a_vec, tau, batch_size=1):
    a = torch.tensor(a_vec, dtype=torch.float32, device=DEVICE)
    return a.view(1, 1, -1).expand(batch_size, tau, -1).contiguous()


def unscale_cv(cv_scaled, scaling_params):
    mean = float(scaling_params[0]["cancer_volume"])
    std = float(scaling_params[1]["cancer_volume"])
    return cv_scaled * std + mean


def oracle_terminal(dsc, H_t, a_seq, scaling_params):
    r = dsc.val_f.simulate_output_after_actions(H_t, a_seq, scaling_params, return_trajectory=True)
    return float(r["cancer_volume_trajectory"][0, -1])


def compute_rho(encoder, decoder, dsc, scaling_params, max_patients):
    a0 = const_action_sequence((0.0, 0.0), TAU)
    a1 = const_action_sequence((1.0, 1.0), TAU)
    data = dsc.val_f.data
    cfg = decoder.config
    dl = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)
    dec_diffs, orac_diffs = [], []
    for i, batch in enumerate(dl):
        if i >= max_patients:
            break
        H_t, targets = batch
        for k in H_t: H_t[k] = H_t[k].to(DEVICE)
        for k in targets: targets[k] = targets[k].to(DEVICE)
        Y_targets = targets["outputs"][:, :TAU, :]

        y0 = decode_terminal(encoder, decoder, H_t, Y_targets, a0)
        y1 = decode_terminal(encoder, decoder, H_t, Y_targets, a1)
        dec_diffs.append(unscale_cv(y1, scaling_params) - unscale_cv(y0, scaling_params))
        orac_diffs.append(oracle_terminal(dsc, H_t, a1, scaling_params)
                          - oracle_terminal(dsc, H_t, a0, scaling_params))

    dec_diffs = np.array(dec_diffs)
    orac_diffs = np.array(orac_diffs)
    num = abs(dec_diffs.mean())
    den = abs(orac_diffs.mean())
    per_patient_signed = np.array([d / o for d, o in zip(dec_diffs, orac_diffs) if abs(o) > 1e-4])
    return {
        "rho_unsigned": num / den if den > 1e-8 else float("nan"),
        "rho_signed": dec_diffs.mean() / orac_diffs.mean() if abs(orac_diffs.mean()) > 1e-8 else float("nan"),
        "decoded_mean_diff": float(dec_diffs.mean()),
        "oracle_mean_diff": float(orac_diffs.mean()),
        "per_patient_median_signed": float(np.median(per_patient_signed)) if len(per_patient_signed) else float("nan"),
        "per_patient_wrong_sign_frac": float(np.mean(per_patient_signed < 0)) if len(per_patient_signed) else float("nan"),
        "n_patients": len(dec_diffs),
    }


def compute_delta_y(encoder, decoder, dsc, scaling_params, max_patients, n_pairs, seed):
    rng = np.random.default_rng(seed)
    data = dsc.val_f.data
    cfg = decoder.config
    dl = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)
    Y_all = data["outputs"].reshape(-1)
    Y_var = float(np.var(Y_all[Y_all != 0])) or 1.0
    per_patient = []
    for i, batch in enumerate(dl):
        if i >= max_patients:
            break
        H_t, targets = batch
        for k in H_t: H_t[k] = H_t[k].to(DEVICE)
        for k in targets: targets[k] = targets[k].to(DEVICE)
        Y_targets = targets["outputs"][:, :TAU, :]
        diffs = []
        for _ in range(n_pairs):
            a = torch.tensor(rng.uniform(0, 1, size=(TAU, 2)), dtype=torch.float32, device=DEVICE).unsqueeze(0)
            ap = torch.tensor(rng.uniform(0, 1, size=(TAU, 2)), dtype=torch.float32, device=DEVICE).unsqueeze(0)
            ya = decode_terminal(encoder, decoder, H_t, Y_targets, a)
            yp = decode_terminal(encoder, decoder, H_t, Y_targets, ap)
            diffs.append((ya - yp) ** 2 / Y_var)
        per_patient.append(float(np.mean(diffs)))
    per_patient = np.array(per_patient)
    return {
        "delta_y_mean": float(per_patient.mean()),
        "delta_y_std": float(per_patient.std()),
        "delta_y_median": float(np.median(per_patient)),
        "Y_var": Y_var,
        "n_patients": len(per_patient),
        "n_pairs_per_patient": n_pairs,
    }


def run_one_seed(seed, gamma, max_patients, out_dir, n_pairs=N_PAIRS):
    t0 = time.time()
    encoder, decoder, dsc = load_rmsn(seed, gamma)
    scaling_params = dsc.train_scaling_params

    print(f"\n[seed={seed}] rho on {max_patients} patients")
    rho_info = compute_rho(encoder, decoder, dsc, scaling_params, max_patients)
    print(f"  rho_signed={rho_info['rho_signed']:.4f} "
          f"median_signed={rho_info['per_patient_median_signed']:.4f} "
          f"wrong_sign_frac={rho_info['per_patient_wrong_sign_frac']:.2f} "
          f"E[dec]={rho_info['decoded_mean_diff']:.3f} "
          f"E[orac]={rho_info['oracle_mean_diff']:.3f}")

    print(f"[seed={seed}] Delta_Y ({max_patients}x{n_pairs})")
    dy_info = compute_delta_y(encoder, decoder, dsc, scaling_params, max_patients, n_pairs, seed)
    print(f"  delta_y_mean={dy_info['delta_y_mean']:.3e}")

    out = {
        "baseline": "RMSN", "dataset": "cancer_sim_cont", "gamma": gamma,
        "seed": seed, "tau": TAU, "max_patients": max_patients,
        "rho": rho_info, "delta_y": dy_info, "elapsed_sec": time.time() - t0,
    }
    out_path = Path(out_dir) / f"rmsn_gamma{gamma}_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[seed={seed}] wrote {out_path} ({out['elapsed_sec']:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all-seeds", action="store_true")
    ap.add_argument("--max-patients", type=int, default=100)
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--out-dir", type=str, default="/root/phase1b_out")
    args = ap.parse_args()

    seeds = SEEDS_DEFAULT if args.all_seeds else [args.seed]
    if seeds == [None]:
        raise SystemExit("pass --seed N or --all-seeds")

    results = []
    for s in seeds:
        try:
            results.append(run_one_seed(s, args.gamma, args.max_patients, args.out_dir, args.n_pairs))
        except Exception as e:
            print(f"[seed={s}] FAILED: {e}")
            import traceback; traceback.print_exc()

    if len(results) > 1:
        summary = {
            "baseline": "RMSN", "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_signed_mean": float(np.mean([r["rho"]["rho_signed"] for r in results])),
            "rho_signed_std": float(np.std([r["rho"]["rho_signed"] for r in results])),
            "median_signed_across_seeds": float(np.median([r["rho"]["per_patient_median_signed"] for r in results])),
            "mean_wrong_sign_frac_across_seeds": float(np.mean([r["rho"]["per_patient_wrong_sign_frac"] for r in results])),
            "delta_y_mean": float(np.mean([r["delta_y"]["delta_y_mean"] for r in results])),
            "delta_y_std": float(np.std([r["delta_y"]["delta_y_mean"] for r in results])),
            "wrong_sign_seed_count": int(sum(1 for r in results if r["rho"]["rho_signed"] < 0)),
        }
        with open(Path(args.out_dir) / f"rmsn_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== Phase 1b RMSN summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
