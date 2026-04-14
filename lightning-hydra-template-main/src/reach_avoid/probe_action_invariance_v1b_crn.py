#!/usr/bin/env python3
"""Phase 1b (CRN only): sign-flip universality check.

Phase 1a found that VCIP's decoder predicts treatment effects with the wrong
sign across all 5 training seeds on Cancer (E[decoded Δ] > 0, E[oracle Δ] < 0).
The next question is whether this is a property of VCIP's VAE decoder or a
property of the training data / evaluation setup itself — i.e., does a very
different architecture (CRN's balanced-representation LSTM) show the same sign
flip?

This script loads trained CRN encoder+decoder checkpoints and computes:

    rho_signed(f) = E[f_hat(x, a1) - f_hat(x, a0)] / E[Y*(x, a1) - Y*(x, a0)]

with (a0, a1) = ((0, 0), (1, 1)) applied constantly over tau timesteps — the
same contrast as Phase 1a so results are directly comparable.

Decoder is deterministic, so we do not compute KL. Instead we report the
normalized action-conditional squared distance ΔŶ:

    Delta_Y(f) = E_x E_{(a, a')}[ ||f_hat(x, a) - f_hat(x, a')||^2 / sigma_Y^2 ]

Usage (remote):
    source /root/vcip_env/bin/activate
    cd /root/VCIP
    python3 /root/probe_action_invariance_v1b_crn.py --gamma 4 --seed 10 --max-patients 5
    python3 /root/probe_action_invariance_v1b_crn.py --gamma 4 --all-seeds --max-patients 100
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


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
N_PAIRS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_crn(seed: int, gamma: int):
    """Load CRN encoder + decoder from the training-time hydra config."""
    hydra_cfg_path = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
                      f"CRN/train/True/.hydra/config.yaml")
    if not os.path.exists(hydra_cfg_path):
        raise FileNotFoundError(f"Missing CRN hydra config: {hydra_cfg_path}")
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
    # CRN was trained with process_data_encoder (2D static_features); do NOT
    # call repeat_static here since it assumes VCIP's process_data_multi layout.

    args.model.dim_outcomes = dataset_collection.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dataset_collection.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = (dataset_collection.train_f.data["vitals"].shape[-1]
                             if dataset_collection.has_vitals else 0)
    args.model.dim_static_features = dataset_collection.train_f.data["static_features"].shape[-1]

    encoder = instantiate(args.model.encoder, args, dataset_collection, _recursive_=False)
    enc_ckpt = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
                f"CRN/train/True/models/{seed}/encoder.ckpt")
    encoder.load_state_dict(torch.load(enc_ckpt, map_location=DEVICE, weights_only=False))
    encoder.to(DEVICE).eval()

    decoder = instantiate(args.model.decoder, args, encoder, dataset_collection, _recursive_=False)
    dec_ckpt = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
                f"CRN/train/True/models/{seed}/decoder.ckpt")
    decoder.load_state_dict(torch.load(dec_ckpt, map_location=DEVICE, weights_only=False))
    decoder.to(DEVICE).eval()
    decoder.tau = TAU
    decoder.config.exp.tau = TAU

    return encoder, decoder, dataset_collection


def decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_seq):
    """Run CRN decoder along a_seq and return scalar terminal outcome (scaled)."""
    with torch.no_grad():
        last_out = decoder.get_predictions_after_tau_steps(
            H_t, Y_targets, a_seq, encoder=encoder)
        return float(last_out.detach().cpu().flatten()[0])


def const_action_sequence(a_vec, tau, batch_size=1):
    a = torch.tensor(a_vec, dtype=torch.float32, device=DEVICE)
    return a.view(1, 1, -1).expand(batch_size, tau, -1).contiguous()


def unscale_cv(cv_scaled, scaling_params):
    mean = float(scaling_params[0]["cancer_volume"])
    std = float(scaling_params[1]["cancer_volume"])
    return cv_scaled * std + mean


def oracle_terminal_cv(dataset_collection, H_t, a_seq, scaling_params):
    sim_result = dataset_collection.val_f.simulate_output_after_actions(
        H_t, a_seq, scaling_params, return_trajectory=True)
    cv_traj = sim_result["cancer_volume_trajectory"]
    return float(cv_traj[0, -1])


def compute_rho_crn(encoder, decoder, dsc, scaling_params, max_patients):
    a0 = const_action_sequence((0.0, 0.0), TAU)
    a1 = const_action_sequence((1.0, 1.0), TAU)

    data = dsc.val_f.data
    cfg = decoder.config
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)

    decoded_diffs, oracle_diffs = [], []
    for i, batch in enumerate(dataloader):
        if i >= max_patients:
            break
        H_t, targets = batch
        for k in H_t:
            H_t[k] = H_t[k].to(DEVICE)
        for k in targets:
            targets[k] = targets[k].to(DEVICE)
        Y_targets = targets["outputs"][:, :TAU, :]

        y0 = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a0)
        y1 = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a1)
        decoded_diffs.append(unscale_cv(y1, scaling_params)
                             - unscale_cv(y0, scaling_params))

        oy0 = oracle_terminal_cv(dsc, H_t, a0, scaling_params)
        oy1 = oracle_terminal_cv(dsc, H_t, a1, scaling_params)
        oracle_diffs.append(oy1 - oy0)

    decoded_diffs = np.array(decoded_diffs)
    oracle_diffs = np.array(oracle_diffs)
    num = abs(decoded_diffs.mean())
    den = abs(oracle_diffs.mean())
    rho_unsigned = num / den if den > 1e-8 else float("nan")
    rho_signed = (decoded_diffs.mean() / oracle_diffs.mean()
                  if abs(oracle_diffs.mean()) > 1e-8 else float("nan"))
    per_patient = np.array([d / o for d, o in zip(decoded_diffs, oracle_diffs)
                            if abs(o) > 1e-4])
    return {
        "rho_unsigned": rho_unsigned,
        "rho_signed": rho_signed,
        "per_patient_median_signed": (float(np.median(per_patient))
                                      if len(per_patient) else float("nan")),
        "per_patient_mean_signed": (float(np.mean(per_patient))
                                    if len(per_patient) else float("nan")),
        "per_patient_wrong_sign_frac": (float(np.mean(per_patient < 0))
                                        if len(per_patient) else float("nan")),
        "decoded_mean_diff": float(decoded_diffs.mean()),
        "oracle_mean_diff": float(oracle_diffs.mean()),
        "n_patients": len(decoded_diffs),
    }


def compute_delta_y_crn(encoder, decoder, dsc, scaling_params, max_patients, n_pairs, seed):
    rng = np.random.default_rng(seed)
    data = dsc.val_f.data
    cfg = decoder.config
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)

    # Get outcome variance from val set for normalization
    Y_all = data["outputs"].reshape(-1)
    Y_var = float(np.var(Y_all[Y_all != 0]))
    if Y_var < 1e-8:
        Y_var = 1.0

    per_patient = []
    for i, batch in enumerate(dataloader):
        if i >= max_patients:
            break
        H_t, targets = batch
        for k in H_t:
            H_t[k] = H_t[k].to(DEVICE)
        for k in targets:
            targets[k] = targets[k].to(DEVICE)
        Y_targets = targets["outputs"][:, :TAU, :]

        diffs = []
        for _ in range(n_pairs):
            a = rng.uniform(0.0, 1.0, size=(TAU, 2))
            ap = rng.uniform(0.0, 1.0, size=(TAU, 2))
            a_t = torch.tensor(a, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            ap_t = torch.tensor(ap, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            ya = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_t)
            yp = decode_terminal_crn(encoder, decoder, H_t, Y_targets, ap_t)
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


def sanity_reachability(encoder, decoder, dsc, scaling_params):
    data = dsc.val_f.data
    cfg = decoder.config
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)
    H_t, targets = next(iter(dataloader))
    for k in H_t:
        H_t[k] = H_t[k].to(DEVICE)
    for k in targets:
        targets[k] = targets[k].to(DEVICE)
    Y_targets = targets["outputs"][:, :TAU, :]

    regimes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    decoded, oracle = {}, {}
    for r in regimes:
        a_seq = const_action_sequence(r, TAU)
        y = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_seq)
        decoded[str(r)] = unscale_cv(y, scaling_params)
        oracle[str(r)] = oracle_terminal_cv(dsc, H_t, a_seq, scaling_params)

    dec_range = max(decoded.values()) - min(decoded.values())
    orac_range = max(oracle.values()) - min(oracle.values())
    return {
        "decoded_by_regime": decoded,
        "oracle_by_regime": oracle,
        "decoded_range": float(dec_range),
        "oracle_range": float(orac_range),
        "reachable": bool(dec_range > 1e-4),
    }


def run_one_seed(seed, gamma, max_patients, out_dir, n_pairs=N_PAIRS):
    t0 = time.time()
    encoder, decoder, dsc = load_crn(seed, gamma)
    scaling_params = dsc.train_scaling_params

    print(f"\n[seed={seed}] sanity: treatment reachability")
    sanity = sanity_reachability(encoder, decoder, dsc, scaling_params)
    print(f"  decoded_range={sanity['decoded_range']:.4f} "
          f"oracle_range={sanity['oracle_range']:.4f}")

    print(f"[seed={seed}] computing rho on {max_patients} patients")
    rho_info = compute_rho_crn(encoder, decoder, dsc, scaling_params, max_patients)
    print(f"  rho_signed={rho_info['rho_signed']:.4f} "
          f"rho_unsigned={rho_info['rho_unsigned']:.4f} "
          f"E[dec_diff]={rho_info['decoded_mean_diff']:.3f} "
          f"E[orac_diff]={rho_info['oracle_mean_diff']:.3f}")

    print(f"[seed={seed}] computing Delta_Y on {max_patients} patients x {n_pairs} pairs")
    dy_info = compute_delta_y_crn(encoder, decoder, dsc, scaling_params,
                                    max_patients, n_pairs, seed)
    print(f"  delta_y_mean={dy_info['delta_y_mean']:.3e}")

    out = {
        "baseline": "CRN",
        "dataset": "cancer_sim_cont",
        "gamma": gamma,
        "seed": seed,
        "tau": TAU,
        "max_patients": max_patients,
        "sanity": sanity,
        "rho": rho_info,
        "delta_y": dy_info,
        "elapsed_sec": time.time() - t0,
    }
    out_path = Path(out_dir) / f"crn_gamma{gamma}_seed{seed}.json"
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
            results.append(run_one_seed(s, args.gamma, args.max_patients,
                                        args.out_dir, args.n_pairs))
        except Exception as e:
            print(f"[seed={s}] FAILED: {e}")
            import traceback
            traceback.print_exc()

    if len(results) > 1:
        summary = {
            "baseline": "CRN",
            "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_signed_mean": float(np.mean([r["rho"]["rho_signed"] for r in results])),
            "rho_signed_std": float(np.std([r["rho"]["rho_signed"] for r in results])),
            "rho_unsigned_mean": float(np.mean([r["rho"]["rho_unsigned"] for r in results])),
            "rho_unsigned_std": float(np.std([r["rho"]["rho_unsigned"] for r in results])),
            "delta_y_mean": float(np.mean([r["delta_y"]["delta_y_mean"] for r in results])),
            "delta_y_std": float(np.std([r["delta_y"]["delta_y_mean"] for r in results])),
            "wrong_sign_count": int(sum(1 for r in results if r["rho"]["rho_signed"] < 0)),
        }
        with open(Path(args.out_dir) / f"crn_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== Phase 1b CRN summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
