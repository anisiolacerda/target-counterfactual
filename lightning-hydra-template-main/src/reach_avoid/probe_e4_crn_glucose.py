#!/usr/bin/env python3
"""E4 — wrong-sign probe on CRN (glucose). See probe_glucose_common.py."""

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

from src.data.glucose import GlucoseDatasetCollection
from src.utils.utils import set_seed, to_float
from src.data.cip_dataset import CIPDataset, get_dataloader

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "probe_glucose_common",
    Path(__file__).parent / "probe_glucose_common.py",
)
_g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g)


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "CRN"
GLUCOSE_DATA_DIR = "/root/VCIP/glucose_data"


def load_crn_glucose(seed: int, gamma: int):
    hydra_cfg_path = (f"/root/VCIP/my_outputs/glucose_sim/22/coeff_{gamma}/"
                      f"{MODEL_NAME}/train/True/.hydra/config.yaml")
    if not os.path.exists(hydra_cfg_path):
        raise FileNotFoundError(f"Missing CRN glucose hydra config: {hydra_cfg_path}")
    args = OmegaConf.load(hydra_cfg_path)
    args.exp.seed = seed
    args.exp.logging = False
    set_seed(seed)

    dsc = GlucoseDatasetCollection(
        data_dir="glucose_data", gamma=gamma, seed=seed,
        projection_horizon=5, treatment_mode="continuous",
    )
    dsc.process_data_encoder()
    dsc = to_float(dsc)

    args.model.dim_outcomes = dsc.train_f.data["outputs"].shape[-1]
    args.model.dim_treatments = dsc.train_f.data["current_treatments"].shape[-1]
    args.model.dim_vitals = (dsc.train_f.data["vitals"].shape[-1]
                             if dsc.has_vitals else 0)
    args.model.dim_static_features = dsc.train_f.data["static_features"].shape[-1]

    encoder = instantiate(args.model.encoder, args, dsc, _recursive_=False)
    enc_ckpt = (f"/root/VCIP/my_outputs/glucose_sim/22/coeff_{gamma}/"
                f"{MODEL_NAME}/train/True/models/{seed}/encoder.ckpt")
    encoder.load_state_dict(torch.load(enc_ckpt, map_location=DEVICE, weights_only=False))
    encoder.to(DEVICE).eval()

    decoder = instantiate(args.model.decoder, args, encoder, dsc, _recursive_=False)
    dec_ckpt = (f"/root/VCIP/my_outputs/glucose_sim/22/coeff_{gamma}/"
                f"{MODEL_NAME}/train/True/models/{seed}/decoder.ckpt")
    decoder.load_state_dict(torch.load(dec_ckpt, map_location=DEVICE, weights_only=False))
    decoder.to(DEVICE).eval()
    decoder.tau = TAU
    decoder.config.exp.tau = TAU
    return encoder, decoder, dsc


def decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_seq):
    with torch.no_grad():
        last = decoder.get_predictions_after_tau_steps(
            H_t, Y_targets, a_seq, encoder=encoder)
        return float(last.detach().cpu().flatten()[0])


def run_probe(encoder, decoder, dsc, cf, scaling, max_patients):
    data = dsc.test_f.data
    dataloader = get_dataloader(CIPDataset(data, decoder.config), batch_size=1, shuffle=False)

    decoded_diffs, oracle_diffs = [], []
    per_patient_ratios = []
    for i, batch in enumerate(dataloader):
        if i >= max_patients:
            break
        H_t, targets = batch
        for k in H_t: H_t[k] = H_t[k].to(DEVICE)
        for k in targets: targets[k] = targets[k].to(DEVICE)
        Y_targets = targets["outputs"][:, :TAU, :]

        _, _, ins_low_raw, ins_high_raw, g_low, g_high = _g.pick_contrast_candidates(cf, i)
        a_low = _g.sequence_to_tensor(_g.scale_insulin(ins_low_raw, scaling), device=DEVICE)
        a_high = _g.sequence_to_tensor(_g.scale_insulin(ins_high_raw, scaling), device=DEVICE)

        y_low_scaled = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_low)
        y_high_scaled = decode_terminal_crn(encoder, decoder, H_t, Y_targets, a_high)
        decoded_diffs.append(_g.unscale_glucose(y_high_scaled, scaling)
                             - _g.unscale_glucose(y_low_scaled, scaling))
        oracle_diffs.append(float(g_high[-1]) - float(g_low[-1]))
        if abs(oracle_diffs[-1]) > 1e-4:
            per_patient_ratios.append(decoded_diffs[-1] / oracle_diffs[-1])

    decoded_diffs = np.array(decoded_diffs)
    oracle_diffs = np.array(oracle_diffs)
    per_patient_ratios = np.array(per_patient_ratios)
    summary = _g.summary_from_per_patient(per_patient_ratios)
    return {
        **summary,
        "rho_signed": (decoded_diffs.mean() / oracle_diffs.mean()
                       if abs(oracle_diffs.mean()) > 1e-8 else float("nan")),
        "rho_unsigned": (abs(decoded_diffs.mean()) / abs(oracle_diffs.mean())
                         if abs(oracle_diffs.mean()) > 1e-8 else float("nan")),
        "decoded_mean_diff": float(decoded_diffs.mean()),
        "oracle_mean_diff": float(oracle_diffs.mean()),
        "n_patients_scored": len(decoded_diffs),
    }


def run_one_seed(seed, gamma, max_patients, out_dir):
    t0 = time.time()
    encoder, decoder, dsc = load_crn_glucose(seed, gamma)
    cf = _g.load_glucose_cf_oracle(GLUCOSE_DATA_DIR, gamma, TAU)
    scaling = _g.load_glucose_scaling(GLUCOSE_DATA_DIR, gamma)

    print(f"\n[seed={seed}] running CRN glucose probe on {max_patients} patients")
    rho = run_probe(encoder, decoder, dsc, cf, scaling, max_patients)
    print(f"  rho_signed={rho['rho_signed']:.4f}  "
          f"wrong_sign_frac={rho['per_patient_wrong_sign_frac']:.4f}  "
          f"n={rho['n_patients_scored']}")

    out = {
        "baseline": MODEL_NAME, "dataset": "glucose_sim", "gamma": gamma, "seed": seed,
        "tau": TAU, "max_patients": max_patients,
        "rho": rho, "elapsed_sec": time.time() - t0,
    }
    out_path = Path(out_dir) / f"crn_glucose_gamma{gamma}_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[seed={seed}] wrote {out_path}  ({out['elapsed_sec']:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all-seeds", action="store_true")
    ap.add_argument("--max-patients", type=int, default=100)
    ap.add_argument("--out-dir", type=str, default="/root/e4_probe_out")
    args = ap.parse_args()

    seeds = SEEDS_DEFAULT if args.all_seeds else ([args.seed] if args.seed else [])
    if not seeds:
        raise SystemExit("pass --seed N or --all-seeds")

    results = []
    for s in seeds:
        try:
            results.append(run_one_seed(s, args.gamma, args.max_patients, args.out_dir))
        except Exception as e:
            print(f"[seed={s}] FAILED: {e}")
            import traceback; traceback.print_exc()

    if len(results) > 1:
        wss = [r["rho"]["per_patient_wrong_sign_frac"] for r in results
               if not np.isnan(r["rho"]["per_patient_wrong_sign_frac"])]
        rss = [r["rho"]["rho_signed"] for r in results if not np.isnan(r["rho"]["rho_signed"])]
        summary = {
            "baseline": MODEL_NAME, "dataset": "glucose_sim", "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_signed_mean": float(np.mean(rss)) if rss else float("nan"),
            "wrong_sign_frac_mean": float(np.mean(wss)) if wss else float("nan"),
            "wrong_sign_frac_std": float(np.std(wss)) if wss else float("nan"),
        }
        with open(Path(args.out_dir) / f"crn_glucose_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== E4 CRN-glucose summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
