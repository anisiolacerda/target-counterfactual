#!/usr/bin/env python3
"""E6 — wrong-sign probe on VCIP_e6_do_false checkpoints.

Thin adapter around probe_action_invariance_v1a.py. Imports its helper
functions unchanged (decode_terminal, compute_rho, compute_action_kl, etc.)
and overrides only:

    1. `"do": False` in the model config — matches the ablated architecture
       where a_s is removed from the inference network LSTM input
       (inference_model.py:143-145).
    2. Checkpoint path: VCIP_e6_do_false/ instead of VCIP/.
    3. Output file prefix: vcip_e6_do_false_... instead of vcip_...

Everything else — rho_signed computation, per-patient wrong-sign fraction,
KL_action, sanity checks — is identical to the original Phase 1a probe,
so E6 numbers are directly comparable to the PHASE1_MEMO.md VCIP Table 1
column (88% mean wrong-sign across gamma, 95% at gamma=4).

Usage (remote):
    source /root/vcip_env/bin/activate
    cd /root/VCIP
    python3 /root/probe_e6_vcip_do_false.py --gamma 4 --all-seeds \
        --max-patients 100 --out-dir /root/e6_probe_out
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

for p in ("/root/VCIP", "/root/VCIP/src", "."):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data.cancer_sim_cont.dataset import SyntheticCancerDatasetCollectionCont
from src.models.vae_model import VAEModel
from src.data.cip_dataset import CIPDataset, get_dataloader
from src.utils.utils import set_seed, to_float, repeat_static

# Import the helpers we want to reuse unchanged.
import importlib.util
_probe_path = Path(__file__).parent / "probe_action_invariance_v1a.py"
_spec = importlib.util.spec_from_file_location("probe_v1a", _probe_path)
_probe_v1a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_probe_v1a)

decode_terminal = _probe_v1a.decode_terminal
const_action_sequence = _probe_v1a.const_action_sequence
oracle_terminal_cv = _probe_v1a.oracle_terminal_cv
unscale_cv = _probe_v1a.unscale_cv
compute_rho = _probe_v1a.compute_rho
compute_action_kl = _probe_v1a.compute_action_kl
sanity_treatment_reachability = _probe_v1a.sanity_treatment_reachability
gaussian_kl = _probe_v1a.gaussian_kl


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
NUM_SAMPLES = 10
KL_NUM_PAIRS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "VCIP_e6_do_false"


def build_config_e6(seed: int, gamma: int) -> "OmegaConf":
    """Same as probe_v1a.build_config but with do=False and VCIP_e6_do_false paths."""
    return OmegaConf.create({
        "exp": {
            "seed": seed,
            "global_seed": 22,
            "max_epochs": 100,
            "mode": "train",
            "test": False,
            "sam": True,
            "num_samples": NUM_SAMPLES,
            "alpha": 0.001,
            "beta": 0.99,
            "batch_size": 512,
            "batch_size_val": 128,
            "dropout": 0.2,
            "entropy_reg": 1,
            "remove_aux": False,
            "beta_bound": -10,
            "lambda_reg": 1,
            "lambda_kl": 1,
            "lambda_step": 1,
            "lambda_action": 1,
            "lambda_hy": 1,
            "lambda_X": 0.1,
            "lambda_Y": 1,
            "tau": TAU,
            "repeats": 5,
            "rank": False,
            "unscale_rmse": True,
            "percentage_rmse": True,
            "processed_data_dir": f"/root/VCIP/data/processed/cancer_sim_cont/{gamma}/{MODEL_NAME}",
            "log_dir": f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/{MODEL_NAME}/train/True",
            "device": "cuda",
            "gpus": 1,
            "weights_ema": True,
            "clear_tf": True,
            "logging": False,
            "load_data": True,
            "load_best": True,
            "val": True,
            "lr": 0.01,
            "weight_decay": 1e-5,
            "epochs": 100,
            "patience": 20,
        },
        "dataset": {
            "_target_": "src.data.SyntheticCancerDatasetCollectionCont",
            "name": "cancer_sim_cont",
            "gamma": gamma,
            "coeff": gamma,
            "projection_horizon": 5,
            "lag": 0,
            "window_size": 15,
            "max_seq_length": 60,
            "cf_seq_mode": "sliding_treatment",
            "treatment_mode": "continuous",
            "num_patients": {"train": 1000, "val": 100, "test": 100},
            "static_size": 1,
            "treatment_size": 2,
            "one_hot_treatment_size": 4,
            "input_size": 0,
            "output_size": 1,
            "predict_X": False,
            "autoregressive": True,
            "val_batch_size": 4096,
            "seed": seed,
        },
        "model": {
            "_target_": "src.models.vae_model.VAEModel",
            "name": MODEL_NAME,
            "z_dim": 16,
            "dim_treatments": 2,
            "dim_vitals": 0,
            "dim_static_features": 1,
            "dim_outcomes": 1,
            "lr": 0.001,
            "auxiliary": {
                "_target_": "src.models.auxiliary_model.AuxiliaryModel",
                "hidden_dim": 16, "num_layers": 2,
                "hiddens_G_y": [16, 16], "hiddens_G_x": [16, 16], "lr": 0.001,
            },
            "inference": {
                "_target_": "src.models.inference_model.InferenceModel",
                "hidden_dim": 16, "num_layers": 2,
                "hiddens_F_mu": [16], "hiddens_F_logvar": [16],
                "predict_y_history": [16],
                "do": False,   # <-- E6 ablation: no a_s in inference LSTM input
            },
            "generative": {
                "_target_": "src.models.generative_model.GenerativeModel",
                "entropy_lambda": 1, "hidden_dim": 16, "treatment_hidden_dim": 16,
                "num_layers": 2, "hiddens_F_mu": [16], "hiddens_F_logvar": [16],
                "hiddens_decoder": [16], "hidden_action_decoder": [16],
                "hidden_action_decoder_step": [16],
            },
        },
    })


def load_vcip_e6(seed: int, gamma: int):
    """Load a VCIP_e6_do_false checkpoint and return (model, dsc, scaling_params)."""
    cfg = build_config_e6(seed, gamma)
    set_seed(seed)

    dataset_collection = SyntheticCancerDatasetCollectionCont(
        chemo_coeff=gamma, radio_coeff=gamma,
        num_patients={"train": 1000, "val": 100, "test": 100},
        seed=seed, window_size=15, max_seq_length=60,
        projection_horizon=5, lag=0,
        cf_seq_mode="sliding_treatment", treatment_mode="continuous",
    )
    dataset_collection.process_data_multi()
    dataset_collection = to_float(dataset_collection)
    if len(dataset_collection.train_f.data["static_features"].shape) == 2:
        dataset_collection = repeat_static(dataset_collection)

    model = VAEModel(cfg, dataset_collection)
    ckpt_path = (f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/"
                 f"{MODEL_NAME}/train/True/models/{seed}/model.ckpt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing E6 checkpoint: {ckpt_path}")
    print(f"[load_vcip_e6] {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()
    model.tau = TAU
    model.config.exp.tau = TAU

    scaling_params = dataset_collection.train_scaling_params
    return model, dataset_collection, scaling_params


def run_one_seed(seed, gamma, max_patients, out_dir, n_pairs=KL_NUM_PAIRS):
    t0 = time.time()
    model, dsc, scaling_params = load_vcip_e6(seed, gamma)

    print(f"\n[seed={seed}] sanity: treatment reachability")
    sanity = sanity_treatment_reachability(model, dsc, scaling_params)
    print(f"  decoded_range={sanity['decoded_range']:.4f}  "
          f"oracle_range={sanity['oracle_range']:.4f}  "
          f"reachable={sanity['reachable']}")
    if not sanity["reachable"]:
        print("  !! decoder appears collapsed")

    print(f"[seed={seed}] computing rho on {max_patients} patients")
    rho_info = compute_rho(model, dsc, scaling_params, max_patients)
    print(f"  rho={rho_info['rho']:.4f}  "
          f"rho_signed={rho_info['rho_signed']:.4f}  "
          f"per_patient_wrong_sign_frac={rho_info['per_patient_wrong_sign_frac']:.4f}")
    print(f"  E[dec_diff]={rho_info['decoded_mean_diff']:.3f}  "
          f"E[orac_diff]={rho_info['oracle_mean_diff']:.3f}")

    print(f"[seed={seed}] computing action-KL on {max_patients} patients × {n_pairs} pairs")
    kl_info = compute_action_kl(model, dsc, scaling_params, max_patients, n_pairs, seed=seed)
    print(f"  KL_mean={kl_info['kl_mean']:.3e}  KL_median={kl_info['kl_median']:.3e}")

    out = {
        "baseline": MODEL_NAME,
        "dataset": "cancer_sim_cont",
        "gamma": gamma,
        "seed": seed,
        "tau": TAU,
        "max_patients": max_patients,
        "sanity": sanity,
        "rho": rho_info,
        "kl": kl_info,
        "elapsed_sec": time.time() - t0,
    }
    out_path = Path(out_dir) / f"vcip_e6_do_false_gamma{gamma}_seed{seed}.json"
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
    ap.add_argument("--n-pairs", type=int, default=KL_NUM_PAIRS)
    ap.add_argument("--out-dir", type=str, default="/root/e6_probe_out")
    args = ap.parse_args()

    if args.all_seeds:
        seeds = SEEDS_DEFAULT
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        raise SystemExit("pass --seed N or --all-seeds")

    results = []
    for s in seeds:
        try:
            results.append(run_one_seed(s, args.gamma, args.max_patients, args.out_dir, args.n_pairs))
        except Exception as e:
            print(f"[seed={s}] FAILED: {e}")
            import traceback
            traceback.print_exc()

    if len(results) > 1:
        rhos = [r["rho"]["rho"] for r in results]
        rho_signed_vals = [r["rho"]["rho_signed"] for r in results
                           if not np.isnan(r["rho"]["rho_signed"])]
        wrong_signs = [r["rho"]["per_patient_wrong_sign_frac"] for r in results
                       if not np.isnan(r["rho"]["per_patient_wrong_sign_frac"])]
        summary = {
            "baseline": MODEL_NAME,
            "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_mean": float(np.mean(rhos)),
            "rho_std": float(np.std(rhos)),
            "rho_signed_mean": float(np.mean(rho_signed_vals)) if rho_signed_vals else float("nan"),
            "per_patient_wrong_sign_frac_mean": (float(np.mean(wrong_signs))
                                                 if wrong_signs else float("nan")),
            "per_patient_wrong_sign_frac_std": (float(np.std(wrong_signs))
                                                if wrong_signs else float("nan")),
            "kl_mean_across_seeds": float(np.mean([r["kl"]["kl_mean"] for r in results])),
            "kl_std_across_seeds": float(np.std([r["kl"]["kl_mean"] for r in results])),
        }
        with open(Path(args.out_dir) / f"vcip_e6_do_false_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== E6 summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
