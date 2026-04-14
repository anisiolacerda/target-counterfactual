#!/usr/bin/env python3
"""E4 — wrong-sign probe on VCIP (glucose).

Adapts probe_action_invariance_v1a.py from Cancer to the glucose-insulin
simulator. Shares glucose-specific helpers with probe_glucose_common.py.

Contrast: per-patient (min-insulin-candidate, max-insulin-candidate) picked
from the pre-generated test_cf_tau6.pkl — see probe_glucose_common.py for
rationale. The wrong-sign interpretation is identical to Cancer: a model is
wrong-signed if its decoded delta_glucose has the opposite sign from the
oracle delta_glucose. High insulin should lower glucose (oracle delta < 0),
so if the model's decoded delta is positive, it is wrong-signed.

Usage (remote):
    source /root/vcip_env/bin/activate
    cd /root/VCIP
    python3 /root/probe_e4_vcip_glucose.py --gamma 4 --all-seeds --max-patients 100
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

from src.data.glucose import GlucoseDatasetCollection
from src.models.vae_model import VAEModel
from src.data.cip_dataset import CIPDataset, get_dataloader
from src.utils.utils import set_seed, to_float, repeat_static

import importlib.util
_common_path = Path(__file__).parent / "probe_glucose_common.py"
_spec = importlib.util.spec_from_file_location("probe_glucose_common", _common_path)
_g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g)


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
NUM_SAMPLES = 10
N_PAIRS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "VCIP"
GLUCOSE_DATA_DIR = "/root/VCIP/glucose_data"


def build_config_glucose(seed: int, gamma: int) -> "OmegaConf":
    """VCIP config for glucose — matches the training config used by
    run_glucose_experiment.sh at line 86 (+dataset=glucose_sim +model=VCIP).
    """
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
            "lambda_step": 0.1,
            "lambda_action": 1,
            "lambda_hy": 1,
            "lambda_X": 0.1,
            "lambda_Y": 1,
            "tau": TAU,
            "repeats": 5,
            "rank": True,
            "unscale_rmse": True,
            "percentage_rmse": False,
            "processed_data_dir": f"/root/VCIP/data/processed/glucose_sim/{gamma}/{MODEL_NAME}",
            "log_dir": f"/root/VCIP/my_outputs/glucose_sim/22/coeff_{gamma}/{MODEL_NAME}/train/True",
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
            "_target_": "src.data.glucose.GlucoseDatasetCollection",
            "name": "glucose_simulator",
            "data_dir": "glucose_data",
            "gamma": gamma,
            "coeff": gamma,
            "projection_horizon": 5,
            "treatment_mode": "continuous",
            "max_seq_length": 48,
            "num_patients": {"train": 1000, "val": 100, "test": 100},
            "lag": 0,
            "window_size": 15,
            "cf_seq_mode": "sliding_treatment",
            "static_size": 1,
            "treatment_size": 1,
            "one_hot_treatment_size": 1,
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
            "dim_treatments": 1,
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
                "predict_y_history": [16], "do": True,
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


def load_vcip_glucose(seed: int, gamma: int):
    cfg = build_config_glucose(seed, gamma)
    set_seed(seed)

    dataset_collection = GlucoseDatasetCollection(
        data_dir="glucose_data", gamma=gamma, seed=seed,
        projection_horizon=5, treatment_mode="continuous",
    )
    # Glucose was trained via train_enc_dec.py -> process_data_encoder(),
    # not the cancer VCIP path (process_data_multi + repeat_static). The data
    # is already processed at load time so process_data_encoder() is a no-op
    # that just records the state.
    dataset_collection.process_data_encoder()
    dataset_collection = to_float(dataset_collection)

    model = VAEModel(cfg, dataset_collection)
    ckpt_path = (f"/root/VCIP/my_outputs/glucose_sim/22/coeff_{gamma}/"
                 f"{MODEL_NAME}/train/True/models/{seed}/model.ckpt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing VCIP glucose checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    if "model_state_dict" in ckpt:
        ckpt = ckpt["model_state_dict"]
    model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()
    model.tau = TAU
    model.config.exp.tau = TAU
    return model, dataset_collection


def decode_terminal_vcip(model, H_t, Y_targets, a_seq, num_samples=NUM_SAMPLES):
    """Run VCIP's decoder along a_seq and return terminal (mu, logvar) scalars.

    Mirrors probe_action_invariance_v1a.py:decode_terminal. a_seq is (1, tau, 1)
    for glucose.
    """
    tau = model.tau
    H_rep = model.auxiliary_model.build_representations(H_t, only_last=True)
    Z_s_i, _ = model.inference_model.init_hidden_history(H_t)
    model.inference_model.reset_states()
    model.generative_model.reset_states()

    a_seq_hiddens_1 = model.generative_model.build_action_encoding(a_seq)
    a_seq_hiddens = model.generative_model.build_reverse_action_encoding(a_seq)
    _ = model.generative_model.build_hidden_states(Z_s_i, a_seq)

    Y_last = Y_targets[:, -1, :]
    terminal_mu, terminal_logvar = None, None
    for s in range(tau):
        a_s_hidden = a_seq_hiddens[:, s, :]
        Z_s_inf = torch.cat([Z_s_i, Z_s_i], dim=-1)
        q_mu, q_logvar = model.inference_model(Z_s_inf, a_s_hidden, H_rep, Y_last)
        _ = model.generative_model(Z_s_i, a_s_hidden)
        Z_samples = model.inference_model.reparameterize_multiple(q_mu, q_logvar, num_samples)

        a_decode = a_seq_hiddens_1[:, -1, :]
        Z_mean = Z_samples.mean(dim=0) if Z_samples.dim() == 3 else Z_samples
        y_mu, y_logvar = model.generative_model.decode_p_a(Z_mean, a_decode)
        if s == tau - 1:
            terminal_mu = float(y_mu.detach().cpu().flatten()[0])
            terminal_logvar = float(y_logvar.detach().cpu().flatten()[0])
        Z_s_i = Z_mean
    assert terminal_mu is not None
    return terminal_mu, terminal_logvar


def run_probe(model, dsc, cf, scaling, max_patients):
    """Compute wrong-sign and magnitude stats on per-patient (low, high) contrasts."""
    data = dsc.test_f.data
    dataloader = get_dataloader(CIPDataset(data, model.config), batch_size=1, shuffle=False)

    decoded_diffs, oracle_diffs = [], []
    per_patient_ratios = []
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_patients:
                break
            H_t, targets = batch
            for k in H_t:
                H_t[k] = H_t[k].to(DEVICE)
            for k in targets:
                targets[k] = targets[k].to(DEVICE)
            Y_targets = targets["outputs"][:, :TAU, :]

            j_low, j_high, ins_low_raw, ins_high_raw, g_low, g_high = _g.pick_contrast_candidates(cf, i)

            ins_low_norm = _g.scale_insulin(ins_low_raw, scaling)
            ins_high_norm = _g.scale_insulin(ins_high_raw, scaling)
            a_low = _g.sequence_to_tensor(ins_low_norm, device=DEVICE)
            a_high = _g.sequence_to_tensor(ins_high_norm, device=DEVICE)

            mu_low, _ = decode_terminal_vcip(model, H_t, Y_targets, a_low)
            mu_high, _ = decode_terminal_vcip(model, H_t, Y_targets, a_high)
            dec_low = _g.unscale_glucose(mu_low, scaling)
            dec_high = _g.unscale_glucose(mu_high, scaling)
            decoded_diffs.append(dec_high - dec_low)

            orac_low = float(g_low[-1])
            orac_high = float(g_high[-1])
            oracle_diffs.append(orac_high - orac_low)

            if abs(oracle_diffs[-1]) > 1e-4:
                per_patient_ratios.append(decoded_diffs[-1] / oracle_diffs[-1])

    decoded_diffs = np.array(decoded_diffs)
    oracle_diffs = np.array(oracle_diffs)
    per_patient_ratios = np.array(per_patient_ratios)
    summary = _g.summary_from_per_patient(per_patient_ratios)
    rho_signed = (decoded_diffs.mean() / oracle_diffs.mean()
                  if abs(oracle_diffs.mean()) > 1e-8 else float("nan"))
    return {
        **summary,
        "rho_signed": rho_signed,
        "rho_unsigned": (abs(decoded_diffs.mean()) / abs(oracle_diffs.mean())
                         if abs(oracle_diffs.mean()) > 1e-8 else float("nan")),
        "decoded_mean_diff": float(decoded_diffs.mean()),
        "oracle_mean_diff": float(oracle_diffs.mean()),
        "n_patients_scored": len(decoded_diffs),
    }


def run_one_seed(seed, gamma, max_patients, out_dir):
    t0 = time.time()
    model, dsc = load_vcip_glucose(seed, gamma)
    cf = _g.load_glucose_cf_oracle(GLUCOSE_DATA_DIR, gamma, TAU)
    scaling = _g.load_glucose_scaling(GLUCOSE_DATA_DIR, gamma)

    print(f"\n[seed={seed}] running glucose probe on {max_patients} patients")
    rho_info = run_probe(model, dsc, cf, scaling, max_patients)
    print(f"  rho_signed={rho_info['rho_signed']:.4f}  "
          f"wrong_sign_frac={rho_info['per_patient_wrong_sign_frac']:.4f}  "
          f"n={rho_info['n_patients_scored']}")
    print(f"  decoded_mean_diff={rho_info['decoded_mean_diff']:.3f}  "
          f"oracle_mean_diff={rho_info['oracle_mean_diff']:.3f}")

    out = {
        "baseline": MODEL_NAME,
        "dataset": "glucose_sim",
        "gamma": gamma,
        "seed": seed,
        "tau": TAU,
        "max_patients": max_patients,
        "rho": rho_info,
        "elapsed_sec": time.time() - t0,
    }
    out_path = Path(out_dir) / f"vcip_glucose_gamma{gamma}_seed{seed}.json"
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
            import traceback
            traceback.print_exc()

    if len(results) > 1:
        wrong_signs = [r["rho"]["per_patient_wrong_sign_frac"] for r in results
                       if not np.isnan(r["rho"]["per_patient_wrong_sign_frac"])]
        rho_signed_vals = [r["rho"]["rho_signed"] for r in results
                           if not np.isnan(r["rho"]["rho_signed"])]
        summary = {
            "baseline": MODEL_NAME,
            "dataset": "glucose_sim",
            "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_signed_mean": float(np.mean(rho_signed_vals)) if rho_signed_vals else float("nan"),
            "rho_signed_std": float(np.std(rho_signed_vals)) if rho_signed_vals else float("nan"),
            "wrong_sign_frac_mean": float(np.mean(wrong_signs)) if wrong_signs else float("nan"),
            "wrong_sign_frac_std": float(np.std(wrong_signs)) if wrong_signs else float("nan"),
        }
        with open(Path(args.out_dir) / f"vcip_glucose_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== E4 VCIP-glucose summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
