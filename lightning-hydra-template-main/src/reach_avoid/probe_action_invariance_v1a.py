#!/usr/bin/env python3
"""Phase 1a: VCIP-only action-invariance probe on Cancer.

Measures two quantities across 5 seeds:

    rho(f) = |E[f_hat(x, a1) - f_hat(x, a0)]| / |E[Y*(x, a1) - Y*(x, a0)]|

        where (a0, a1) = ((0, 0), (1, 1)) applied constantly over tau timesteps
        (no treatment vs max chemo+radio), f_hat is VCIP's decoded terminal
        cancer volume, and Y* is the Cancer simulator's oracle terminal cancer
        volume.

    KL_action(f) = E[KL(N(mu_a, var_a) || N(mu_a', var_a'))]

        where (a, a') are random pairs of perturbed action sequences and
        (mu, var) are VCIP's decoder output moments at the terminal step.

Phase 1a goal: replicate the paper's section 6.6 finding (KL ~= 1e-5 for VCIP)
using a clean fresh implementation. If rho and KL are near-zero across 5 seeds,
the pivot thesis holds for VCIP and we proceed to Phase 1b (CRN/CT/RMSN/ACTIN).
If not, we pause and reconsider.

Usage (remote, after rsync):
    source /root/vcip_env/bin/activate
    cd /root/VCIP
    python3 /root/probe_action_invariance_v1a.py --gamma 4 --seed 10 --max-patients 50

    # Full run after smoke test passes:
    python3 /root/probe_action_invariance_v1a.py --gamma 4 --all-seeds

Results are written to /root/phase1a_out/vcip_{gamma}_{seed}.json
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

# Allow the script to run from either /root or /root/VCIP on the remote.
for p in ("/root/VCIP", "/root/VCIP/src", "."):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data.cancer_sim_cont.dataset import SyntheticCancerDatasetCollectionCont
from src.models.vae_model import VAEModel
from src.data.cip_dataset import CIPDataset, get_dataloader
from src.utils.utils import set_seed, to_float, repeat_static


SEEDS_DEFAULT = [10, 101, 1010, 10101, 101010]
TAU = 6
NUM_SAMPLES = 10
KL_NUM_PAIRS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_config(seed: int, gamma: int) -> "OmegaConf":
    """Minimal config for loading a trained VCIP Cancer checkpoint.

    Copied from results_remote/decoder_mods/train_and_eval_decoder_mods.py to
    match the config used to originally train these checkpoints. Any divergence
    here will cause load_state_dict to fail or produce silently wrong outputs.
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
            "percentage_rmse": True,
            "processed_data_dir": "/root/VCIP/data/processed/cancer_sim_cont",
            "log_dir": f"/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_{gamma}/VCIP/train/True",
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
            "name": "VCIP",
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


def load_vcip(seed: int, gamma: int):
    """Return (model, dataset_collection, scaling_params)."""
    cfg = build_config(seed, gamma)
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
                 f"VCIP/train/True/models/{seed}/model.ckpt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    print(f"[load_vcip] {ckpt_path}")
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


def decode_terminal(model, H_t, Y_targets, a_seq, num_samples=NUM_SAMPLES):
    """Run VCIP's decoder along a fixed action sequence and return terminal (mu, logvar).

    Returns a tuple (cv_scaled_mu, cv_scaled_logvar), each a python float for a
    single-patient batch. "Scaled" means in the model's normalized output space;
    the caller unscales if needed for comparison against oracle cancer volume.

    Mirrors the rollout in extract_predicted_cv() from
    results_remote/decoder_mods/train_and_eval_decoder_mods.py but skips ELBO
    machinery — we only need decoder moments at the terminal step.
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


def const_action_sequence(a_vec, tau, batch_size=1, device=DEVICE):
    """Build an action sequence tensor that repeats `a_vec` for tau timesteps.

    Shape returned: (batch_size, tau, 2) in continuous treatment mode.
    """
    a = torch.tensor(a_vec, dtype=torch.float32, device=device)
    return a.view(1, 1, -1).expand(batch_size, tau, -1).contiguous()


def oracle_terminal_cv(dataset_collection, H_t, a_seq, scaling_params):
    """Return oracle terminal cancer volume (unscaled) for patient(s) under a_seq."""
    sim_result = dataset_collection.val_f.simulate_output_after_actions(
        H_t, a_seq, scaling_params, return_trajectory=True)
    cv_traj = sim_result["cancer_volume_trajectory"]
    return float(cv_traj[0, -1])


def unscale_cv(cv_scaled, scaling_params):
    mean = float(scaling_params[0]["cancer_volume"])
    std = float(scaling_params[1]["cancer_volume"])
    return cv_scaled * std + mean


def compute_rho(model, dataset_collection, scaling_params, max_patients):
    """Effect-size ratio rho on held-out val patients."""
    a0 = const_action_sequence((0.0, 0.0), TAU)
    a1 = const_action_sequence((1.0, 1.0), TAU)

    cfg = model.config
    data = dataset_collection.val_f.data
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)

    decoded_diffs, oracle_diffs = [], []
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

            mu0, _ = decode_terminal(model, H_t, Y_targets, a0)
            mu1, _ = decode_terminal(model, H_t, Y_targets, a1)
            dec_y0 = unscale_cv(mu0, scaling_params)
            dec_y1 = unscale_cv(mu1, scaling_params)
            decoded_diffs.append(dec_y1 - dec_y0)

            oracle_y0 = oracle_terminal_cv(dataset_collection, H_t, a0, scaling_params)
            oracle_y1 = oracle_terminal_cv(dataset_collection, H_t, a1, scaling_params)
            oracle_diffs.append(oracle_y1 - oracle_y0)

    decoded_diffs = np.array(decoded_diffs)
    oracle_diffs = np.array(oracle_diffs)
    num = abs(decoded_diffs.mean())
    den = abs(oracle_diffs.mean())
    rho = num / den if den > 1e-8 else float("nan")
    rho_signed = (decoded_diffs.mean() / oracle_diffs.mean()
                  if abs(oracle_diffs.mean()) > 1e-8 else float("nan"))
    per_patient = np.array([d / o for d, o in zip(decoded_diffs, oracle_diffs)
                            if abs(o) > 1e-4])

    return {
        "rho": rho,
        "rho_signed": rho_signed,
        "per_patient_median_signed": (float(np.median(per_patient))
                                      if len(per_patient) else float("nan")),
        "per_patient_mean_signed": (float(np.mean(per_patient))
                                    if len(per_patient) else float("nan")),
        "per_patient_wrong_sign_frac": (float(np.mean(per_patient < 0))
                                        if len(per_patient) else float("nan")),
        "decoded_mean_diff": float(decoded_diffs.mean()),
        "oracle_mean_diff": float(oracle_diffs.mean()),
        "decoded_abs_mean": float(np.mean(np.abs(decoded_diffs))),
        "oracle_abs_mean": float(np.mean(np.abs(oracle_diffs))),
        "rho_abs": (float(np.mean(np.abs(decoded_diffs)) / np.mean(np.abs(oracle_diffs)))
                    if np.mean(np.abs(oracle_diffs)) > 1e-8 else float("nan")),
        "n_patients": len(decoded_diffs),
    }


def gaussian_kl(mu1, logvar1, mu2, logvar2):
    """KL(N(mu1, var1) || N(mu2, var2)) for scalar Gaussians."""
    var1 = float(np.exp(logvar1))
    var2 = float(np.exp(logvar2))
    return 0.5 * (logvar2 - logvar1 + (var1 + (mu1 - mu2) ** 2) / var2 - 1.0)


def compute_action_kl(model, dataset_collection, scaling_params, max_patients,
                       n_pairs=KL_NUM_PAIRS, seed=0):
    """Average action-conditional KL of VCIP's decoder terminal distribution."""
    rng = np.random.default_rng(seed)
    cfg = model.config
    data = dataset_collection.val_f.data
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)

    per_patient_kls = []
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

            kls = []
            for _ in range(n_pairs):
                a = rng.uniform(0.0, 1.0, size=(TAU, 2))
                ap = rng.uniform(0.0, 1.0, size=(TAU, 2))
                a_t = torch.tensor(a, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                ap_t = torch.tensor(ap, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                mu_a, lv_a = decode_terminal(model, H_t, Y_targets, a_t)
                mu_p, lv_p = decode_terminal(model, H_t, Y_targets, ap_t)
                kls.append(gaussian_kl(mu_a, lv_a, mu_p, lv_p))
            per_patient_kls.append(float(np.mean(kls)))

    per_patient_kls = np.array(per_patient_kls)
    return {
        "kl_mean": float(per_patient_kls.mean()),
        "kl_std": float(per_patient_kls.std()),
        "kl_median": float(np.median(per_patient_kls)),
        "n_patients": len(per_patient_kls),
        "n_pairs_per_patient": n_pairs,
    }


def sanity_treatment_reachability(model, dataset_collection, scaling_params):
    """Sanity check 3: confirm the decoder output varies at all across actions.

    Picks the first val patient, runs decoder under 4 constant action regimes:
    (0,0), (1,0), (0,1), (1,1). Reports the range of decoded terminal CV.
    If the range is smaller than 1e-4 (unscaled), the decoder is collapsed and
    we should NOT trust any downstream KL / rho number until debugged.
    """
    cfg = model.config
    data = dataset_collection.val_f.data
    dataloader = get_dataloader(CIPDataset(data, cfg), batch_size=1, shuffle=False)
    H_t, targets = next(iter(dataloader))
    for k in H_t:
        H_t[k] = H_t[k].to(DEVICE)
    for k in targets:
        targets[k] = targets[k].to(DEVICE)
    Y_targets = targets["outputs"][:, :TAU, :]

    regimes = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    decoded, oracle = {}, {}
    with torch.no_grad():
        for r in regimes:
            a_seq = const_action_sequence(r, TAU)
            mu, lv = decode_terminal(model, H_t, Y_targets, a_seq)
            decoded[str(r)] = unscale_cv(mu, scaling_params)
            oracle[str(r)] = oracle_terminal_cv(dataset_collection, H_t, a_seq, scaling_params)

    dec_range = max(decoded.values()) - min(decoded.values())
    orac_range = max(oracle.values()) - min(oracle.values())
    return {
        "decoded_by_regime": decoded,
        "oracle_by_regime": oracle,
        "decoded_range": float(dec_range),
        "oracle_range": float(orac_range),
        "reachable": bool(dec_range > 1e-4),
    }


def run_one_seed(seed, gamma, max_patients, out_dir, n_pairs=KL_NUM_PAIRS):
    t0 = time.time()
    model, dsc, scaling_params = load_vcip(seed, gamma)

    print(f"\n[seed={seed}] sanity: treatment reachability")
    sanity = sanity_treatment_reachability(model, dsc, scaling_params)
    print(f"  decoded_range={sanity['decoded_range']:.4f}  "
          f"oracle_range={sanity['oracle_range']:.4f}  "
          f"reachable={sanity['reachable']}")
    if not sanity["reachable"]:
        print("  !! decoder appears collapsed — aborting further metrics for this seed")

    print(f"[seed={seed}] computing rho on {max_patients} patients")
    rho_info = compute_rho(model, dsc, scaling_params, max_patients)
    print(f"  rho={rho_info['rho']:.4f}  "
          f"E[dec_diff]={rho_info['decoded_mean_diff']:.3f}  "
          f"E[orac_diff]={rho_info['oracle_mean_diff']:.3f}")

    print(f"[seed={seed}] computing action-KL on {max_patients} patients × {n_pairs} pairs")
    kl_info = compute_action_kl(model, dsc, scaling_params, max_patients, n_pairs, seed=seed)
    print(f"  KL_mean={kl_info['kl_mean']:.3e}  KL_median={kl_info['kl_median']:.3e}")

    out = {
        "baseline": "VCIP",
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
    out_path = Path(out_dir) / f"vcip_gamma{gamma}_seed{seed}.json"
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
    ap.add_argument("--max-patients", type=int, default=50,
                    help="smoke test: 20; full: 100 (= val set size)")
    ap.add_argument("--n-pairs", type=int, default=KL_NUM_PAIRS)
    ap.add_argument("--out-dir", type=str, default="/root/phase1a_out")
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
        summary = {
            "baseline": "VCIP",
            "gamma": args.gamma,
            "seeds": [r["seed"] for r in results],
            "rho_mean": float(np.mean([r["rho"]["rho"] for r in results])),
            "rho_std": float(np.std([r["rho"]["rho"] for r in results])),
            "kl_mean_across_seeds": float(np.mean([r["kl"]["kl_mean"] for r in results])),
            "kl_std_across_seeds": float(np.std([r["kl"]["kl_mean"] for r in results])),
        }
        with open(Path(args.out_dir) / f"vcip_gamma{args.gamma}_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n=== Phase 1a summary ===")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
