# Phase 1 — Diagnostic Probe: Action-Invariance Across Counterfactual Planners

**Status:** 2026-04-10 — in progress (infra bootstrapped, probe implementation pending)
**Owner:** target-counterfactual paper, post-review-v1 pivot
**Working title:** *Are Variational Counterfactuals Counterfactual? A Reach-Avoid Diagnostic*
**Upgrade path (if Phase 1 confirms universal collapse):** *Action-Invariant Counterfactuals: A Reach-Avoid Diagnostic for Variational Planners*
**Target venue:** NeurIPS 2026 main (primary) → ICLR 2027 (backup) → ML4H 2026 (fallback)

## Context

review_v1.md recommended promoting the §6.6 decoder action-invariance finding (KL ≈ 10⁻⁵ between decoded trajectories under different treatments) from a buried caveat to the paper's headline contribution. Phase 1 operationalizes this by measuring action-invariance across all 5 baselines on both datasets, giving the reframed paper its empirical spine.

## Goal

Produce two headline tables that answer one question: *"How much of the true treatment effect does each counterfactual planner's decoder actually carry?"*

- **Table 1 (Cancer only):** effect-size ratio ρ across 5 baselines × 5 seeds.
- **Table 2 (Cancer + MIMIC):** action-conditional KL (or ΔŶ for deterministic decoders) across 5 baselines × 2 datasets × 5 seeds.

**Exit criterion:** tables produced with seed-level variance, all sanity checks passing, and a go/no-go call on the "Action-Invariant Counterfactuals" title upgrade.

## Metric definitions

### Effect-size ratio ρ (Cancer only)

$$
\rho(f) = \frac{\left|\mathbb{E}_{x \in \mathcal{D}_{\text{test}}}\left[\hat{f}(x, a_1) - \hat{f}(x, a_0)\right]\right|}{\left|\mathbb{E}_{x \in \mathcal{D}_{\text{test}}}\left[Y^*(x, a_1) - Y^*(x, a_0)\right]\right|}
$$

where:
- $\hat{f}(x, a)$ is the model's decoded terminal tumor volume for patient history $x$ under treatment sequence $a$ (length $\tau$);
- $Y^*(x, a)$ is the oracle terminal tumor volume from the Cancer simulator, computed by calling `simulate_output_after_actions(Ht, actions, scaling_params, return_trajectory=True)` at `src/data/cancer_sim_cont/cancer_simulation.py:821`;
- $(a_0, a_1)$ is a fixed treatment contrast (see below);
- expectation is over the held-out test set used by the paper.

**Treatment contrast (locked):** $a_0 = $ no treatment (continuous: `(chemo=0, radio=0)`; one-hot index 0) vs $a_1 = $ max chemo+radio (continuous: `(chemo=1, radio=1)`; one-hot index 3). Both applied constantly across all $\tau$ timesteps.

**One-hot representation caveat.** Per audit: Cancer models consume **4-way one-hot** treatments (`{none, chemo, radio, both}`) but the simulator is called with **continuous 2-D** vectors. The probe must pass the correct representation to each side of the ratio: one-hot to the model's forward pass, continuous to the simulator. This is the single most error-prone part of the implementation and gets its own sanity check (see §Sanity 3).

**Interpretation.**
- $\rho \approx 1$: decoder preserves the true treatment effect (oracle regime).
- $\rho \in (0, 1)$: decoder partially preserves the effect (optimistic regime).
- $\rho \approx 0$: decoder is action-invariant (certified-safety-only regime). **This is what §6.6 found for VCIP and is the hypothesis for the pivot.**

**Reporting.** Headline uses `|E[Δ]| / |E[Δ*]|`. Appendix also reports `E[|Δ|] / E[|Δ*|]` as a robustness check — these differ when the decoder has right magnitude but wrong sign, and the difference is itself informative.

### Action-conditional KL / ΔŶ (Cancer + MIMIC)

$$
\mathrm{KL}_{\text{action}}(f) = \mathbb{E}_{x \in \mathcal{D}_{\text{test}}} \mathbb{E}_{(a, a') \sim \mathcal{A}^2}\left[\mathrm{KL}\!\left(p_f(\hat{y} \mid x, a) \,\big\|\, p_f(\hat{y} \mid x, a')\right)\right]
$$

**Scope by decoder type:**

- **Stochastic decoders (VCIP).** Use the full KL above. VCIP's VAE gives a natural $p_f(\hat{y} \mid x, a)$ via the decoder's output distribution (mean + variance from the generative model head).
- **Deterministic decoders (CRN, CT, RMSN, ACTIN).** KL is degenerate. Replace with the normalized squared distance

$$
\Delta\hat{Y}(f) = \mathbb{E}_{x} \mathbb{E}_{(a, a')}\left[\frac{\|\hat{f}(x, a) - \hat{f}(x, a')\|^2}{\sigma^2_Y}\right]
$$

where $\sigma^2_Y$ is the empirical outcome variance on the held-out set. Reported in a separate row with a clear footnote so no reader mistakes ΔŶ for a KL.

**Treatment pair sampling.** For each $x$ in the test set, sample 100 random $(a, a')$ pairs from the discrete treatment set (4 one-hot actions on Cancer, preprocessed treatment dimension on MIMIC). Fixed seed. Average.

**Scale handling.** KL/ΔŶ are scale-dependent. All outputs are evaluated in the same (normalized) outcome space per dataset, so cross-baseline comparison within a dataset is meaningful. Cross-dataset comparison is not — Table 2 presents Cancer and MIMIC as separate columns, no direct arithmetic between them.

## Baselines

Confirmed from `paper.tex:472`: **VCIP, CRN, CT (Causal Transformer), RMSN, ACTIN.** All five have checkpoints for both datasets × 5 seeds each (audited 2026-04-10, see inventory below).

| Baseline | Class | File | Notes |
|---|---|---|---|
| VCIP | `VAEModel` | `src/models/vae_model.py:21` | Stochastic decoder; KL well-defined |
| CRN | `CRN(BRCausalModel)` | `src/baselines/crn.py:27` | Deterministic → use ΔŶ |
| CT | `CT(EDCT)` | `src/baselines/ct.py:27` | Deterministic → use ΔŶ |
| RMSN | `RMSN(TimeVaryingCausalModel)` | `src/baselines/rmsn.py:28` | Deterministic → use ΔŶ |
| ACTIN | `CausalGanBrModel` | `src/baselines/causal_gan_br_model.py` | Deterministic → use ΔŶ; trained via `runnables/train_actin.py` |

All five inherit model-loading conventions from `TimeVaryingCausalModel` with a standardized `predict_step()` method.

## Checkpoint inventory (local, audited 2026-04-10)

All paths relative to `/Users/anisiomlacerda/code/target-counterfactual/`.

- **Cancer (γ=4):** `results_remote/my_outputs/cancer_sim_cont/22/coeff_4/{BASELINE}/[0.01/]train/True/models/{SEED}/model.ckpt`
  - CT and ACTIN have the extra `0.01` segment (lambda_D hyperparameter); VCIP, CRN, RMSN do not.
  - Seeds: `{10, 101, 1010, 10101, 101010}` — all 5 present.
- **MIMIC:** `lightning-hydra-template-main/src/vendor/VCIP/my_outputs/mimic_real/{BASELINE}/[0.01/]train/models/{SEED}/model.ckpt`
  - Same seed set, same CT/ACTIN lambda_D structure.
- **MIMIC raw data:** `results_remote/mimic_extract/` (7.6 GB, includes `all_hourly_data.h5` and 6 processed files).

**Total: 50 checkpoints.** No retraining required.

## Remote environment

- **Instance:** `ssh -p 35381 root@142.115.221.60 -L 8080:localhost:8080` (1× RTX 3090).
- **Python:** system `/usr/bin/python3` 3.12.3; venv at `/root/vcip_env` built with PyTorch **2.6.0+cu124** (not the pinned 2.0.1 from `requirements_vcip.txt`, per CLAUDE.md note that 2.6.0 works fine for eval).
- **Code:** `/root/VCIP/` (rsynced from `lightning-hydra-template-main/src/vendor/VCIP/`, 292 MB).
- **MIMIC data:** `/root/mimic_extract_output/` (7.6 GB).
- **Cancer checkpoints:** `/root/VCIP/my_outputs/cancer_sim_cont/` (in progress).
- **Deps install:** in progress.

## Probe implementation plan

**File:** `lightning-hydra-template-main/src/reach_avoid/probe_action_invariance.py`

**Template:** adapt `results_remote/decoder_mods/train_and_eval_decoder_mods.py` (which already computes model-predicted outcomes under different treatments and compares against oracle via `simulate_output_after_actions`). This is the closest existing code to what we need.

**Structure:**

```python
# Pseudocode, not final
def load_baseline(name: str, dataset: str, seed: int, ckpt_root: Path) -> LightningModule:
    """Dispatch to the right class + checkpoint path for each of 5 baselines."""

def compute_rho(model, test_loader, a0, a1, simulator_fn) -> float:
    """Cancer only. Returns |E[Δ_decoded]| / |E[Δ_oracle]|."""

def compute_action_kl(model, test_loader, n_pairs: int = 100) -> float:
    """KL for VCIP, ΔŶ for others. Dispatched by model type."""

def main(hydra_cfg):
    results = {}
    for baseline in BASELINES:
        for seed in SEEDS:
            model = load_baseline(baseline, dataset, seed, ckpt_root)
            if dataset == "cancer":
                results[(baseline, seed)]["rho"] = compute_rho(model, ...)
            results[(baseline, seed)]["kl"] = compute_action_kl(model, ...)
            results[(baseline, seed)]["rho_abs"] = ...  # robustness check
    write_json(out_dir / f"phase1_{dataset}_summary.json", results)
```

**Outputs:**
- `results_remote/phase1_diagnostic/{baseline}_{dataset}_seed{k}.json` per-run.
- `results_remote/phase1_diagnostic/table1_rho_cancer.tex`
- `results_remote/phase1_diagnostic/table2_kl_both.tex`
- `results_remote/phase1_diagnostic/phase1_memo.md` — plain-language summary, go/no-go call.

## Sanity checks (Step 1.6 — must pass before trusting results)

1. **Oracle sanity (Cancer).** Call `simulate_output_after_actions` with `a_0` vs `a_1` for 100 random patient histories. Confirm the oracle ATE denominator is non-zero and has expected sign (max chemo should shrink tumor more than no treatment). If this fails, ρ is uninterpretable.

2. **Checkpoint sanity.** For each (baseline, seed) on each dataset, load the checkpoint and run forward pass on a held-out batch. Report MSE. Compare against paper's Table 4 numbers. Any >10% discrepancy → stale checkpoint or wrong path.

3. **Treatment-conditioning reachability.** For each baseline, pick one patient history $x$ and vary $a$ across all 4 one-hot options. Print decoded output. **Confirm the decoder output varies at all** — if not, the bug is in our evaluation (wrong representation passed to model.forward), not the model. This is the critical check that protects us from reporting an evaluation bug as a finding.

4. **Seed variance check.** Compute ρ and KL across 5 seeds. Report std. If std > 0.5 × mean, estimator is unstable — increase test set size or flag instability.

## Risks and contingencies

| Risk | Mitigation |
|---|---|
| ρ ≥ 0.3 for most baselines (no universal collapse) | Demote from headline; retain as "variance across baselines" story; swap to title option 3 (probe-forward). Decision point at end of Phase 1. |
| ρ ≈ 0 for all baselines: universal collapse | Strongest case for pivot. Trigger title upgrade to "Action-Invariant Counterfactuals." |
| One baseline has ρ > 0.3 while others collapse | Strongest empirical story — "method X survives, methods Y/Z do not, here's why." Lean into this. |
| Treatment-conditioning reachability sanity check fails | **STOP.** Evaluation bug, not a finding. Debug the one-hot/continuous representation handoff before reporting anything. |
| KL/ΔŶ scale is uninterpretable across baselines | Normalize by outcome variance σ²_Y on the held-out set; report normalized and raw. |
| MIMIC treatment representation is high-dim and sampling 100 pairs is undercoverage | Increase sampling or switch to a fixed set of clinically meaningful contrasts (e.g., vasopressor on/off). |
| Deterministic decoders produce ΔŶ that is incomparable to VCIP's KL | Report them in separate rows with explicit footnote; do not do a joint ranking. |
| Action contrast `(0,0) vs (1,1)` is too extreme and produces numerical artifacts | Fall back to `(0,0) vs (1,0)` (chemo only); robustness table in appendix with all four 2×2 contrasts. |

## Timeline (estimate)

1. **Day 1 (today, 2026-04-10):** infra bootstrap (done) + plan doc (this file) + local codebase audit (done).
2. **Day 2:** implement `probe_action_invariance.py` locally; unit-test on a toy case.
3. **Day 3:** deploy to remote; run sanity checks 1–4.
4. **Day 4:** full runs (50 evaluations, forward passes only → hours not days).
5. **Day 5:** aggregate → Tables 1 & 2 → memo → go/no-go call.

**Total: ~1 week.**

## Decisions locked

- **Headline metric:** ρ (effect-size ratio) — see question 1 in conversation.
- **MIMIC rater study:** cut entirely from the paper. Keep MIMIC only as Phase 1 dataset for the action-conditional KL.
- **Title:** work with #1 ("Are Variational Counterfactuals Counterfactual? A Reach-Avoid Diagnostic"); upgrade path is #2 ("Action-Invariant Counterfactuals…") if Phase 1 confirms universal collapse.
- **Target venue:** NeurIPS 2026 main primary; ICLR 2027 backup; ML4H 2026 fallback.
- **Treatment contrast (Cancer):** $(a_0, a_1) = ((0,0), (1,1))$.
- **Seeds:** 5 per baseline per dataset.

## Decisions pending

- None blocking Phase 1. Revisit title/venue after Phase 1 data lands.

## Open notes from audit

- **ACTIN class naming.** The paper calls it "ACTIN" but in code it's `CausalGanBrModel` with `model.name=ACTIN/{lambda_D}` set at train time. The probe's model loader must handle this mapping explicitly.
- **Existing E4 diagnostic is latent-space, not output-space.** `src/reach_avoid/eval_intermediate_and_diagnostic.py:87` computes `KL(q(Z|a) || q(Z|a'))` — the VCI latent divergence. The new probe must compute `KL(p(ŷ|x,a) || p(ŷ|x,a'))` — decoder output divergence. Different quantity; cannot reuse directly.
- **case_infos pickles do not contain decoder distributions.** Per-sequence ELBOs and scalar trajectory features only. The probe must compute decoder outputs on-the-fly via fresh forward passes.
- **MIMIC has no oracle simulator.** `simulate_output_after_actions` returns zeros for MIMIC. Table 1 (ρ) is Cancer-only by construction, as planned.
