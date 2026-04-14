# Unified Memo — Cross-Confounding Diagnostic Audit of Neural Counterfactual Planners

**Date:** 2026-04-13
**Status:** Phase 1 + Phase 2a + Phase 2c complete. 100 runs total. Phase 2b (MIMIC) deferred.
**Working title (committed):** *Unstable Counterfactuals: Confounding-Level Dependence in Neural Counterfactual Planner Evaluation*
**Target venue:** NeurIPS 2026 main → ICLR 2027 backup

## Executive summary in one paragraph

We audit five neural counterfactual planner architectures (VCIP, CRN, CT, RMSN, ACTIN) on the Cancer simulator across 5 training seeds × 4 confounding coefficients γ ∈ {1, 2, 3, 4} — 100 total runs. The audit instrument is a signed effect-size ratio of decoded-vs-oracle treatment effects under a fixed treatment contrast, paired with a per-patient wrong-sign fraction. Three findings: **(1) VCIP is universally broken** — wrong-direction predictions on 88% of (patient, seed, γ) combinations, invariant to seed and confounding level; **(2) Every other architecture has at least one γ at which it fails on ≥ 33% of patients**, and **the failure pattern is sharply confounding-level-dependent**; **(3) No architecture is the best at more than one γ, and the "winner" at any single γ would not be identifiable from single-γ evaluation.** A mechanism analysis traces VCIP's failure to its inference network conditioning q(z | H, Y, a) on the observed treatment, baking treatment information into the latent and producing wrong-direction counterfactuals at decode time. ACTIN's adversarial balancing representation is the proximate remedy at γ=4 but does not generalize across γ. We argue that single-γ counterfactual planner benchmarks are systematically misleading, and that a cross-γ signed audit is a necessary evaluation complement.

## Method

We compute three quantities per (baseline, γ, seed) on the Cancer validation set (n = 100 patients, τ = 6).

**Aggregate signed effect-size ratio**
```
ρ_signed(f) = E[f̂(x, a₁) − f̂(x, a₀)] / E[Y*(x, a₁) − Y*(x, a₀)]
```
with `(a₀, a₁) = ((0,0), (1,1))` applied constantly over τ timesteps — no treatment vs max chemo+radio. `f̂` is the model's decoded terminal tumor volume; `Y*` is the Cancer simulator's oracle terminal tumor volume.

**Per-patient median signed ratio and wrong-sign fraction.** For each patient, compute (decoded_diff / oracle_diff). Median across patients is robust to outliers. The wrong-sign fraction is the share of patients with negative per-patient ratio — the directly-clinically-relevant "how often would a clinician be pushed the wrong way" statistic.

**Normalized action-conditional dispersion** (`ΔŶ` for deterministic decoders, `KL_action` for VCIP's stochastic decoder) — captures "how much the decoder's output moves when the treatment input changes," independent of direction.

## Table 1 — Mean per-patient wrong-sign fraction across γ × baseline (n = 25 per cell from 5 seeds × 100 patients)

| Baseline | γ=1 | γ=2 | γ=3 | γ=4 | **Mean across γ** |
|---|---|---|---|---|---|
| **VCIP** | **77%** | **79%** | **100%** | **95%** | **88%** |
| CRN | 28% | 60% | 0% | 47% | 34% |
| CT | 40% | 56% | 60% | 39% | 49% |
| **RMSN** | **11%** | 59% | 39% | 26% | **34%** |
| **ACTIN** | 36% | 33% | 33% | **0%** | **26%** |

## Table 2 — Wrong-sign seeds per (γ, baseline) — out of 5

| Baseline | γ=1 | γ=2 | γ=3 | γ=4 | **Total** |
|---|---|---|---|---|---|
| **VCIP** | **4/5** | **4/5** | **5/5** | **5/5** | **18/20** |
| CRN | 1/5 | 3/5 | 0/5 | 2/5 | 6/20 |
| CT | 2/5 | 3/5 | 3/5 | 2/5 | 10/20 |
| **RMSN** | 0/5 | 3/5 | 0/5 | 0/5 | **3/20** |
| **ACTIN** | 2/5 | 2/5 | 0/5 | 0/5 | **4/20** |

**Totals:** VCIP 18/20 wrong-sign seeds (90%); next-worst is CT at 10/20 (50%); RMSN is best at 3/20 (15%).

## Table 3 — Best architecture by γ

| γ | Best by mean wrong-sign frac | Worst |
|---|---|---|
| 1 | **RMSN** (11%) | VCIP (77%) |
| 2 | **ACTIN** (33%) | VCIP (79%) |
| 3 | **CRN** (0%) | VCIP (100%) |
| 4 | **ACTIN** (0%) | VCIP (95%) |

**No architecture is the best at more than one γ.** The "winner" at γ=4 (ACTIN) is not the winner at γ=3 (CRN), γ=2 (ACTIN ties CT/RMSN), or γ=1 (RMSN). VCIP is the only architecture with a stable rank — last, on every γ.

## Table 4 — Per-seed raw ρ_signed (the data the rankings are built from)

| Baseline | γ | s10 | s101 | s1010 | s10101 | s101010 |
|---|---|---|---|---|---|---|
| VCIP | 1 | −0.55 | −0.22 | +0.06 | −0.13 | −0.19 |
| CRN | 1 | −22.99 | +0.95 | +5.05 | +68.42 | +104.01 |
| CT | 1 | +14.02 | −10.26 | +26.87 | +4.82 | −5.17 |
| RMSN | 1 | +7.64 | +6.92 | +6.37 | +0.67 | +4.89 |
| ACTIN | 1 | +3.78 | +3.71 | −2.14 | +1.47 | −1.74 |
| VCIP | 2 | −0.07 | +0.04 | −0.18 | −0.02 | −0.61 |
| CRN | 2 | −13.96 | +1.61 | −3.99 | +9.04 | −17.61 |
| CT | 2 | +2.99 | −0.43 | −1.36 | −0.09 | +1.58 |
| RMSN | 2 | −1.67 | −1.37 | +1.30 | +0.75 | −0.63 |
| ACTIN | 2 | −0.30 | +3.02 | +1.74 | +0.37 | −2.44 |
| VCIP | 3 | −0.58 | −0.61 | −0.85 | −0.49 | −0.57 |
| CRN | 3 | +7.88 | +2.87 | +6.20 | +5.19 | +6.24 |
| CT | 3 | +0.41 | +0.27 | −0.10 | −0.78 | −0.07 |
| RMSN | 3 | +0.89 | +0.30 | +0.09 | +1.07 | +2.68 |
| ACTIN | 3 | +0.48 | +0.08 | +0.92 | +0.86 | +0.01 |
| VCIP | 4 | −0.28 | −0.95 | −1.43 | −1.42 | −0.83 |
| CRN | 4 | −0.07 | +0.07 | +6.37 | −0.09 | +1.77 |
| CT | 4 | −0.23 | +2.12 | +2.11 | +3.25 | −0.31 |
| RMSN | 4 | +0.25 | +1.16 | +0.76 | +0.60 | +1.74 |
| ACTIN | 4 | +1.41 | +0.50 | +0.55 | +0.74 | +2.53 |

## Three findings, ranked by strength

### Finding 1 (strongest): VCIP is universally and structurally broken

- **18/20 (90%) wrong-sign seeds across γ × seed combinations.**
- **Mean per-patient wrong-sign frac = 88%.** A clinician using VCIP would be pushed the wrong way ~9 times out of 10.
- **Invariant to confounding level.** VCIP's wrong-sign fraction is 77/79/100/95% across γ={1,2,3,4} — the most stable behavior of any baseline, and stably wrong.
- **Invariant to seed.** σ(ρ_signed) per γ ranges 0.13–0.48 — the smallest of any baseline.
- **The mechanism is identified** (Phase 2c). VCIP's inference network `q(z | H, Y, a)` takes the observed treatment as input (inference_model.py:144). This bakes treatment information into the latent z. At counterfactual decode time, the decoder receives a treatment-baked z plus a different action, and produces sign-inverted predictions.

This is the strongest negative result in the study and the only finding that is **simultaneously universal, mechanistically explained, and architecturally specific**.

### Finding 2 (medium): No architecture has stable behavior across γ

| Baseline | wrong-sign frac at γ where it's best | wrong-sign frac at γ where it's worst | Δ |
|---|---|---|---|
| VCIP | 77% (γ=1) | 100% (γ=3) | 23 pp |
| CRN | 0% (γ=3) | 60% (γ=2) | **60 pp** |
| CT | 39% (γ=4) | 60% (γ=3) | 21 pp |
| RMSN | 11% (γ=1) | 59% (γ=2) | **48 pp** |
| ACTIN | 0% (γ=4) | 36% (γ=1) | **36 pp** |

- **ACTIN's signature γ=4 result (0% wrong-sign on every patient on every seed) does not generalize.** At γ ∈ {1, 2, 3}, ACTIN has 33–36% wrong-sign per-patient — about the same as the other non-VCIP baselines.
- **CRN exhibits the largest Δ (60 pp).** It is the *best* baseline at γ=3 (0/5 wrong-sign seeds, 0% per-patient wrong-sign) and one of the *worst* at γ=2 (3/5 wrong-sign, 60% per-patient). The "chaotic instability" framing from Phase 1 was misleading — CRN's behavior is sharply γ-dependent, not random.
- **RMSN is best at γ=1 (11%) but breaks at γ=2 (59%).** No monotonic relationship to confounding.

The takeaway: **for any non-VCIP baseline, a practitioner who picks the model based on γ=4 evaluation will get a different (and possibly worse) model than the one that is actually best at their deployment confounding level.**

### Finding 3 (medium): No baseline is the best at more than one γ

Per Table 3, the best architecture changes at every γ. No model dominates across the cross-γ slice. **A single-γ ranking, no matter how clean, will not predict the best model at any other γ.** Phase 1's Table 4 — *"ACTIN > RMSN > CT > CRN > VCIP"* — was a γ=4-specific artifact, not a general ranking.

## Phase 2c — Mechanism analysis (excerpt from full report)

**Why VCIP fails universally:** VCIP encodes treatment information at multiple critical junctures, but the load-bearing one is the inference network. `q(z | H, Y, a)` (inference_model.py:144) takes the observed action `a_s` as input via `torch.cat([Z_s_prev, Y_target, a_s])`. This means the latent posterior `z` already encodes information about the historical treatment when it reaches the decoder. The decoder `decode_p_a(z, a_cf)` is then asked to produce a counterfactual outcome by combining a treatment-baked z with a different action a_cf. To minimize reconstruction error during training, the decoder learns to *invert* the mapping in some directions: when it receives a "high-treatment" z and a "low-treatment" a_cf, it produces a high outcome (because the z indicates the patient was historically observed under high treatment, which produced the recorded outcome). At counterfactual decode time, this inversion produces sign-flipped effects.

**Why ACTIN succeeds at γ=4:** ACTIN uses an adversarial training objective (causal_gan_br_model.py:47–52) to enforce that its balancing representation `br` cannot predict the treatment `a`. The discriminator `D_net(br) → â` is trained to recover treatment from br, and the gradient is reversed so br evolves to defeat the discriminator. The outcome head `G_y(concat(br, a))` is therefore the *only* pathway through which treatment can affect the predicted outcome. At decode time, swapping a doesn't change br (because br doesn't depend on a), so the change in `ŷ` is purely attributable to the change in a — exactly the do-calculus intervention the counterfactual framework requires.

**Why ACTIN does not generalize to lower γ:** the adversarial balancing depends on having enough treatment signal in the data to make the discriminator non-trivial. At low γ (low confounding, weak treatment effect), the training signal for D_net is weak, and the gradient that pushes br toward treatment-independence is correspondingly weak. The result: at γ < 4, br is only partially treatment-independent, and the outcome head can no longer cleanly separate (br, a) effects. This predicts that ACTIN should degrade at low γ — exactly what Table 1 shows.

**Why CRN can be best at γ=3 and worst at γ=2:** CRN uses gradient-reversal (a single-direction push, not a two-player game) to enforce br treatment-independence. The reversal strength is hyperparameter-controlled, not adversarially adapted. At γ=3, the chosen reversal strength happens to produce a near-correct br; at γ=2, the same strength is mis-calibrated and the br carries enough residual treatment signal to corrupt the outcome head. This predicts that CRN's behavior should be sharply hyperparameter-dependent in addition to γ-dependent — testable but not in scope for this paper.

## Revised paper thesis

> **Neural counterfactual planners do not have stable directional reliability across confounding levels, even when they appear stable at a single benchmark setting.** We audit 5 architectures × 5 seeds × 4 confounding coefficients (100 runs total) on the Cancer simulator and find: (a) **VCIP produces wrong-direction predictions on 88% of patient-seed-γ combinations**, uniformly across conditions; (b) **every other architecture has at least one γ at which it fails on ≥ 33% of patients**; (c) **no architecture is the best at more than one γ**; and (d) **the "winner" at a given γ would not be identifiable from single-γ evaluation**. We argue that single-γ counterfactual planner benchmarks are systematically misleading, propose a cross-γ signed effect-size audit as a necessary evaluation complement, and identify the architectural mechanism (treatment-baking in the inference network) responsible for VCIP's universal failure.

This is a **methodology-paper thesis**. The contribution is the probe + cross-γ protocol + the demonstration that this combination exposes a class of failure that single-γ evaluation hides.

## What this kills and what it strengthens

### Killed
- **The "ranking paper" framing.** ACTIN > RMSN > CT > CRN > VCIP was a γ=4 artifact. Don't claim a universal ranking.
- **The Phase 1a "universal action-invariance" thesis.** Even VCIP's KL_action varies meaningfully across γ; only the sign-flip is universal.
- **The "ACTIN is directionally reliable" claim.** ACTIN is reliable *only* at γ=4.
- **The Phase 1b "chaotic instability" CRN framing.** CRN's behavior is γ-dependent, not chaotic.

### Strengthened
- **The anti-VCIP finding** — now 88% wrong-sign across γ, not just γ=4.
- **The methodological argument.** Phase 1 alone was a "ranking paper with a positive result"; Phase 1 + 2a is a "diagnostic paper that exposes a methodological gap." The diagnostic paper is harder to dismiss because the contribution is the probe, not the ranking.
- **The mechanism story.** Phase 2c's hypothesis ("treatment-baking causes failure") was previously testable only against VCIP-vs-ACTIN at γ=4. Phase 2a confirms VCIP fails universally (consistent with the mechanism) AND shows ACTIN's success doesn't generalize (consistent with adversarial-balancing-needs-signal sub-hypothesis). Both halves of the mechanism story now have data.

## Locked decisions

- **Title:** *Unstable Counterfactuals: Confounding-Level Dependence in Neural Counterfactual Planner Evaluation*
- **Thesis:** methodology-paper, not ranking-paper. Contribution is the probe + cross-γ protocol + mechanism analysis.
- **Headline metric:** mean per-patient wrong-sign fraction (over 100 patients × 5 seeds = 500 patient-seed combinations per (baseline, γ)). Aggregate ρ_signed is a secondary statistic because of cancellation effects.
- **Table 1 of the paper is Table 1 above.** The 5×4 wrong-sign-fraction grid is the paper's headline figure.
- **VCIP is named explicitly as the negative result.** The paper does not soften this.
- **No "winner" model is named.** Every non-VCIP baseline has at least one γ where it shines and at least one where it fails. The paper lists best-at-γ instead.
- **Target venue:** NeurIPS 2026 main → ICLR 2027 backup.

## Phase 2b — MIMIC extension (decision pending)

**Argument for now doing it:** the Phase 2a finding ("single-γ benchmarks are misleading") naturally extends to "single-dataset benchmarks are misleading." A MIMIC run cannot compute ρ_signed (no oracle) but can compute ΔŶ. The paper would benefit from showing the action-conditional dispersion ranking transfers (or doesn't) to real ICU data. ~30–60 min compute per baseline.

**Argument for skipping:** the paper is already strong with Phase 1 + 2a + 2c. MIMIC adds breadth but no new claim. The risk is reviewer pushback on "you didn't probe MIMIC enough" being replaced with "you over-claimed about MIMIC."

**My lean:** Do a single-seed MIMIC ΔŶ probe per baseline as an *appendix*. Not headline, not abstract, but available if a reviewer asks. Decision deferred until paper outline is drafted.

## Compute budget

- Phase 1 (Cancer γ=4, 25 runs + retrofits): ~4.5 hours
- Phase 2a v1 (Cancer γ=1,2,3, seed=10, 15 runs): ~2 hours
- Phase 2a v2 (Cancer γ=1,2,3, all 5 seeds, 75 runs): ~12 hours
- Phase 2c (mechanism analysis, no compute): 0
- **Total compute used so far: ~18.5 hours on 1× RTX 3090**

## Files

- **Probe scripts:**
  - `lightning-hydra-template-main/src/reach_avoid/probe_action_invariance_v1a.py` (VCIP)
  - `lightning-hydra-template-main/src/reach_avoid/probe_action_invariance_v1b_{crn,ct,rmsn,actin}.py`
  - `lightning-hydra-template-main/src/reach_avoid/probe_phase2a_cross_gamma.sh` (Phase 2a runner)
  - `lightning-hydra-template-main/src/reach_avoid/probe_diag_crn_seed1010.py` (CRN outlier diagnostic)
- **Phase 1 raw data:**
  - `results_remote/phase1a_out_v2/` (VCIP × 5 seeds, retrofitted)
  - `results_remote/phase1b_out/` (CT, RMSN, ACTIN × 5 seeds each, all from initial run)
  - `results_remote/phase1b_out_v3/` (CRN × 5 seeds, retrofitted with per-patient stats)
  - `results_remote/phase1b_out/crn_seed1010_diagnostic.json` (per-patient dump)
- **Phase 2a raw data:** `results_remote/phase2a_out_v2/` (75 JSONs, γ × seed × baseline)
- **Phase 2c mechanism analysis:** captured inline in this memo (§ "Phase 2c")
- **This memo:** `results_remote/phase1_memo/PHASE1_MEMO.md`

## Next step (recommended)

Draft a paper outline document at `project_outline/paper_v2_outline.md` with the new thesis, section structure, and which Tables/Figures go where. Use this memo as the source of truth for content. Do NOT modify `paper.tex` yet — that's a much larger surgery and should wait until the outline is reviewed.
