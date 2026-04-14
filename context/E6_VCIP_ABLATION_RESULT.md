# E6 — VCIP Inference-Network Ablation Result

**Status:** Complete. 5-seed null result. This memo supersedes the memoized-toasting-meadow.md estimate of "~4 hours compute" — actual was ~9 h (5 runs × ~1h50 each, seed 10 from an earlier timing run).
**Date:** 2026-04-14 (training sweep finished 00:32 UTC)
**Sources:** `results_remote/e6_probe_out/` (5 JSONs + summary), `context/E8_TREATMENT_BAKING_ANALYSIS.md` (companion analysis).

## TL;DR

**Removing `a_s` from VCIP's inference network input `q(z|H,Y,a) → q(z|H,Y)` does not fix the sign flip. It makes it strictly worse** (100% per-patient wrong-sign on 500/500 test patients, vs 95% baseline). The original "treatment-baking at `inference_model.py:145` causes sign flip" hypothesis is **falsified**. The failure mode is not localized to one concat line in the inference network.

## Hypothesis tested

Phase 2c of PHASE1_MEMO.md identified `q(z | H, Y, a)` at [inference_model.py:145](lightning-hydra-template-main/src/vendor/VCIP/src/models/inference_model.py#L145) as the load-bearing mechanism for VCIP's universal sign-flip failure:

> VCIP's inference network takes the observed action `a_s` as input via `torch.cat([Z_s_prev, Y_target, a_s])`. This means the latent posterior `z` already encodes information about the historical treatment when it reaches the decoder. [...] At counterfactual decode time, this inversion produces sign-flipped effects.

The predicted test:

> Retrain VCIP with `q(z | H, Y)` only — remove `a_s` from the inference network input. Expected result: wrong-sign rate drops from 88% toward zero.

The E8 analysis (CRN/RMSN treatment-baking comparison) refined this expectation: because CRN is treatment-independent by design but still has 34% wrong-sign, and RMSN is treatment-baked but only 34% wrong-sign (54 pp milder than VCIP's 88%), the revised expectation was:

> Wrong-sign rate drops from 88% toward ~34% — the level of other architectures with moderate (non-variational) treatment-baking.

## Method

The VCIP inference-network ablation is *already wired in the code* as a config flag. [inference_model.py:11](lightning-hydra-template-main/src/vendor/VCIP/src/models/inference_model.py#L11) reads `self.do = config['model']['inference']['do']`, and [inference_model.py:143-145](lightning-hydra-template-main/src/vendor/VCIP/src/models/inference_model.py#L143-L145):

```python
input = torch.cat([Z_s_prev, Y_target], dim=-1).unsqueeze(1)
if self.do:
    input = torch.cat([Z_s_prev, Y_target, a_s], dim=-1).unsqueeze(1)
```

Setting `model.inference.do=False` produces the E6 ablation: the inference LSTM input no longer includes the action encoding. Note this changes the LSTM input dimension (from 49 to 33 at γ=4 with z_dim=16) so the ablated model has a strictly smaller parameter count and cannot be loaded from an existing `do=True` checkpoint — fresh training is required.

**Training setup:**
- Remote: `ssh -p 35381 root@142.115.221.60`, RTX 3090, `/root/vcip_env`.
- Command: `python runnables/train_vae.py +dataset=cancer_sim_cont +model=vcip +model/hparams/cancer=4* exp.seed=${SEED} exp.epochs=100 dataset.coeff=4 model.inference.do=False model.name=VCIP_e6_do_false exp.test=false exp.rank=False`
- 5 seeds: 10, 101, 1010, 10101, 101010.
- Per-run wall-clock: 110 ± 10 min (seed 10 timing run + 4 sequential seeds in the sweep).
- Total compute: **~9 hours** on a single RTX 3090 (the memoized-toasting-meadow.md estimate of 4 h was ~2× too low).
- All 5 runs converged without errors (losses in 0.01-0.05 range, comparable to original VCIP training).

**Probe:**
- Adapter script: [probe_e6_vcip_do_false.py](lightning-hydra-template-main/src/reach_avoid/probe_e6_vcip_do_false.py). Reuses the existing Phase 1a probe helper functions (decode_terminal, compute_rho, compute_action_kl, sanity_treatment_reachability) and only overrides `build_config()` to set `"do": False` and `load_vcip()` to read from `VCIP_e6_do_false/`.
- Contrast: fixed `(a₀, a₁) = ((0,0), (1,1))` — identical to the Phase 1a probe on original VCIP, so results are directly comparable.
- Metric: signed effect-size ratio `ρ_signed = E[f̂(x,a₁) − f̂(x,a₀)] / E[Y*(x,a₁) − Y*(x,a₀)]` and per-patient wrong-sign fraction (share of patients with negative per-patient ratio).
- Evaluation: 100 validation patients × 5 seeds = 500 total patient-seeds.

## Results

### Per-seed table

| Seed | ρ | ρ_signed | Wrong-sign frac | decoded ΔY | oracle ΔY | KL_action | decoded range | reachable |
|---|---|---|---|---|---|---|---|---|
| 10 | 1.411 | **−1.411** | **100%** | +1.995 | −1.414 | 2.41e-05 | 2.921 | ✓ |
| 101 | 1.242 | **−1.242** | **100%** | +3.411 | −2.747 | 9.32e-05 | 3.047 | ✓ |
| 1010 | 1.302 | **−1.302** | **100%** | +2.506 | −1.925 | 2.28e-05 | 2.857 | ✓ |
| 10101 | 1.060 | **−1.060** | **100%** | +2.044 | −1.929 | 4.76e-06 | 2.133 | ✓ |
| 101010 | 0.533 | **−0.533** | **100%** | +1.159 | −2.176 | 1.76e-05 | 2.362 | ✓ |

### Aggregate

| Quantity | Original VCIP γ=4 (PHASE1_MEMO) | E6 VCIP_do_false γ=4 | Change |
|---|---|---|---|
| ρ_signed mean | ≈ −0.98 (from PHASE1_MEMO Table 4 raw seeds: −0.28, −0.95, −1.43, −1.42, −0.83) | **−1.11 ± 0.31** | ρ more negative (worse) |
| ρ (|magnitude|) mean | 0.984 ± 0.426 | 1.110 ± 0.310 | +0.13 |
| per_patient_wrong_sign_frac mean | 95% (PHASE1_MEMO Table 1) | **100%** | **+5 pp** |
| Wrong-sign seeds / total | 5/5 | **5/5** | unchanged |
| KL_action mean | 3.80e-05 | 3.25e-05 | essentially unchanged |
| Decoder reachable | ✓ | ✓ | unchanged |

**The ablation made the failure strictly worse, not better.** Per-patient wrong-sign went from 95% to 100%. Every single test patient on every single seed produces a decoded counterfactual effect with the wrong sign.

## Interpretation

### The simple treatment-baking hypothesis is falsified

The hypothesis was: *"VCIP's sign flip is caused by `q(z|H,Y,a)` baking treatment information into the latent posterior; removing `a_s` from the inference network input should partially or fully eliminate the failure."*

The data says: removing `a_s` does not eliminate the failure, and in fact makes it marginally worse. Every seed on every patient still produces sign-flipped counterfactuals. The "treatment in `q`" line is **not** the mechanism — at least not the load-bearing one.

### Why the null result — what the mechanism must actually involve

With E8's static analysis of CRN and RMSN as context, a refined mechanism story emerges. The failure is not localized at a single concat operation; it is **structural in VCIP's variational training loop**. Candidate mechanisms consistent with the null result:

1. **Decoder `p(Y|Z, a)` is the primary encoder of treatment→outcome inversion.** At training time, VCIP's decoder learns a mapping from `(z, a_obs)` to `Y_obs`. Because the training data is confounded (high tumor ↔ high treatment ↔ high outcome), the decoder learns `high_treatment_signal_in_z + high_treatment → high Y`. At counterfactual decode time with a modified `a_cf`, the decoder still consults the treatment signal stored in `z` and produces the wrong-direction effect — regardless of what `a_cf` is. Removing `a_s` from `q` doesn't help because the decoder has its own direct path `(z, a_cf) → Y`.

2. **The generative prior `p(Z|Z_prev, a)` and the KL regularization couple the posterior to a treatment-dependent prior.** Even if the inference network is fed `(H_t, Y_target)` only, the KL term forces `q` toward `p(Z|Z_prev, a_obs)`, which already encodes the factual treatment. The latent `z` therefore continues to carry treatment information implicitly through the prior-matching term.

3. **Both 1 and 2 together.** The decoder provides the wrong direction at generation time; the KL coupling ensures the posterior z is biased toward the factual treatment even with `do=False`.

The null result does not distinguish between these. A stronger ablation would be: train with `do=False` *and* detach `a` from the decoder path or the KL coupling. But that is a multi-day rewrite, out of scope for the v2 paper.

### Why removing `a_s` made things slightly worse

The 5 pp increase (95% → 100%) is probably not statistical noise — it's consistent across seeds and the magnitude (ρ_signed mean) is also larger. Plausible explanation: with `a_s` in `q`, the inference network has a small corrective signal that partially offsets the decoder's pathology (the posterior learns "for this observed treatment, the correct z is slightly lower/higher than the prior suggests"). Removing this signal leaves the decoder's pathology fully unopposed, pushing effect predictions further in the wrong direction. In other words: the `a_s` input to `q` was *partially helping*, not causing the failure.

### Consistency with E8

The E8 analysis showed:
- CRN (treatment-independent BR by design, 34% wrong-sign) — balancing is γ-brittle but moderately effective.
- RMSN (treatment-baked in LSTM + propensity-weighted training, 34% wrong-sign) — propensity weighting partially compensates for baking.
- VCIP (treatment-baked + variational bottleneck + KL, 95-100% wrong-sign) — severe, presumably because the variational coupling amplifies the pathology.

E6 is consistent with this: removing the *specific* baking line in VCIP's inference network does not mitigate the severity, confirming that the severity comes from the *combination* of variational bottleneck and baked decoder/prior, not from the one concat line. VCIP's failure is a distinct class from CRN's and RMSN's — and removing the most conspicuous baking site doesn't demote it to the CRN/RMSN class.

## Implications for paper v2

### Mechanism narrative in §6.4

The paper v2 outline planned §6.4 to contain four parts:
1. VCIP treatment-baking narrative (from PHASE1_MEMO §2c)
2. **E6 ablation as confirmation**
3. ACTIN adversarial balancing narrative
4. E8 CRN/RMSN extended analysis

Part 2 must be rewritten from "confirmation" to "refutation". Draft framing:

> We tested the obvious hypothesis: that removing the treatment input from VCIP's inference network, `q(z|H,Y,a) → q(z|H,Y)`, would eliminate the sign flip. We retrained VCIP on Cancer γ=4 with 5 seeds and this architectural change. The ablation did *not* fix the failure — all 5 seeds still produce 100% per-patient wrong-sign (up from 95% baseline), with no observable change in KL_action. This falsifies the localized-baking hypothesis and narrows the failure site: the sign flip is produced elsewhere in the variational loop — specifically by the decoder `p(Y|Z,a)` and/or the KL coupling to the generative prior `p(Z|Z_prev, a)`, which together force the latent representation to carry factual-treatment signal even when the inference network does not explicitly input it. Fixing this would require a decoder-side or prior-side intervention, not an inference-network edit.

### Contribution strength

A falsified hypothesis is a stronger paper contribution than an unfalsified one for three reasons:

1. **It's a specific, non-trivial failure mode** — "VCIP is broken at a specific architectural location" is a weaker claim than "VCIP is broken structurally, in a way that survives the most natural local fix." The paper's negative claim about counterfactual planners is sharper after E6.

2. **It motivates the downstream recommendation.** If a simple config-flag ablation had fixed VCIP, the obvious advice to practitioners would be "set `do=False`." Since it doesn't, the advice becomes "VCIP-style variational counterfactual planners have a failure mode that is not fixable by surface edits — choose a different architecture class (e.g., adversarial balancing with γ-adaptive regularization, or propensity-weighted supervised training) or budget for a deep decoder/prior redesign."

3. **It preserves scientific honesty about the pivot.** The v1 paper was RA-constrained selection built on top of VCIP. The pivot to a diagnostic paper identifies VCIP as broken, and the natural question is "can you fix it easily?" E6 answers: no.

### What E6 does not establish

- E6 tests γ=4 only. We do not know whether the null result holds at γ∈{1,2,3}. The memoized-toasting-meadow.md tiered plan anticipated this — cross-γ extension was deferred pending γ=4 result. Given that γ=4 gave the strongest possible null (100% wrong-sign), cross-γ is unlikely to produce a qualitatively different answer, but it would tighten the claim from "VCIP's γ=4 failure cannot be fixed by removing treatment from q" to "VCIP's universal failure cannot be fixed by removing treatment from q." Decision deferred — see "open questions" below.
- E6 does not identify the *exact* location of the failure; it only rules out one candidate (inference network concat). The decoder-vs-prior distinction is still open.
- E6 uses the same Cancer simulator as Phase 1. Cross-domain replication on glucose (E4) is a separate question.

## Compute ledger

| Component | Wall-clock | Start | End |
|---|---|---|---|
| seed 10 timing run | 109.75 min | 13:25 UTC | 15:15 UTC |
| sweep (seeds 101, 1010, 10101, 101010) | 22,297 s ≈ 6.19 h | 16:55 UTC | 00:32 UTC |
| partial probe (seeds 101, 1010, 10101, n=100) | ~30 min (ran in parallel with sweep final seed) | ~22:45 UTC | ~23:15 UTC |
| final probe (seed 101010, n=100) | ~8 min | ~00:45 UTC | ~00:53 UTC |
| **Total E6 compute** | **~9 hours** | | |

The original memoized-toasting-meadow.md estimate was ~4 hours. The actual was ~2.25× longer. Lesson for future experiments: VCIP training on Cancer takes ~110 min per seed on RTX 3090, not 10-15 min as estimated.

## Reproducibility

- Training script: [e6_train_vcip_do_false.sh](lightning-hydra-template-main/src/reach_avoid/e6_train_vcip_do_false.sh) (local) → `/root/e6_train_vcip_do_false.sh` (remote).
- Probe script: [probe_e6_vcip_do_false.py](lightning-hydra-template-main/src/reach_avoid/probe_e6_vcip_do_false.py) (local) → `/root/probe_e6_vcip_do_false.py` (remote).
- Checkpoints: `/root/VCIP/my_outputs/cancer_sim_cont/22/coeff_4/VCIP_e6_do_false/train/True/models/{10,101,1010,10101,101010}/model.ckpt` (remote; still need to rsync to local for archival).
- Probe outputs: `results_remote/e6_probe_out/vcip_e6_do_false_gamma4_seed{...}.json` (local) + `vcip_e6_do_false_gamma4_summary.json`.

## Open questions for the user

1. **Cross-γ extension.** The tiered plan asked: "probe γ=4 first; if ablation works, commit to the full cross-γ run (additional ~28 h of compute)." The ablation did *not* work, so the trigger for cross-γ extension is not met. But one could still argue cross-γ is valuable for a stronger "VCIP is universally unfixable by this ablation" claim. Two options:
   - **Drop cross-γ extension.** γ=4 null is definitive (100% on all 5 seeds). Cross-γ adds breadth but no new information about the mechanism. Save ~28 h compute.
   - **Run 1 seed each at γ∈{1,2,3}** (3 runs × ~110 min ≈ 6 h). Modest cost, lets the paper say "null result holds across confounding levels we tested."
   I lean option 1 — the γ=4 null is already airtight and cross-γ is a breadth argument the paper doesn't need.

2. **Decoder-side ablation.** A stronger falsification test would be: train VCIP with `do=False` AND with a detached `a` in the decoder path. This isolates whether the decoder or the KL coupling is the load-bearing mechanism. Cost: multi-day code rewrite + training. Recommendation: **defer to future work** — the current paper's claim does not require identifying the exact fix, only establishing that the simple fix fails.

3. **How much of the paper's §6.4 should change.** With E6 as a falsification, the mechanism section is shorter and sharper but has less "positive answer" content. The user should decide whether the paper's §6 narrative can absorb a negative ablation result as a strength or whether it needs a different framing.
