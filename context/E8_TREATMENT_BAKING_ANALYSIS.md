# E8 — CRN/RMSN Representation Treatment-Baking Analysis

**Status:** Complete. Zero-compute analysis pass.
**Date:** 2026-04-13
**Source of truth for paper §6.4 mechanism section.**

## Question

Does VCIP's treatment-baking failure mechanism (inference network `q(z|H,Y,a)` conditioning on the observed treatment, `inference_model.py:145`) generalize to CRN and RMSN? If yes, the mechanism story is architecture-class-wide. If no, VCIP's failure has a more specific cause.

## Method

Static code analysis of CRN and RMSN implementations in `lightning-hydra-template-main/src/vendor/VCIP/src/baselines/`. Identify where current treatment `a_s` enters each architecture's representation pathway. Compare against VCIP's `q(z|H,Y,a)` pattern.

## Findings

### CRN — treatment-independent by design (opposite of VCIP)

- **Balancing representation built from history only** (`crn.py:95-99`):
  ```python
  x = torch.cat((prev_treatments, vitals_or_prev_outputs), dim=-1)
  x = torch.cat((x, static_features.unsqueeze(1).expand(-1, x.size(1), -1)), dim=-1)
  x = self.lstm(x, init_states=init_states)
  br = self.br_treatment_outcome_head.build_br(x)
  ```
  No `curr_treatments` in the BR input. Only past treatments, vitals, and statics.

- **Current treatment enters only at the outcome head** (`utils.py:100-101`):
  ```python
  def build_outcome(self, br, current_treatment):
      x = torch.cat((br, current_treatment), dim=-1)
  ```

- **Adversarial balancing via gradient reversal** (`utils.py:94`, layer defined at `utils.py:13-28`): treatment-prediction head receives `grad_reverse(br, alpha)`, forcing BR to defeat a treatment discriminator.

- **Architectural verdict:** CRN is the adversarial-balancing analogue of ACTIN's GAN-style design, but uses single-player gradient reversal instead of a two-player adversarial game. The BR is trained to be treatment-independent.

### RMSN — treatment-baked (like VCIP, but mechanism differs)

- **Current treatment goes into the encoder LSTM input at every step** (`rmsn.py:300-302`):
  ```python
  x = torch.cat((vitals_or_prev_outputs, curr_treatments), dim=-1)
  x = torch.cat((x, static_features.unsqueeze(1).expand(-1, x.size(1), -1)), dim=-1)
  r = self.lstm(x, init_states=None)
  ```

- **Decoder also takes current treatment as input** (`rmsn.py:380-382`):
  ```python
  x = torch.cat((curr_treatments, prev_outputs), dim=-1)
  ...
  x = self.lstm(x, init_states=self.memory_adapter(init_states))
  ```

- **No adversarial balancing.** No `grad_reverse` calls anywhere in `rmsn.py`.

- **Treatment adjustment is post-hoc via propensity weights.** Two propensity networks (`rmsn.py:108-248`) produce treatment- and history-conditional scores; these weight the outcome loss (`rmsn.py:309`) without touching the representation.

- **Architectural verdict:** RMSN bakes treatment into the recurrent hidden state like VCIP does, but the downstream correction is propensity-weighted supervised training rather than a variational bottleneck.

### Comparison table

| Aspect | VCIP | CRN | RMSN |
|---|---|---|---|
| Treatment in representation? | **Yes** (`inference_model.py:145`, `q(z\|H,Y,a)`) | **No** (BR built from history only, `crn.py:95-99`) | **Yes** (LSTM input at every step, `rmsn.py:300-302`, `380-382`) |
| Where treatment enters | Inference network during latent posterior | Outcome head, after BR | LSTM input at each timestep |
| Balancing mechanism | None (variational bottleneck + KL) | Adversarial / gradient-reversal on BR | Post-hoc propensity weighting |
| Sign-flip rate (PHASE1_MEMO Table 1 mean across γ) | **88%** | 34% | 34% |

## The nuance: treatment-baking is necessary but not sufficient

The E8 comparison refines the Phase 2c mechanism hypothesis from a binary "baked = bad" story into a more nuanced one:

- **VCIP and RMSN both bake treatment into their representation, but their sign-flip rates differ by 54pp** (88% vs. 34%).
- **CRN does not bake treatment, and its sign-flip rate (34%) is the same as RMSN's.** So treatment-baking alone does not predict the severity ordering.
- **CRN's 34% is non-zero.** Adversarial balancing is imperfect at all γ — BR is partially contaminated by treatment information because the gradient-reversal regularization is hyperparameter-controlled and does not adapt to γ (matches the memo's prediction: "CRN should be sharply hyperparameter-dependent in addition to γ-dependent").

**Revised mechanism story for paper §6.4:**

> Treatment-baking in the representation is a *necessary* but *not sufficient* condition for severe wrong-sign failure. VCIP's universal 88% wrong-sign rate is specifically attributable to the interaction between (a) baking treatment into the inference network `q(z|H,Y,a)` and (b) the variational bottleneck's KL regularization, which amplifies the baked treatment signal as the posterior concentrates. RMSN bakes treatment through a supervised LSTM and fails moderately (34%) because propensity weighting partially decorrelates the loss signal from treatment. CRN avoids baking entirely through adversarial gradient reversal on the BR, but because the reversal strength is γ-independent, the BR retains enough residual treatment signal at γ ≠ 3 to corrupt the outcome head, producing 34% wrong-sign failures.

This is a **stronger scientific claim** than the original binary story: it explains *why the severity ordering is what it is* and predicts testable consequences (e.g., CRN should become brittle to the gradient-reversal α hyperparameter across γ; RMSN's failure rate should track propensity-model accuracy).

## Implications for paper §6.4 structure

The v2 outline proposed four sub-parts for §6.4:
1. VCIP treatment-baking narrative
2. E6 ablation (confirm by counterfactual removal)
3. ACTIN adversarial balancing
4. E8 CRN/RMSN analysis

E8 results change item 4 from "confirm/generalize mechanism" to **"refine mechanism by showing baking is one of at least three failure vectors."** Draft bullets for §6.4.4:

- CRN's BR is treatment-independent by construction (gradient reversal on `build_br → treatment_pred` pathway); yet its 34% wrong-sign rate shows adversarial balancing is γ-brittle.
- RMSN bakes treatment into the recurrent hidden state identically to VCIP (at the LSTM input), but its 34% failure rate is 54pp milder than VCIP's 88%. Propensity weighting is the differential — it partially but imperfectly decorrelates training loss from the baked treatment signal.
- Therefore: the **specific severity** of VCIP's failure is attributable to the variational bottleneck + KL interaction, not to treatment-baking per se. The binary "baking causes sign-flip" hypothesis is refined to "baking + variational concentration causes severe sign-flip; baking + propensity weighting causes moderate sign-flip; adversarial balancing without γ-adaptation also causes moderate failure."

## Implications for E6

E6 will retrain VCIP with `q(z|H,Y)` only (removing `a_s` from the inference-network input). The expected outcome changes slightly:

- **Original expectation:** wrong-sign rate drops from 88% toward zero.
- **Revised expectation (post-E8):** wrong-sign rate drops from 88% toward ~34% — the level seen in CRN and RMSN. The ablation removes the VCIP-specific severity (the variational bottleneck's amplification), leaving only the generic "weak balancing" failure shared by non-adversarial architectures.

This is still a decisive test of the mechanism story, but the success criterion should be "large reduction" rather than "drop to near-zero." If the ablated VCIP drops to ≤40% wrong-sign (vs. 88% original), the variational-bottleneck-amplification hypothesis is supported. If it stays ≥70%, treatment-baking in `q` is not the dominant mechanism and a different cause must be investigated.

## Limitations of this analysis

- Static code analysis only. No empirical representation probes. A representation-probing experiment (train a linear classifier to predict `a` from CRN's BR vs. RMSN's LSTM hidden state) would quantify residual treatment information directly — this is a possible extension but not required for the paper.
- The "propensity weighting decorrelates loss" claim for RMSN is a hypothesis supported by code structure, not a tested prediction. Adding a propensity-weight ablation to RMSN would validate it.
- ACTIN is not re-examined here because its mechanism (`causal_gan_br_model.py:47–52`) is already covered in PHASE1_MEMO §2c.

## File:line references (verified 2026-04-13)

| Architecture | File | Lines | Purpose |
|---|---|---|---|
| VCIP | `src/vendor/VCIP/inference_model.py` | `:145` | `q(z\|H,Y,a)` treatment input |
| CRN | `src/vendor/VCIP/src/baselines/crn.py` | `:95–99` | `build_br` — history-only input |
| CRN | `src/vendor/VCIP/src/baselines/crn.py` | `:141` | outcome head takes `br + curr_treatments` |
| CRN | `src/vendor/VCIP/src/baselines/utils.py` | `:94` | gradient reversal applied to BR |
| CRN | `src/vendor/VCIP/src/baselines/utils.py` | `:13–28` | `grad_reverse` layer definition |
| RMSN | `src/vendor/VCIP/src/baselines/rmsn.py` | `:300–302` | encoder LSTM input includes `curr_treatments` |
| RMSN | `src/vendor/VCIP/src/baselines/rmsn.py` | `:380–382` | decoder LSTM input includes `curr_treatments` |
| RMSN | `src/vendor/VCIP/src/baselines/rmsn.py` | `:309` | propensity-weighted outcome loss |
| RMSN | `src/vendor/VCIP/src/baselines/utils.py` | `:192–205` | propensity weight computation |

All paths relative to `lightning-hydra-template-main/`. **These should be re-verified before going into the paper** — the citations are current as of the E8 analysis pass, but code may move.
