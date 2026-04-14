# Paper v2 Outline — Directional Probe Framing

**Status:** Draft outline. Review before modifying `paper.tex`.
**Sources of truth:** `results_remote/phase1_memo/PHASE1_MEMO.md` (2026-04-13) for experimental content; `.claude/plans/fuzzy-riding-castle.md` for the Option B framing decision; current `project_outline/paper.pdf` for surviving theoretical scaffolding.

## Context for this outline

The current `paper.tex` is organized around **reach-avoid constrained selection** as the contribution: §4 defines the RA feasibility indicator, §5 proves RA ranking is more robust than ELBO ranking, §6 reports RA-vs-ELBO selection numbers.

Two forces require a rewrite:

1. **Option B decision.** User confirmed (plan `fuzzy-riding-castle.md`) that the abstract can be methodological. The contribution shifts from "RA-constrained selection method" to "reach-avoid-style probe + cross-γ audit protocol."
2. **Probe-instrument mismatch.** The 100-run empirical dataset in `PHASE1_MEMO.md` does **not** measure reach-avoid feasibility. It measures a *signed effect-size ratio* `ρ_signed = E[ŷ(a₁) − ŷ(a₀)] / E[y*(a₁) − y*(a₀)]` and its per-patient variant, the *wrong-sign fraction*. This is a directionally-valued binary probe, not an in-set feasibility probe.

The resolution: the paper introduces **a family of binary-valued directional probes** for counterfactual planners, of which (a) reach-avoid feasibility and (b) signed effect-size ratio are two concrete instances. The set-coarsening argument in Thm 1 applies to any binary probe; the empirical §6 uses the signed probe because that is what the data measures; the reach-avoid machinery survives as the canonical theoretical case and as motivation.

## Planned experiments (committed by user 2026-04-13)

Five experiments from `memoized-toasting-meadow.md` are committed for inclusion. They slot into §6 and §7 as follows:

| ID | Experiment | Cost | Dependency | Lands in |
|---|---|---|---|---|
| **E1** | MIMIC propensity / confounding estimate — estimate the effective γ on real ICU data, argue where Cancer benchmark γ values sit relative to ICU deployment | analysis only, ~2–3h, no compute | MIMIC-Extract outputs already local | §6.5 deployment-probe sidebar + §7 discussion |
| **E3** | ~~Cross-γ extension to γ ∈ {5,6,8}~~ **DEFERRED** to future work — would require 75 retraining runs (no checkpoints at γ > 4) | — | deferred | future work paragraph in §7 |
| **E4 (min-viable)** | Train CRN/CT/RMSN/ACTIN on glucose at γ=4 only; run wrong-sign probe with existing VCIP glucose checkpoints — second-domain replication at a single point | 4 baseline trainings + probe eval | glucose data exists at γ=4; code from Cancer probe is reusable | new §6.6 (second domain) |
| **E6** | VCIP ablation — retrain VCIP with `q(z \| H, Y)` only (remove `a_s` from inference-network input, `inference_model.py:144`), then rerun the cross-γ probe | ~1 day engineering + ~4h compute, 5 seeds × 4 γ = 20 runs | code change + retraining | §6.4 mechanism analysis — the single strongest confirmation of the treatment-baking hypothesis |
| **E8** | CRN/RMSN representation treatment-baking analysis — probe whether the balancing representations in CRN and RMSN encode treatment information (analogous to VCIP's `q(z\|H,Y,a)` failure) | analysis only, no compute | existing checkpoints | §6.4 mechanism analysis — generalizes the treatment-baking story beyond VCIP |

**Execution order (recommended).** E1 and E8 first — both are zero-compute analysis passes that sharpen the narrative. E6 next — the highest-value experiment and the one that makes the mechanism claim falsifiable. E3 and E4 in parallel if checkpoints exist; skip or defer if they require retraining baselines from scratch.

**Verification complete (2026-04-13).**
- **Cancer γ ∈ {5,6,8}:** no checkpoints exist. Every `coeff_*` directory across `results_remote/` and `lightning-hydra-template-main/src/vendor/VCIP/my_outputs/` caps at `coeff_4`. E3 as originally scoped = 75 retraining runs (multi-day, multi-GPU).
- **Glucose baselines:** only VCIP is trained (`results_remote/glucose/glucose_sim_models/glucose_sim/22/coeff_4/VCIP/` — 5 seeds, single γ=4). CRN, CT, RMSN, ACTIN have no glucose checkpoints. Glucose data exists only at γ=4.

**Scoping decision (committed 2026-04-13, Option 4):**
- **E3 — DEFERRED** to future work. The existing γ ∈ {1,2,3,4} grid already supports the core "no architecture is best at more than one γ" claim; extending to higher confounding is breadth, not depth.
- **E4 — MINIMUM VIABLE.** Train CRN, CT, RMSN, ACTIN on glucose at γ=4 only (4 new trainings), then run the wrong-sign probe using the existing VCIP glucose checkpoints as the fifth architecture. This tests second-domain replication at a single point — whether the 5-architecture wrong-sign ordering at γ=4 on Cancer also holds on glucose. Not a full cross-γ replication, but sufficient to say "the Cancer pattern is not simulator-specific."
- E1, E6, E8 proceed as originally scoped.

**What these experiments change in the v2 thesis.** E6 is the largest narrative shift: if the ablation succeeds (VCIP without treatment-baking no longer wrong-signs), the mechanism claim moves from *hypothesized* to *confirmed by counterfactual ablation*, which is the strongest form of causal evidence available for a code-architectural claim. E1 addresses review_v1 concern #1 (MIMIC evaluation weakness) by grounding the Cancer γ-range in a real ICU propensity estimate. E3/E4 address review_v1 concern #3 (novelty — extending the cross-γ protocol across simulators strengthens the methodological contribution). E8 addresses the memo's Phase 2c limitation that the mechanism story was previously only validated against VCIP.

## Proposed title options

1. **Directional Probes for Neural Counterfactual Planners: Cross-γ Audit Reveals Confounding-Level Instability**
2. **Set-Coarsening Diagnostics for Counterfactual Planning: Wrong-Sign Audit Across Confounding Levels**
3. **Reach-Avoid and Wrong-Sign Probes: A Cross-γ Audit of Neural Counterfactual Planners**
4. *(memo's locked title)* **Unstable Counterfactuals: Confounding-Level Dependence in Neural Counterfactual Planner Evaluation**

**Recommendation:** #1 — keeps "probe" and "cross-γ audit" in the title (the two methodological contributions), drops "reach-avoid" from the title itself (since the headline probe is no longer RA), while leaving RA as a canonical example in §4.

## Thesis (committed methodology framing)

> Neural counterfactual planners do not have stable directional reliability across confounding levels, even when they appear stable at a single benchmark setting. We introduce a family of binary-valued *directional probes* — reach-avoid feasibility and signed effect-size ratio are two canonical instances — and prove that set-coarsening makes such probes robust to variational approximation error (Thm 1) and to bounded hidden confounding (Thm 6). We apply a cross-γ audit protocol to 5 neural architectures × 5 seeds × 4 confounding levels (100 runs) on the Cancer simulator and find: (a) VCIP produces wrong-direction predictions on 88% of patient-seed-γ combinations, uniformly across conditions, with an architecturally identified mechanism (treatment-baking in the inference network); (b) every other architecture has at least one γ at which it fails on ≥33% of patients; (c) no architecture is best at more than one γ; (d) the "winner" at any given γ would not be identifiable from single-γ evaluation. Single-γ benchmarks are systematically misleading; a directional probe under a cross-γ protocol is a necessary evaluation complement.

## Section-by-section structure

### §1 Introduction
- Motivate clinical counterfactual planning (range targets, path safety) as the original reach-avoid concern — **keep this paragraph from current paper**.
- Pivot: point out that ELBO-based planners can fail *directionally* (the sign of the counterfactual effect is wrong), not just in magnitude.
- Introduce "directional probe" concept: any binary-valued verdict that coarsens a continuous model output.
- List contributions:
  1. Two canonical directional probes (RA feasibility, signed effect-size ratio) unified under a set-coarsening framework.
  2. Thm 1 (reworded): verdict robustness of directional probes under bounded variational error.
  3. Thm 6 / Prop 7: Rosenbaum sensitivity for probe verdicts under sequential hidden confounding, tightened under time-invariant confounders.
  4. Cross-γ audit protocol applied to 5 architectures × 4 γ levels (100 runs).
  5. Mechanism analysis: VCIP's inference-network treatment-baking, ACTIN's adversarial balancing, and why neither is stable across γ.
  6. Action-invariance decoder diagnostic (was §6.6, promoted).

### §2 Related Work
- Counterfactual estimation over time (unchanged).
- Safe RL / shielding (shorten — less central now).
- Evaluation methodology for counterfactual planners (expand — this is the neighborhood we're now in).
- Rosenbaum sensitivity / distributional robustness (expand — now directly load-bearing for §5.3).
- Reach-avoid control (keep — motivates the canonical probe).

### §3 Background: VCIP
- Unchanged from current paper.

### §4 Method: Directional Probes for Counterfactual Planners
- **§4.1 Binary-valued probes via set coarsening** *(new framing subsection).* Define a directional probe as any map `B: (ŷ, simulator) → {0, 1}` that coarsens a continuous predicted trajectory to a binary verdict. Key property: the set of continuous outputs mapping to 1 vs. 0 has positive measure, so small perturbations do not flip verdicts except at the boundary.
- **§4.2 Reach-avoid feasibility** *(was §4.1–4.2 of current paper).* Keep the definition, target set 𝒯, safety set 𝒮, and the sigmoid soft-indicator machinery. Frame as the canonical set-based probe for range-target clinical planning.
- **§4.3 Signed effect-size ratio and wrong-sign verdict** *(new).* Define `ρ_signed(f) = E[f̂(x, a₁) − f̂(x, a₀)] / E[Y*(x, a₁) − Y*(x, a₀)]` under a fixed treatment contrast `(a₀, a₁)`. The per-patient wrong-sign verdict is `B_ws(x) = 𝟙{ρ_per_patient(x) < 0}`. This is what PHASE1_MEMO measures.
- **§4.4 When to use which probe.** RA feasibility requires a domain-specified target/safety set; signed effect is set-free but requires a reference contrast. Both coarsen the continuous predicted trajectory to a binary verdict, so Thm 1 applies to both.
- **DROPPED:** current §4.3 constrained-selection rule (Eq. 8) and Algorithm 1. The paper is no longer a selection method.

### §5 Theory: Probe Reliability
- **§5.1 Verdict robustness under variational error.** Reword current Thm 1 to state: *any binary-valued probe whose verdict has margin `> 2ε_VI + boundary terms` is preserved under the variational approximation*. The proof is unchanged — the set-coarsening argument applies to both probes. Currently Thm 1 talks about reach-avoid specifically; the rewrite makes it a general result with RA as Corollary A and signed-effect as Corollary B.
- **§5.2 Sensitivity to hidden confounding** *(promoted from current §5.3).* Keep Thm 6 (sequential Rosenbaum), Prop 7 (time-invariant tightening), Corollary 8 (combined margin). These now form the theoretical backbone of the cross-γ story in §6: Thm 6 says *how much a probe verdict can drift under Γ-bounded hidden confounding*; §6 shows empirically that the drift is real and architecture-dependent.
- **DROPPED to appendix:** Prop 3 (Hoeffding deployment bound), Rem 2 (Bernstein), Prop 4 (constrained-selection η bound), Prop 5 (hard-filter Pareto optimality). None of these are load-bearing for a diagnostic paper.

### §6 Experiments: Cross-γ Audit
- **§6.1 Setup.** Cancer simulator, 5 architectures (VCIP, CRN, CT, RMSN, ACTIN), 5 seeds, γ ∈ {1,2,3,4} (extended to {5,6,8} via **E3** if checkpoints available), n=100 patients, τ=6. Signed effect-size ratio under `(a₀, a₁) = ((0,0), (1,1))` constant over τ steps. Wrong-sign fraction = share of patients with negative per-patient ratio.
- **§6.2 Phase 1 result: headline wrong-sign grid.** PHASE1_MEMO Table 1 (5×4 mean per-patient wrong-sign fraction) as the headline table. Key callouts: VCIP 88% mean, ACTIN 26% mean, no architecture is best at more than one γ.
- **§6.3 Phase 2a result: cross-γ instability.** PHASE1_MEMO Table 3 (best architecture by γ). No monotone relationship between γ and rank. CRN has Δ=60pp between its best and worst γ; RMSN Δ=48pp; ACTIN Δ=36pp. **Extended rows from E3 (γ ∈ {5,6,8})** if checkpoints exist: tests whether the instability pattern continues, inverts, or plateaus in the high-confounding regime.
- **§6.4 Mechanism analysis.** Three parts:
  1. **VCIP treatment-baking** — PHASE1_MEMO §2c verbatim-ish: `q(z|H,Y,a)` at `inference_model.py:144` (verify before paper insertion).
  2. **E6 VCIP ablation** *(new, largest single contribution).* Retrain VCIP with `q(z|H,Y)` only (`a_s` removed from inference-network input). Rerun cross-γ probe. *Expected result:* wrong-sign rate drops from 88% → <20% across γ, confirming the mechanism by counterfactual ablation. *Failure mode:* if wrong-sign persists, the treatment-baking hypothesis is wrong and the mechanism claim needs rewriting — this is a falsifiable, load-bearing experiment.
  3. **ACTIN adversarial balancing** — current Phase 2c narrative: `causal_gan_br_model.py:47–52`, why ACTIN succeeds only at γ=4.
  4. **E8 CRN/RMSN representation probe** *(new, analysis-only).* Probe whether CRN's gradient-reversal balancing and RMSN's representation encode treatment information analogously to VCIP's `q(z|H,Y,a)`. If yes, the "treatment-baking" story generalizes across architectures. If no, CRN/RMSN γ-dependence needs a different explanation (e.g., balancing-strength mis-calibration).
- **§6.5 Action-invariance decoder diagnostic** *(promoted from current §6.6).* Three-regime framework (oracle / optimistic / certified). Model feasibility rate as deployment readiness diagnostic. **E1 MIMIC propensity estimate** lands here as a sidebar: estimate effective γ on real ICU data via a propensity-score model, locate it relative to Cancer γ ∈ {1,…,4} (or extended {1,…,8} from E3), and argue whether Cancer's γ range actually brackets ICU deployment confounding. Answers review_v1 concern #1 (MIMIC empirical weakness) by grounding the γ-sweep in a real clinical regime.
- **§6.6 E4 Second-domain replication: glucose simulator (γ=4 only)** *(new, min-viable scope).* Train CRN, CT, RMSN, ACTIN on glucose γ=4 (VCIP already trained), then run the wrong-sign probe using the same `(a₀,a₁)=((0,0),(1,1))` contrast. This is a *single-point* second-domain replication — tests whether the 5-architecture wrong-sign ordering at γ=4 on Cancer also holds on a different simulator. Not a full cross-γ replication. *Best case:* same ordering replicates (VCIP worst, ACTIN best at γ=4), supporting "Cancer-specific patterns generalize." *Worst case:* ordering changes, meaning the Cancer γ=4 ordering is not universal — the paper must scope claims to simulator-specific findings.
- **§6.7 Reach-avoid probe replication** *(optional appendix teaser).* Very short paragraph — a single sentence referring to Appendix X noting that the set-coarsening theorem also applies to RA feasibility, with a reference to the original §6.1–6.3 numbers now in the appendix.
- **DROPPED from main text:**
  - Current §6.1 (Cancer RA-vs-ELBO selection, Table 1) → appendix
  - Current §6.2 (γ-sweep of RA-vs-ELBO, Table 2) → appendix
  - Current §6.3 (MIMIC Table 3) → appendix. MIMIC Phase 2b is deferred per memo; this table stays as an ancillary deployment-probe example, not main contribution.
  - Current §6.4 (Model-agnostic RA filtering, Table 4) → replaced by Phase 1 Table 1.
  - Current §6.5 (Hard vs soft Lagrangian) → deleted entirely.

### §7 Discussion
- When does the cross-γ audit help most? Always — there is no single-γ result that predicts ranking at another γ. **E1 sidebar:** real ICU propensity analysis locates MIMIC-III deployment at γ ≈ X (TBD from E1), confirming that single-γ Cancer benchmarks at γ=4 do not bracket real clinical confounding.
- Failure modes: VCIP = architecturally broken (inference-network bake, **confirmed by E6 ablation**), ACTIN/CRN/RMSN = γ-specific via balancing mis-calibration (**E8 analysis** confirms/refutes analogous treatment-baking in CRN/RMSN representations).
- Second-domain generalization: **E4 glucose** result confirms/scopes the wrong-sign instability pattern.
- Toward clinical guardrails: the probe is a screening tool, not a deployment method. Deployment still requires RA-style filtering (the original paper's focus, now in appendix) or conformal safety (Appendix N).
- Limitations: (1) MIMIC Phase 2b (signed-effect on real ICU) deferred; (2) 5 architectures only; (3) γ range limited by E3 checkpoint availability; (4) wrong-sign fraction is one of many directional probes.
- Future work: MIMIC signed-effect extension (Phase 2b), action-aware latent encoders (the *fix* suggested by E6), probe cost-sensitivity at high γ, additional domains beyond Cancer+glucose.

## What survives from current paper.tex (by section)

| Current section | Fate under v2 | Where it lives |
|---|---|---|
| Abstract | rewrite entirely | §[Abstract] |
| §1 Intro | rewrite — keep range-target + path-safety paragraphs as motivation for "directional" framing | §1 |
| §2 Related Work | edit: shorten safe-RL, expand evaluation methodology + Rosenbaum | §2 |
| §3 Background | keep unchanged | §3 |
| §4.1 RA Feasibility | keep as one probe instance (§4.2) | §4.2 |
| §4.2 Soft Indicators | keep verbatim — needed for Thm 1 proof | §4.2 |
| §4.3 Constrained Selection (Eq. 8, Alg. 1) | **delete** | — |
| §5 Thm 1 (ranking robustness) | reword statement, proof unchanged — generalize to binary probes | §5.1 |
| §5 Prop 3/4 (deployment, quality) | **appendix** | App. J |
| §5 Prop 5 (hard-filter Pareto) | **appendix** | App. K |
| §5.3 Thm 6 / Prop 7 (Rosenbaum) | **promote to main §5.2** | §5.2 |
| §6.1–6.2 Cancer RA selection | **appendix** (RA probe replication) | App. F |
| §6.3 MIMIC RA selection | **appendix** | App. O |
| §6.4 Model-agnostic Table 4 | replaced by Phase 1 Table 1 | — |
| §6.5 Hard vs soft Lagrangian | **delete** | — |
| §6.6 Action-invariance + three regime | **promote to §6.5** | §6.5 |
| §7 Discussion | rewrite around new thesis | §7 |
| Appendices | mostly keep; add Phase 2a raw-data appendix, Phase 2c mechanism appendix | — |

## New content to write

1. **Abstract** — methodological, no "ACTIN wins" claim, leads with cross-γ audit + mechanism + **E6 ablation confirmation**.
2. **§1 contributions list** — 6 items as above, plus E6 ablation as a 7th (if successful).
3. **§4.1** — binary-valued probe framing (~½ page).
4. **§4.3** — signed effect-size ratio definition (~½ page).
5. **§4.4** — when-to-use-which (~¼ page).
6. **§5.1** — reword Thm 1 statement; add Corollary A (RA) and Corollary B (signed effect) as instances. Proof unchanged.
7. **§6.1** — setup for signed probe audit (most of the current §6.1 survives, but needs the probe contrast `(a₀, a₁)` specified).
8. **§6.2–6.3** — port PHASE1_MEMO Tables 1, 3, 4; extend §6.3 rows with **E3** (γ ∈ {5,6,8}) if available.
9. **§6.4** — mechanism section with four parts: VCIP treatment-baking narrative + **E6 ablation result** + ACTIN adversarial balancing narrative + **E8 CRN/RMSN analysis**. E6 is the largest single new writing task.
10. **§6.5** — promote current §6.6 (action-invariance / three regime); add **E1** MIMIC propensity sidebar.
11. **§6.6** — **E4** glucose second-domain replication (new section).
12. **§7** — rewrite, weaving E1/E4/E6/E8 results through discussion.

## What this means for the review_v1.md concerns

The `review_v1.md` raised five major concerns. Under v2:
- **#1 (MIMIC weakness):** resolved by demoting MIMIC to an appendix deployment-probe example, not main claim.
- **#2 (action-invariance undermines contribution):** resolved — action-invariance becomes §6.5 and a headline contribution, not a buried caveat.
- **#3 (novelty vs. safe RL / shielding):** partially resolved — the cross-γ audit protocol is genuinely novel; set-coarsening theory is reinterpreted for probes rather than selection.
- **#4 (ε_VI proxy-of-proxy):** still a concern; add an explicit caveat in Assumption 1.
- **#5 (δ, κ selection):** less relevant now since there is no filter threshold to tune; κ only appears in the soft-indicator realization.

## Decision checklist before paper.tex surgery

Before starting any `paper.tex` edits, the user should confirm:

- [ ] Title choice (1 / 2 / 3 / 4 / other).
- [ ] §4 structure (does RA feasibility go before or after the general binary-probe definition?).
- [ ] Whether to include a short §6.7 "RA probe replication" pointer to the appendix, or drop RA from the experimental main text entirely.
- [ ] Whether current Tables 1–4 belong in the appendix or can be deleted outright.
- [ ] MIMIC: appendix only, or appendix + one deployment-probe paragraph in §7?
- [ ] Whether to proceed directly to paper.tex edits once the above are resolved, or first draft the new abstract + §1 as a prose-only block for user review.

### Experiment sequencing decisions

- [ ] **E3/E4 checkpoint availability** — verify `results_remote/` for γ ∈ {5,6,8} Cancer checkpoints and for glucose baseline checkpoints before committing compute. If missing, decide: (a) retrain baselines (multi-day effort), (b) scope E3/E4 out of v2 and defer, or (c) run with whichever checkpoints exist.
- [ ] **E6 ablation priority** — E6 is load-bearing for the mechanism claim. Order of operations: run E6 *before* §6.4 is written so the ablation result is known when drafting. If E6 fails (wrong-sign persists after ablation), the mechanism narrative has to be rewritten, which means §6.4 cannot be finalized until E6 is done.
- [ ] **E1 and E8 parallelization** — both are zero-compute and can be done immediately. Do these first to sharpen the narrative before committing E6 engineering time.
- [ ] **Failure-mode contingency for E6** — what does the paper look like if the ablation does *not* confirm treatment-baking? Decide the fallback narrative now so there is no sunk-cost pressure later.

## Open questions that do not block the outline but matter for v2 execution

- The signed-effect probe uses `(a₀, a₁) = ((0,0), (1,1))` — is there a justification for this contrast (beyond "max vs. min")? A reviewer will ask.
- PHASE1_MEMO Table 4 shows raw per-seed ρ_signed with values up to +104 (CRN, γ=1, seed 101010). A reviewer will ask about normalization / outlier handling. The memo says "median across patients is robust to outliers" — the paper should show both the median and a trimmed-mean sensitivity analysis.
- ε_VI is estimated at 0.09–0.23 under the RA probe on Cancer. Does this estimate transfer to the signed-effect probe, or does §5.1 need a new empirical verification table?
- The Phase 2c mechanism section includes specific file:line citations (e.g., `inference_model.py:144`). These should be verified against the current VCIP codebase before going into the paper — code can move, and the citations were written ~18 hours ago.
