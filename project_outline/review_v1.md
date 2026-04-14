# Review: Reach-Avoid Constrained Selection for Safe Counterfactual Intervention Planning

## Overview
The paper proposes **RA-constrained selection**, a post-hoc safety filter layered on top of variational counterfactual planners (e.g., VCIP). Candidates ranked by ELBO are filtered through a reach-avoid criterion — terminal outcome in target set 𝒯, intermediate outcomes in safety set 𝒮 — then the best ELBO survivor is chosen. Contributions: (1) formalization, (2) ranking-robustness theorem vs. point-target ELBO, (3) Pareto-optimality of hard filtering, (4) Rosenbaum-style sensitivity analysis extended to sequential treatments (with a tighter bound under time-invariant confounding), (5) experiments on Cancer simulator + MIMIC-III, (6) a decoder-side diagnostic showing action-invariant latents.

## Strengths

- **Clean framing.** The reach-vs-point distinction is well-motivated clinically and ties cleanly to the control-theory reach-avoid literature.
- **Theory is substantive, not decorative.** Theorem 1 gives a concrete margin condition (`m_RA > 2ε_VI + …`) linking set-coarsening to robustness; Proposition 5 characterizes the Pareto frontier; Theorem 6 adapts Rosenbaum sensitivity to sequential treatments with an explicit breakdown point Γ_max.
- **Honest negative finding.** Section 6.6 / the decoder-modification study reveals that model-predicted trajectories are near action-invariant (KL ≈ 10⁻⁵) — this is reported as a *diagnostic* rather than hidden, and motivates the "three-regime framework" (oracle / optimistic / certified safety). This is the most intellectually honest part of the paper.
- **Model-agnostic evidence.** Table 4 shows RA filtering improves safety across 5 baselines, not just VCIP, supporting the "universal filter" claim.
- **Hard vs. soft filter comparison (§6.5)** directly rebuts the obvious reviewer question ("why not Lagrangian?") with both theory (Remark 1) and experiment (PID-Lagrangian equivalence).

## Major Concerns

1. **The MIMIC-III evaluation is the weak link and the paper partially admits it.**
   - Feasibility drops to 22–33% and the matched-treatment subgroup shows only **+2–3 pp** in-target improvement (vs. 9–11 pp on Cancer). Calibration MAE ≈ 10 mmHg is large relative to the [60,90] target width.
   - The "95–100% correction" headline (line 348) is measured against *model-predicted* DBP, not observed outcomes — exactly the circular evaluation the decoder diagnostic warns against. The abstract's ">95% of cases" claim should be qualified in-line, not only in §6.6.
   - The blinded intensivist eval (n=2, d=0.69) is underpowered for a NeurIPS-grade clinical claim. Consider framing explicitly as a pilot.

2. **The action-invariance finding undermines the contribution more than the paper acknowledges.** If VCIP's decoder cannot distinguish treatments in latent space, then on real data (where oracle trajectories don't exist), the RA filter is filtering predictions that carry almost no counterfactual signal. The "three-regime framework" is a reasonable recovery, but the Cancer headline numbers (9–11 pp) live in the oracle regime, which is unavailable in deployment. A reader could reasonably conclude: *the method works when you don't need it, and degrades precisely where you do.* The discussion should confront this directly rather than distribute the concession across §6.6 and Limitations.

3. **Novelty relative to safe RL / shielding.** Reach-avoid sets, shielding, and rejection sampling in RLHF are all cited, but the delta is argued mostly by domain (counterfactual planning vs. online RL). Theorem 1 (the robustness-from-coarsening argument) is the genuine novelty; the method itself is "filter then argmin," which is standard. I would lead harder on the theorem and soften "first formalization" language.

4. **Assumption 1 (bounded variational gap ε_VI)** is load-bearing for everything in §5 but ε_VI is estimated empirically via rank MAE as a proxy (line 207–208). This is a proxy for a proxy — the TV distance to the true posterior is not identifiable from held-out MAE. Worth an explicit caveat in Assumption 1 itself, not only in §6.6.

5. **Threshold δ and hardness κ selection.** Results hinge on δ ∈ (0,1) and κ ≥ 5; sensitivity is relegated to Appendix G. Since these are the user-facing knobs, a one-paragraph main-text recommendation would help.

## Minor / Presentation

- **Abstract line 18–19** ("12–24 percentage points across five baselines") needs the caveat "under oracle trajectories" — without it, the number looks like a deployment result.
- **Table 2**: Top-1 accuracy *decreases* at γ=3,4 (−4.0 and −7.0 pp). The paper frames this as "cost of safety" but the trade-off magnitude deserves a sentence in the main text, not just the table.
- **Figure 1**: the three-panel schematic is effective but (B) is hard to parse at printed size — the dashed safety band and the red × overlap.
- **Corollary 2** (κ → ∞ limit): worth stating explicitly that this is the regime used in all experiments, since the soft indicator is introduced in §4.2 and then essentially abandoned.
- **Line 61–62**: "RA scores are near-binary" — if true, this somewhat weakens the need for the soft-indicator machinery; either lean into the hard-filter story or motivate the soft form more (it's used for the theorems but not the experiments).
- **Reproducibility (line 447–450)**: "released upon acceptance" is standard but weak for NeurIPS 2026 — anonymous code at submission is now expected.
- **Citation hygiene**: "Melnychuk et al. 2025" (VCIP) is cited 6+ times; make sure the bibliography entry is stable. The RLHF rejection sampling cite (Bai et al. 2022) is relevant but the connection in line 431 is asserted without elaboration.
- **§5.1 Proposition 3** uses Hoeffding; Remark 2 upgrades to Bernstein. Consider stating Bernstein as the main result since it's what the experiments use (line 231).

## Risks for NeurIPS Review

- A hostile reviewer will zero in on: (i) the MIMIC in-target gain being 2–3 pp with n=2 blinded raters; (ii) the action-invariance result as evidence that the underlying counterfactual model is unreliable on real data; (iii) the "post-hoc filter" framing being incremental over shielding.
- The theory (Thm 1, Prop 5, Thm 6) is strong enough to carry the paper *if* the empirical claims are scoped honestly. I'd recommend reframing the abstract and §6 headline numbers to separate the oracle-trajectory results (which are the real contribution) from the MIMIC results (which are a deployment-readiness diagnostic, and should be labeled as such).

## Recommendation
**Borderline accept, leaning accept** — contingent on (a) rescoping empirical claims to foreground the oracle-regime results, (b) promoting the decoder action-invariance finding from §6.6 into the abstract/intro as a first-class contribution rather than a caveat, and (c) explicit caveats on Assumption 1's empirical verification. The theoretical contribution is genuine; the empirical story needs to stop hedging and instead own its scope.
