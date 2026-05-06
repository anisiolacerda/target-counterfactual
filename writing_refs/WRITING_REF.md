# Writing Style Guide for Counterfactual-Planning NeurIPS Papers

**Purpose.** Distill the writing voice that NeurIPS reviewers in the counterfactual-planning subfield reward, drawn from five reference papers in this directory and (critically) from two associated review threads. Use this guide as the prose-rewrite reference for `project_outline/paper.tex`.

**Reference clusters.**

- **Cluster A — applied counterfactual planning** (closest to our subfield):
  1. *Target-Driven Policy Optimization for Sequential Counterfactual Outcome Control* — paper + reviews
  2. *Variational Counterfactual Intervention Planning to Achieve Target Outcomes* — paper + reviews

- **Cluster B — formal causal-inference / transportability** (secondary, used for theorem-statement voice and hedging vocabulary):
  3. *Transportability from Multiple Environments with Limited Experiments* (NIPS 2013)
  4. *General Transportability of Soft Interventions: Completeness Results* (NeurIPS 2020)
  5. *Partial Transportability for Domain Generalization* (NeurIPS 2024)

The macro structure of our paper should follow Cluster A (applied register, separate Related Work, Figure 1 on page 1, problem-first abstract). Theorem statements, hedging vocabulary, and the formal-mathematical register inside Section 5 should follow Cluster B.

Quotes from the reviewer threads are reproduced here verbatim to the extent the source PDFs allowed; reviewer IDs (e.g. `jjqv`, `v1xV`) are preserved so a future drafting pass can locate the exact comment.

---

## 1. Voice & Tone Summary

Cluster A papers use a clear, problem-driven voice: first-person "we", active verbs, explicit explanation of design choices in prose alongside formal statements. They open with applied/clinical motivation, then introduce the method, then validate with theory and experiments. Theorem environments are used but framed by intuition before and after, not stated cold.

Hedging is reserved for extrapolation and future-work language; core claims are stated directly with quantitative evidence. Reviewers explicitly rewarded this combination — clarity in core claims plus humility on scope — across both Cluster A review threads.

---

## 2. Structural Conventions Observed in Cluster A

- **Section ordering:** Introduction → Related Work → Background / Setup → Method → Theory (sometimes interleaved into Method) → Experiments → Discussion / Conclusion. **Both Target-Driven and VCIP-target keep a separate Related Work section.** Do not collapse it into the introduction.
- **Figure 1 on page 1:** A conceptual schematic of the problem before any formal math. Both applied references do this; the Target-Driven schematic was specifically called out as helping clarity.
- **Procedural clarity:** Algorithm boxes and step-by-step method descriptions in the main text, not the appendix. Reviewer `jjqv` (Target-Driven): praised the "very detailed procedural overview" and "details about the step-by-step flow."
- **Causal assumptions stated explicitly** in a labeled subsection, not embedded in an appendix. Failing this is the single most consistently punished pattern across both Cluster A review threads (see §10 below).
- **Running examples** that span Method → Theory → Experiments; both Cluster A papers do this with a clinical example (sepsis treatment in VCIP-target; chronic-disease management in Target-Driven).

## 3. Opening-Hook Patterns

**Cluster A formula (use this for our paper):**

> [Applied / clinical context]. [Existing methods + their gap]. [Our reformulation or proposal].

Concrete examples (paraphrased from agent reads; verify against source PDFs before committing prose):

- Target-Driven (paraphrase): "Identifying optimal intervention sequences from offline data to guide temporal systems toward target outcomes is a critical challenge in personalized medicine."
- VCIP-target (paraphrase): "To overcome [the limitation of pure prediction], we propose Variational Counterfactual Intervention Planning (VCIP)..."

**Cluster B formula (formal-theory register, used in transportability papers — useful for our Section 5 opener but not for the abstract):**

> [Broad scientific motivation about generalization across domains]. [Narrow to formal problem].

Verbatim openings:

- Bareinboim & Pearl (NIPS 2013, p. 1): *"Transporting and synthesizing experimental knowledge from heterogeneous settings are central to scientific discovery."*
- Correa & Bareinboim (NeurIPS 2020, p. 2): *"Generalizing causal knowledge across disparate domains (i.e., populations, settings, environments) is at the heart of many inferences across the empirical sciences as well as AI."*
- Zhang et al. (NeurIPS 2024, p. 1): *"In the empirical sciences, the value of scientific theories arguably depends on their ability to make predictions in a domain different from where the theory was initially learned."*

**Use Cluster A for our Abstract and Introduction.** Use a Cluster B-flavored sentence to open Section 5 (Theory).

---

## 4. Phrase Bank (drop-in reusable phrases)

Cluster A applied register:
- "We **formulate** [problem name] as a [formal structure]..."
- "We **propose** [method name], which combines [Technique A] with [Technique B] in a [novel way / new setting]..."
- "Empirically, we demonstrate that [mechanism] yields [observed effect] under [conditions]."
- "Our setting differs from [closest related framework] in that [specific structural difference]."

Cluster B formal register (for Section 5 prose and proof sketches):
- "Under [Assumptions k, m], we establish that..."
- "Let X, Y, Z be ... such that ... ."
- "Without loss of generality, suppose..."
- "We make the following assumption."
- "is identifiable from"
- "Sufficient and necessary condition(s)"
- "We adapt the notion of ... introduced in [n]." (NeurIPS 2024, p. 3)
- "Proofs are deferred to the Appendix."
- "is related to but distinct from"
- "this guarantee is non-trivial whenever..."

Forbidden in our rewrite (anti-phrases — see §11):
- "This paper argues that..."
- "...is universally broken"
- "...stably wrong"
- "We are the first to..."

---

## 5. Theorem-Statement Template

Cluster B theorem-statement form (use this for our Theorems 1, 3 and Proposition 4):

> **Theorem N** (Short descriptive name). *Let X, Y, Z be ... . Suppose Assumptions k1, k2, ... hold. Then `<conclusion expression>` where `<notation defined inline>`.*

Verbatim example (Correa & Bareinboim NeurIPS 2020, p. 6):

> *"Theorem 2. Let Y, X, W ⊂ V, W ∩ Y = ∅, σ_X be any intervention, and G_{σX} the corresponding interventional graph. Then, the effect of σ_X on Y conditioned on W is given by..."*

**Reviewer-flagged precision rule (g91d on VCIP-target):** *"The claim of Theorem 4.1 is somewhat ambiguous. It might be clearer to modify the claim to state that the intervention sequence that minimizes Equation (6) is an epsilon-plus-epsilon2-optimal solution..."*

Lesson: every theorem statement in our paper should explicitly name the precise ε bound (not "approximately optimal"), state the assumption set used, and identify the regime where the bound is tight versus the regime where it is conservative. Apply this to Theorem 1 (state tightness in the κ → ∞ hard-filter limit; state conservatism for small κ) and Theorem 3 (state non-vacuity threshold Γ < Γ_max(τ, SR_0); state that Proposition 4 gives the horizon-independent tightening).

## 6. Definition-Introduction Template

> One sentence of informal motivation framing why the concept is needed.
> `\begin{definition}` formal statement `\end{definition}`
> Immediate sentence or paragraph using the new concept (e.g. via `\begin{example}`).

Example (Zhang et al. NeurIPS 2024, p. 3):
> *"To describe more general discrepancies in the mechanisms between the SCMs, we adapt the notion of domain discrepancy and selection diagram introduced in [19]."*
> Then: *"Definition 2 (Domain Discrepancy). ..."*
> Then: immediate use in the next sentence.

Apply this pattern to Definition 1 (Binary-Valued Directional Probe) in our Section 4: motivate it as the natural object for evaluating a continuous predictor against a discrete clinical question, define it formally, and immediately instantiate it as Examples 1 and 2 (reach-avoid; signed effect-size).

## 7. Citation Conventions

- **Inline parenthetical** for prior work in the body: `\citep{}`.
- **Narrative integration** for foundational concepts (the work *is* the citation, not parenthetical to it): `\citet{}`.
- **In Related Work**, prefer prose paragraphs grouped by theme over bullet lists — both Cluster A papers do this.
- **No bullet-pointed contribution lists in abstracts.** Both Cluster A papers and all three Cluster B papers state contributions as a numbered or prose list inside the introduction body, not in the abstract.

---

## 8. Hedging Vocabulary

When to hedge:
- Extrapolation beyond tested regimes ("we view this as", "this is consistent with").
- Future-work and limitations sections ("an important direction for future work").
- Comparison to related frameworks ("is related to but distinct from").

When **not** to hedge:
- Core experimental findings — state them with the supporting numbers.
- Theorem statements — state ε bounds precisely (per the g91d rule above).
- Formal definitions — these are constructive, not hedged.

Reviewer `37Nt` (Target-Driven) explicitly distinguished these registers, praising authors who candidly acknowledged "the absence of any regret or performance guarantees" while still claiming empirical robustness. Honest scope-acknowledgement is rewarded.

Phrase examples per category:
- Conservative claim: "We view this as a deliberate scope choice."
- Comparison: "is related to but distinct from"
- Tightness: "non-trivial whenever Γ < Γ_max"
- Future work: "closing this gap is an important direction for future work."

---

## 9. Reviewer-Praised Patterns (Cluster A reviews — direct quotes)

**Clarity and pedagogical flow.** Reviewer `v1xV` (Target-Driven): *"well written and nice to read."* Reviewer `jjqv` (Target-Driven) praised *"a very detailed procedural overview"* and *"details about the step-by-step flow."* Lesson: prose explanation alongside formal definitions; reviewers want to be walked through method-design choices, not just shown the equations.

**Problem-formulation novelty over algorithmic novelty.** Reviewer `whTh` (VCIP-target) praised that *"the authors formulate the task of finding effective intervention sequences as an optimization problem that maximizes the likelihood of the target outcome"*. The framing shift was identified as the contribution, not the variational machinery. Lesson for our paper: position the *probe-based audit* framing as the headline novelty, not the specific theorems.

**Explicit comparison to closest prior work.** Both Cluster A reviewer threads rewarded papers that drew sharp lines between their setting and adjacent frameworks (goal-conditioned RL, dynamic treatment regimes, model-predictive control). Failing this is the equA criticism (§10).

---

## 10. Reviewer-Punished Anti-Patterns (Cluster A reviews — direct quotes)

These are the consistent dings. Each one needs a specific preempt in our rewrite.

**(a) Hidden causal assumptions.**

Reviewer `v1xV` (Target-Driven): *"since the motivation and potential impact of this work are strongly tied to real-world applications, the paper should more clearly discuss the practical validity of its assumptions. Causal-based assumptions are only briefly mentioned in the main paper but they are very strong assumptions that will not actually be met in most real-world scenarios."*

Reviewer `XzCZ` (VCIP-target): *"The paper implicitly assumes consistency, positivity, and sequential ignorability without extensive empirical or theoretical exploration of sensitivity to these assumptions."*

**Preempt:** dedicated `Causal Assumptions` subsection in our Preliminaries (Section 3), naming each assumption (consistency, positivity, sequential ignorability, plus the VCIP-specific structural assumption on variational posterior factorization), justifying each in one prose sentence, and signaling where each is later relaxed (Theorem 3 relaxes sequential ignorability via Rosenbaum sensitivity).

**(b) Hidden dataset / target details.**

Reviewer `jjqv` (Target-Driven): *"There are a lot of missing details about the datasets used to support the experimental analysis... It's not clear what the 'target trajectory' corresponds to in these offline settings."*

**Preempt:** in Section 6.1 (Setup), expand main-text descriptions of the Cancer simulator and the MIMIC-III cohort. State the clinical meaning of the target and safety sets in plain language *before* the math. Do not push these to appendix.

**(c) Overclaimed novelty.**

Reviewer `equA` (Target-Driven): *"The core methodological contributions appear incremental. The use of HER for goal relabeling and clipped importance sampling for stabilizing off-policy learning are well-established techniques in the RL literature... the paper recommends these ideas without introducing a fundamentally new algorithmic principle."*

Meta-reviewer (Target-Driven): *"the work does not convincingly differentiate itself from existing offline goal-conditioned RL or conservative policy learning methods."*

**Preempt:** in our Related Work (Section 2), include an explicit one-sentence comparison to standard goal-conditioned RL and dynamic treatment regimes ("Our setting differs from goal-conditioned RL in that we audit a fixed pre-trained predictor rather than learning a policy, and from dynamic treatment regimes in that we operate on pre-computed candidate sequences rather than state→action policies"). Frame the contribution at three levels (problem / theory / empirical) so reviewers can see which level carries the weight.

**(d) Theory-practice gap on distributional shift.**

Reviewer `37Nt` (Target-Driven): *"how the developed algorithm addresses the problem of distributional shift needs to be justified from a theoretical standpoint"* and *"the theoretical treatment of offline distribution shift and the absence of any regret or performance guarantees remain essentially open."*

**Preempt:** in our Discussion (Section 7), include an explicit paragraph acknowledging that our reliability theorems bound verdict drift but do not provide regret or sample-complexity guarantees under arbitrary distributional shift. State this as a deliberate scope choice — verdict bounds are the relevant object for *audit*, not for *policy improvement*.

**(e) Ambiguous theorem scope.**

Reviewer `g91d` (VCIP-target): *"The claim of Theorem 4.1 is somewhat ambiguous. It might be clearer to modify the claim to state that the intervention sequence that minimizes Equation (6) is an epsilon-plus-epsilon2-optimal solution..."*

**Preempt:** rewrite each theorem's prose framing in Section 5 to state precisely (i) the assumption set, (ii) the bound expression, (iii) the regime where the bound is tight, and (iv) the regime where it is conservative. Apply to Theorems 1 and 3, Proposition 4, and Corollary 5.

---

## 11. Anti-Patterns from Current `paper.tex` (self-critique)

Specific patterns currently present in `project_outline/paper.tex` that violate the guide above and should be removed in the rewrite:

- **`\paragraph{}` headers used as a default sub-structuring tool.** The current Introduction (lines 76–123) uses six `\paragraph{}` headers; the current Discussion (lines 512–535) uses five. Cluster A uses `\paragraph{}` sparingly, mostly in Method or Experiments to label distinct sub-procedures. Drop most of them; replace with prose transitions.
- **Bulleted contribution lists with `\textbf{}` shouting** (lines 116–122 of current `paper.tex`). Convert to a 3-item numbered prose list inside the intro body.
- **Percentage-heavy assertions in the abstract** (current abstract lines 70–72 mention `88%`, `100%`, `0.84–0.89`). Cluster A abstracts state empirical findings with a single qualitative sentence, not a numerical flood. Relocate the numbers to Section 6.
- **Italicized punchlines** like `\emph{universally broken}`, `\emph{stably wrong}`. Drop.
- **Rhetorical sentences** like *"This paper argues that those benchmarks are systematically misleading."* (line 81). Replace with the Cluster A formula: state the gap in measured prose, then state the proposal.
- **Three-findings bullet pattern** at lines 105–109. Convert to continuous prose paragraphs labeled (a), (b), (c) in Section 6.2.

---

## 12. Conclusion Template

Short — one paragraph (~3–5 sentences) of contribution restatement plus one forward-looking sentence. No new claims, no new evidence, no new comparisons.

Pattern (Bareinboim & Pearl NIPS 2013, p. 8, paraphrased): *"In this paper, we treat a special type of [problem]... We provide [the contribution]..."* followed by one sentence pointing to follow-up work.

For our paper: *"We have introduced binary-valued directional probes as a general-purpose tool for auditing counterfactual planners under approximation and confounding error, and demonstrated their reliability theoretically and empirically. The framework opens questions about extending probe families to action-aware latent encoders and combining cross-γ audits with conformal coverage guarantees."* (Three sentences. No percentages.)

---

## 13. Figure & Table Conventions

- **Figure 1 on page 1**, conceptual schematic. Caption ~10–12 lines maximum, formal voice — drop the tutorial-style multi-paragraph caption currently at lines 94–101 of `paper.tex` (which runs ~25 lines).
- **Tables in Experiments** are clearly labeled with the headline metric in the caption (e.g. "Mean per-patient wrong-sign fraction on the Cancer simulator"). Match the existing Table 1 caption style — that one is already in good shape.
- **Appendix tables** for ablations and full sensitivity sweeps; main-text tables only for headline results.
- **Avoid more than 2 figures and 3 tables** in the main body for a 9-page NeurIPS submission unless the paper is figure-heavy by design.

---

## 14. Cross-Cluster Trade-Off Decisions for Our Paper

Where Cluster A and Cluster B disagree on a stylistic choice, we resolve as follows:

| Choice | Cluster A | Cluster B | Our paper |
|---|---|---|---|
| Separate Related Work? | Yes | No (threaded in intro) | **Yes** (follow Cluster A) |
| Abstract leads with... | Problem | Theory / motivation | **Problem** (follow Cluster A) |
| Figure 1 location | Page 1, conceptual | Often page 2–3, technical | **Page 1, conceptual** (follow Cluster A) |
| Theorem statement style | Applied (intuitive prose around) | Formal (cold statement) | **Formal statement, Cluster A prose framing** |
| Proof location | Mostly main-text | Appendix or sketch+appendix | **Sketches in main, full in appendix** (already done) |
| Use of `\paragraph{}` | Sparingly | Almost never | **Sparingly, only in Method/Experiments** |
| Running example | Yes, threaded | Yes, threaded | **Yes — Cancer simulator** |
| Limitations as numbered list | Sometimes | Almost never | **Prose paragraph, not list** |

---

## 15. Quick-Reference Checklist for Each Section Rewrite

Before considering a rewritten section "done", verify:

- [ ] No rhetorical openers ("This paper argues that...").
- [ ] No `\emph{}`-italicized empirical punchlines.
- [ ] No bullet lists for contributions (numbered prose list OK in intro Movement 3).
- [ ] No `\paragraph{}` headers in Introduction or Discussion.
- [ ] First-person "we" in active voice for our contributions; passive only for definitions and formal statements.
- [ ] Causal assumptions explicitly named where relevant (consistency, positivity, sequential ignorability).
- [ ] Theorem statements name precise ε bounds and tightness regimes.
- [ ] Dataset / target descriptions are in main text, not appendix-only.
- [ ] Comparison to closest prior framework (GCRL, DTRs, MPC) appears explicitly.
- [ ] Length: section did not balloon — collapsed `\paragraph{}` and removed bullets should offset added prose.

---

## References to source PDFs

- `Target-Driven Policy Optimization for Sequential Counterfactual Outcome Control_paper.pdf`
- `Target-Driven Policy Optimization for Sequential Counterfactual Outcome Control_reviews.pdf`
- `Variational Counterfactual Intervention Planning to Achieve Target Outcomes_paper.pdf`
- `Variational Counterfactual Intervention Planning to Achieve Target Outcomes_reviews.pdf`
- `NIPS-2013-transportability-from-multiple-environments-with-limited-experiments-Paper.pdf`
- `NeurIPS-2020-general-transportability-of-soft-interventions-completeness-results-Paper.pdf`
- `NeurIPS-2024-partial-transportability-for-domain-generalization-Paper-Conference.pdf`

Reviewer-quote provenance is best-effort from the agent reads and the review PDFs. Where exact wording matters for a rewrite (e.g. quoting in a paragraph about methodology), open the source PDF and confirm before committing prose to `paper.tex`.
