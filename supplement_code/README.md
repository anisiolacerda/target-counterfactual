# Supplementary Code: Directional Probes and Cross-Gamma Audits for Counterfactual Planning

This package is the runnable companion to the paper. It provides an
anonymous implementation of the three contributions:

1. **Binary-valued directional probes** — reach-avoid feasibility and
   signed effect-size ratio, unified under a set-coarsening abstraction.
2. **Sensitivity bound** — a numerical Rosenbaum-style upper bound on
   the smallest hidden-confounding strength that could overturn the
   probe's verdict.
3. **Cross-gamma audit** — a procedure that fits candidate
   counterfactual planners across multiple confounding levels,
   evaluates them with one or more directional probes, and surfaces
   ranking permutations.

A self-contained synthetic experiment runs end-to-end on a CPU laptop
and reproduces the qualitative phenomenon reported in the paper:
architecture rankings change with the confounding level γ.

The supplement is **not** a full reproduction package. The full paper
experiments depend on third-party datasets (PhysioNet MIMIC-III) and
the public VCIP repository, neither of which is redistributed here.

---

## Repository contents

```
supplement_code/
├── README.md                    this file
├── requirements.txt             pinned Python dependencies
├── LICENSE                      MIT
├── configs/
│   └── reach_avoid.yaml         probe thresholds and training weights
├── probes/
│   ├── base.py                  DirectionalProbe abstraction (set-coarsening framework)
│   ├── reach_avoid.py           soft indicators + J_RA score + ReachAvoidProbe
│   ├── signed_effect.py         signed effect-size ratio probe
│   └── losses.py                disentanglement regularizer (training-time helper)
├── audit/
│   ├── cross_gamma.py           audit driver and ranking-permutation score
│   └── sensitivity.py           Rosenbaum Γ bound on directional verdicts
├── models/
│   └── toy_vae.py               three minimal counterfactual predictors
├── data/
│   └── synthetic.py             linear-Gaussian sequential simulator with γ knob
├── demo/
│   ├── run_synthetic_audit.py   end-to-end audit + probe + sensitivity demo
│   └── plot_audit.py            ranking-permutation figure
└── tests/
    ├── test_probes.py           unit tests for the probes
    └── test_sensitivity.py      unit tests for the Γ bound and ranking score
```

## Module guide (which file implements which contribution)

| Paper contribution | Code location |
|---|---|
| Set-coarsening framework (Contribution 1) | `probes/base.py` |
| Reach-avoid probe instance (Contribution 1) | `probes/reach_avoid.py` |
| Signed effect-size ratio probe (Contribution 1) | `probes/signed_effect.py` |
| Verdict preservation under variational error (Contribution 2) | implicit in `probes/base.py::positive_rate`; the binary verdict is stable to small score perturbations |
| Rosenbaum sensitivity bound (Contribution 2) | `audit/sensitivity.py` |
| Cross-γ audit procedure (Contribution 3) | `audit/cross_gamma.py` |
| Ranking-permutation summary statistic (Contribution 3) | `audit/cross_gamma.py::ranking_permutation_score` |

## Installation

Tested with Python 3.10–3.12. CPU-only; no GPU is required for the demo.

```bash
cd supplement_code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

Run the audit, then render the figure:

```bash
python -m demo.run_synthetic_audit
python -m demo.plot_audit
```

Expected runtime: ~2–4 minutes on a single CPU core for the default
configuration (4 γ levels × 3 seeds × 3 architectures).

The audit prints a summary like:

```
=== Cross-gamma audit summary ===
probe=reach_avoid  permutation_score=0.33
probe=signed_effect  permutation_score=0.50

probe=reach_avoid rankings:
  gamma=1: observational=1, latent_vae=2, action_only=3
  gamma=2: observational=1, latent_vae=2, action_only=3
  gamma=3: latent_vae=1, observational=2, action_only=3
  gamma=4: action_only=1, latent_vae=2, observational=3
...
```

A non-zero `permutation_score` is the headline finding: at least one
pair of γ values produces a different model ranking. The exact numbers
depend on seeds, but the qualitative behaviour (`observational` is best
at low γ, `action_only` becomes best at high γ) is robust.

The companion plot (`audit_ranking.pdf`) renders rank vs. γ per
probe and per model.

## CLI options

```bash
python -m demo.run_synthetic_audit \
    --gammas 1 2 3 4 \
    --seeds 0 1 2 \
    --config configs/reach_avoid.yaml \
    --output audit_results.json
```

## Tests

```bash
pytest tests/ -q
```

The test suite covers:

* soft indicators (numpy and torch backends, gradient flow);
* the composite reach-avoid score (ranking, target/safety violations);
* the directional-probe interface (verdict shape, dtype, positive rate);
* the Rosenbaum Γ bound (monotonicity, edge cases);
* the ranking-permutation score (identical / reversed / partial).

## What this supplement *does not* include, and why

| Excluded | Reason |
|---|---|
| Vendored VCIP / CRN / CT / RMSN / ACTIN source | Third-party published code; we link to the public repos in the paper |
| Trained checkpoints | Multi-GB; not needed for the synthetic demo |
| MIMIC-III data and loaders | PhysioNet credentialed access required; cannot be redistributed |
| Cancer simulator from the original benchmark | Third-party; we ship a synthetic analogue with the same γ knob |
| Per-baseline probe scripts | Refactored into a single model-agnostic probe interface here |
| Lightning / Hydra plumbing | Not part of the contribution |

## Reproducing the paper experiments

The full paper pipeline requires:

1. PhysioNet credentialed access to MIMIC-III plus the standard
   MIMIC-Extract preprocessing pipeline.
2. GPU compute for training each architecture × γ × seed cell.

Once those are available, the same probe and audit modules in this
supplement (`probes/`, `audit/`) can be wired up to those pipelines by
implementing a `predict_fn(model, data) -> dict` adapter for each
architecture, and a `model_factories` dict keyed by architecture name.
The `run_cross_gamma_audit` driver is intentionally agnostic to the
underlying model class.
