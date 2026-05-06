"""Plot the cross-gamma ranking permutation.

Reads `audit_results.json` produced by `run_synthetic_audit.py` and
renders a per-probe rank-by-gamma figure plus a permutation-score bar.

Run after the audit:

    python -m demo.plot_audit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "audit_results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "audit_ranking.pdf")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text())
    gammas = payload["gammas"]
    model_names = payload["model_names"]
    probe_names = payload["probe_names"]
    rankings = payload["rankings"]
    perm_scores = payload["permutation_scores"]

    fig, axes = plt.subplots(1, len(probe_names), figsize=(4.5 * len(probe_names), 3.5),
                             squeeze=False)
    n_models = len(model_names)

    for idx, probe in enumerate(probe_names):
        ax = axes[0, idx]
        for model in model_names:
            positions = []
            for gamma in gammas:
                ranking = rankings[probe][str(gamma)]
                pos = ranking.index(model) + 1 if model in ranking else np.nan
                positions.append(pos)
            ax.plot(gammas, positions, marker="o", label=model)
        ax.set_xlabel("confounding level (gamma)")
        ax.set_ylabel("rank (1 = best)")
        ax.set_yticks(range(1, n_models + 1))
        ax.invert_yaxis()
        ax.set_title(
            f"probe = {probe}\npermutation score = {perm_scores[probe]:.2f}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Cross-gamma audit: rank changes by confounding level", y=1.02)
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
