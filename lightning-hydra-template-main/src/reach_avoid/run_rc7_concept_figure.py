#!/usr/bin/env python3
"""RC7: Create Figure 1 — Reach-Avoid Constrained Selection (teaser figure).

Two-panel layout focused on problem and contribution:
  (a) Point-target ELBO can select unsafe plans — trajectory view
  (b) Our fix: post-hoc reach-avoid safety filter — pipeline + headline gains
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pathlib import Path

PROJECT_ROOT = Path('/Users/anisiomlacerda/code/target-counterfactual')
FIG_DIR = (PROJECT_ROOT / 'lightning-hydra-template-main'
           / 'src' / 'reach_avoid' / 'figures')
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'axes.linewidth': 0.8,
})

# ── Panel (a) layout ──
tau = 5
ts = np.arange(tau + 1)
T_lo, T_hi = 2.0, 4.5
S_lo, S_hi = 0.5, 10.0
Y_STAR = (T_lo + T_hi) / 2

# Two trajectories only:
#   A — reach-avoid feasible (stays safe, lands in target range)
#   D — point-target ELBO best but spikes out of S at t+3
traj_A = np.array([8.2, 7.4, 6.2, 5.0, 3.8, 2.9])
traj_D = np.array([9.2, 8.0, 6.8, 10.8, 4.8, 3.3])

COLOR_A = '#1a7832'       # feasible survivor (selected)
COLOR_D = '#b85400'       # unsafe
COLOR_REJECT = '#cc0000'
COLOR_ARROW = '#355070'

GREEN_EDGE = '#2d7a3d'
GREEN_FILL = '#eaf5ec'
GREEN_TEXT = '#245a2e'


# ──────────────────────────────────────────────────────────────────────────────
# Panel (a) — The problem
# ──────────────────────────────────────────────────────────────────────────────
def draw_panel_problem(ax):
    ax.set_title('(a)  Point-target ELBO can select unsafe plans',
                 fontsize=14, fontweight='bold', pad=10, loc='left')

    # Shaded regions
    ax.axhspan(S_hi, 12.5, color='#fce4e4', zorder=0)
    ax.axhspan(-0.5, S_lo, color='#fce4e4', zorder=0)
    ax.axhspan(T_lo, T_hi, color='#d4edda', zorder=0)

    ax.axhline(S_hi, color='#cc0000', ls='--', lw=1.0, alpha=0.55, zorder=1)
    ax.axhline(S_lo, color='#cc0000', ls='--', lw=1.0, alpha=0.55, zorder=1)
    ax.axhline(T_hi, color='#1a7832', ls='-', lw=0.9, alpha=0.45, zorder=1)
    ax.axhline(T_lo, color='#1a7832', ls='-', lw=0.9, alpha=0.45, zorder=1)

    # Region labels on the right margin
    label_x = tau + 1.15
    ax.text(label_x, (T_lo + T_hi) / 2, r'target $\mathcal{T}$',
            fontsize=11.5, color='#0d4a1a', fontweight='bold',
            va='center', ha='left')
    ax.text(label_x, 11.4, 'unsafe',
            fontsize=11, color='#cc0000', fontweight='bold',
            va='center', ha='left')
    ax.text(label_x, -0.05, 'unsafe',
            fontsize=11, color='#cc0000', fontweight='bold',
            va='center', ha='left')
    ax.text(label_x, (S_hi + T_hi) / 2 + 0.6,
            r'safe set $\mathcal{S}$',
            fontsize=10.5, color='#555',
            va='center', ha='left', style='italic')

    # Point target Y* marker (at terminal step)
    ax.plot(tau, Y_STAR, '*', color='#0d4a1a', markersize=22,
            markeredgecolor='white', markeredgewidth=1.2,
            zorder=9, clip_on=False)
    ax.text(tau + 0.15, Y_STAR + 0.7, r'$Y^{\star}$',
            fontsize=15, color='#0d4a1a', fontweight='bold',
            va='bottom', ha='left')

    # Trajectory D — point-target ELBO best but unsafe
    ax.plot(ts, traj_D, '-', color=COLOR_D, lw=3.4,
            marker='D', ms=8, markeredgecolor='white',
            markeredgewidth=0.9, zorder=6,
            label='point-target ELBO best')

    # Trajectory A — reach-avoid selected
    ax.plot(ts, traj_A, '-', color=COLOR_A, lw=3.4,
            marker='o', ms=9, markeredgecolor='white',
            markeredgewidth=0.9, zorder=7,
            label='reach-avoid selected (ours)')

    # Big red X on the safety violation
    for i, y in enumerate(traj_D):
        if y > S_hi or y < S_lo:
            ax.plot(i, y, 'X', color='#cc0000', markersize=17,
                    markeredgewidth=3.0, zorder=8)
            ax.annotate('safety violation\nat $t{+}3$',
                        xy=(i - 0.12, y - 0.05),
                        xytext=(i + 1.25, y + 0.30),
                        fontsize=10.5, color='#cc0000',
                        fontweight='bold',
                        ha='left', va='center',
                        arrowprops=dict(arrowstyle='-', lw=1.1,
                                        color='#cc0000', alpha=0.75))

    leg = ax.legend(loc='lower left', fontsize=10.5,
                    frameon=True, framealpha=0.95, edgecolor='#888')
    leg.get_frame().set_linewidth(0.7)

    ax.set_xlim(-0.4, tau + 2.3)
    ax.set_ylim(-0.5, 12.5)
    ax.set_xticks(ts)
    xlabels = ['$t$'] + ['$t{\\!+\\!}' + str(i) + '$'
                         for i in range(1, tau + 1)]
    ax.set_xticklabels(xlabels, fontsize=11)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.tick_params(axis='y', labelsize=10)
    ax.set_xlabel('Time step', fontsize=12)
    ax.set_ylabel(r'Outcome  $Y_s$', fontsize=12)
    ax.grid(axis='y', alpha=0.1, lw=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ──────────────────────────────────────────────────────────────────────────────
# Panel (b) — Our fix
# ──────────────────────────────────────────────────────────────────────────────
def _draw_result_row(ax, y, label, base, new, delta):
    """Draw one safety-rate comparison row (horizontal bar + numbers)."""
    BAR_X0 = 4.25
    BAR_X1 = 7.55
    BAR_W = BAR_X1 - BAR_X0
    BAR_H = 0.42

    # Row label (left)
    ax.text(0.15, y, label, fontsize=10, ha='left', va='center',
            color='#333')

    # Background bar (0-100 scale)
    bg = Rectangle((BAR_X0, y - BAR_H / 2), BAR_W, BAR_H,
                   facecolor='#f0f0f0', edgecolor='#c0c0c0', lw=0.7)
    ax.add_patch(bg)

    # Baseline fill (gray)
    base_w = BAR_W * (base / 100)
    ax.add_patch(Rectangle((BAR_X0, y - BAR_H / 2), base_w, BAR_H,
                           facecolor='#b8b8b8', edgecolor='none'))

    # Gain segment (green) from baseline to new
    new_w = BAR_W * (new / 100)
    ax.add_patch(Rectangle((BAR_X0 + base_w, y - BAR_H / 2),
                           new_w - base_w, BAR_H,
                           facecolor=GREEN_EDGE, edgecolor='none'))

    # Numbers flanking the bar
    ax.text(BAR_X0 - 0.10, y, f'{base:.1f}%',
            fontsize=9.5, ha='right', va='center', color='#555')
    ax.text(BAR_X1 + 0.10, y, f'{new:.1f}%',
            fontsize=10, ha='left', va='center',
            color=GREEN_TEXT, fontweight='bold')

    # Delta badge at far right
    ax.text(9.85, y, delta,
            fontsize=10, ha='right', va='center',
            color=GREEN_TEXT, fontweight='bold')


def draw_panel_solution(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('(b)  Post-hoc reach-avoid safety filter',
                 fontsize=14, fontweight='bold', pad=10, loc='left')

    # ─── Zone 1: pipeline flow ───
    flow_y = 8.30
    box_h = 1.10
    box_y = flow_y - box_h / 2

    # Node geometry (x start, width) — kept separate so types stay numeric
    node_xs = [0.10, 1.85, 5.00, 8.15]
    node_ws = [1.35, 2.75, 2.75, 1.75]
    node_labels = [r'$\bar H_t$', 'base planner', 'reach-avoid',
                   r'$\bar a^{\star}$']
    node_subs = ['history', r'ELBO-ranked $\{\bar a_i\}$',
                 'feasibility filter', 'safe plan']
    node_fcs = ['#eef3f8', 'white', GREEN_FILL, 'white']
    node_ecs = [COLOR_ARROW, COLOR_ARROW, GREEN_EDGE, GREEN_EDGE]
    node_tcs = [COLOR_ARROW, COLOR_ARROW, GREEN_TEXT, GREEN_TEXT]

    for nx, nw, lbl, sub, fc, ec, tc in zip(
            node_xs, node_ws, node_labels, node_subs,
            node_fcs, node_ecs, node_tcs):
        box = FancyBboxPatch((nx, box_y), nw, box_h,
                             boxstyle='round,pad=0.04,rounding_size=0.14',
                             fc=fc, ec=ec, lw=1.5)
        ax.add_patch(box)
        cx = nx + nw / 2
        ax.text(cx, flow_y + 0.20, lbl,
                fontsize=12, ha='center', va='center',
                color=tc, fontweight='bold')
        ax.text(cx, flow_y - 0.28, sub,
                fontsize=8.5, ha='center', va='center',
                color=tc, style='italic')

    for i in range(len(node_xs) - 1):
        x0 = node_xs[i] + node_ws[i] + 0.03
        x1 = node_xs[i + 1] - 0.03
        ax.annotate('', xy=(x1, flow_y), xytext=(x0, flow_y),
                    arrowprops=dict(arrowstyle='->', lw=1.5,
                                    color='#666'))

    # "our contribution" tag pointing to the RA filter node
    ra_cx = node_xs[2] + node_ws[2] / 2
    ax.annotate('', xy=(ra_cx, box_y - 0.02),
                xytext=(ra_cx, box_y - 0.55),
                arrowprops=dict(arrowstyle='-', lw=0.9,
                                color=GREEN_EDGE, alpha=0.7))
    ax.text(ra_cx, box_y - 0.75, 'our contribution',
            fontsize=8.5, ha='center', va='top',
            color=GREEN_TEXT, style='italic', fontweight='bold')

    # ─── Zone 2: selection rule ───
    ax.text(5.0, 5.45,
            r'$\bar a^{\star} = \arg\min_{\bar a \in \mathcal{F}_{\mathrm{RA}}}'
            r'\,\mathrm{ELBO}(\bar a)$',
            fontsize=14.5, ha='center', va='center', color='#222')
    ax.text(5.0, 4.55,
            r'post-hoc  $\cdot$  model-agnostic  $\cdot$  no retraining',
            fontsize=10, ha='center', va='center',
            color='#666', style='italic')

    # ─── Zone 3: headline safety rates ───
    ax.text(0.15, 3.35, 'safety rate of selected plan',
            fontsize=10.5, ha='left', va='center',
            color='#4a4a4a', fontweight='bold')
    ax.text(9.85, 3.35, '(base planner vs. +RA)',
            fontsize=8.5, ha='right', va='center',
            color='#888', style='italic')

    _draw_result_row(ax, y=2.25,
                     label='Cancer  (VCIP)',
                     base=84.6, new=95.6, delta='+11.0 pp')
    _draw_result_row(ax, y=1.05,
                     label=r'MIMIC-III  ($\tau{=}5$)',
                     base=81.2, new=99.2, delta='+18.0 pp')


# ──────────────────────────────────────────────────────────────────────────────
# Compose figure
# ──────────────────────────────────────────────────────────────────────────────
def main():
    fig = plt.figure(figsize=(14.0, 5.1))
    gs = fig.add_gridspec(
        1, 2,
        width_ratios=[1.25, 1.00],
        wspace=0.14,
        left=0.045, right=0.985, top=0.90, bottom=0.14,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    draw_panel_problem(ax_left)
    draw_panel_solution(ax_right)

    for ext in ['pdf', 'png']:
        path = FIG_DIR / ('rc7_figure1_concept.' + ext)
        fig.savefig(path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f'Saved: {path}')
    plt.close(fig)


if __name__ == '__main__':
    main()
