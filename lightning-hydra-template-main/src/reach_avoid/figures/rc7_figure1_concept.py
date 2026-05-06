"""Generate the v2 concept figure for the paper.

Two-panel schematic:
  (a) Limitation of standard practice: single-γ benchmarks hide cross-γ
      instability. Three stylized architecture curves vary non-monotonically
      across γ; the dashed line marks the standard benchmark γ; only the
      points on that line are observed by single-γ evaluation.
  (b) Our contribution: a binary-valued directional probe coarsens a
      continuous predicted trajectory into a discrete verdict (set
      coarsening), and the same probe is then applied across γ values
      (cross-γ audit) — yielding a verdict grid that exposes the cross-γ
      instability hidden in (a).

This is a CONCEPTUAL schematic. NO actual numbers from the paper's
experiments appear here. The point is to show what prior evaluation misses
and how the new method addresses it, not to summarize results.

Run:
    /opt/homebrew/anaconda3/envs/clvenv/bin/python rc7_figure1_concept.py
Output: rc7_figure1_concept.pdf (and .png)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


# Colors (NeurIPS-friendly, colorblind-safe)
COL_A = "#3b82f6"  # blue
COL_B = "#ef4444"  # red
COL_C = "#10b981"  # green
COL_GRAY = "#6b7280"
COL_DARKGRAY = "#374151"
COL_BG = "#f3f4f6"
COL_BENCHMARK = "#9ca3af"
COL_GOOD = "#10b981"
COL_BAD = "#ef4444"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 12,
})


def panel_a_single_gamma_trap(ax):
    """Left panel: single-γ benchmark hides cross-γ instability."""
    ax.set_title(r"(a) Standard practice hides cross-$\gamma$ failures", pad=10)

    gammas = np.linspace(0.8, 4.2, 200)

    # Three stylized architecture curves. Non-monotonic, no actual values.
    # "Directional reliability" on the y-axis is conceptual — higher is better.
    arch_A = 0.55 + 0.30 * np.exp(-((gammas - 2.0) ** 2) / 0.6)  # peaks γ≈2
    arch_B = 0.40 + 0.45 * np.exp(-((gammas - 3.8) ** 2) / 0.4)  # peaks γ≈3.8
    arch_C = 0.45 + 0.35 * np.exp(-((gammas - 3.0) ** 2) / 0.4)  # peaks γ≈3

    ax.plot(gammas, arch_A, "-", color=COL_A, linewidth=2.0,
            label="Architecture A")
    ax.plot(gammas, arch_B, "-", color=COL_B, linewidth=2.0,
            label="Architecture B")
    ax.plot(gammas, arch_C, "-", color=COL_C, linewidth=2.0,
            label="Architecture C")

    # Standard benchmark vertical line at γ=4
    ax.axvline(x=4.0, color=COL_BENCHMARK, linestyle="--", linewidth=1.5)
    ax.text(4.05, 0.95, "Standard\nbenchmark", fontsize=8.5,
            color=COL_BENCHMARK, ha="left", va="top")

    # Highlight the values that single-γ evaluation observes (γ=4)
    for arch_curve, col in [(arch_A, COL_A), (arch_B, COL_B), (arch_C, COL_C)]:
        y4 = arch_curve[np.argmin(np.abs(gammas - 4.0))]
        ax.scatter([4.0], [y4], color=col, s=70, zorder=5,
                   edgecolor="white", linewidth=1.5)

    # Annotate that the curves are not single points
    ax.annotate("",
                xy=(2.0, arch_A[np.argmin(np.abs(gammas - 2.0))] + 0.04),
                xytext=(2.0, 0.30),
                arrowprops=dict(arrowstyle="->", color=COL_DARKGRAY,
                                lw=1.2, alpha=0.8))
    ax.text(2.0, 0.18, "Best at $\\gamma{=}2$\nis Architecture A",
            fontsize=8.5, ha="center", va="top", color=COL_DARKGRAY,
            style="italic")

    ax.annotate("",
                xy=(4.0, arch_B[np.argmin(np.abs(gammas - 4.0))] + 0.04),
                xytext=(4.0, 0.30),
                arrowprops=dict(arrowstyle="->", color=COL_DARKGRAY,
                                lw=1.2, alpha=0.8))
    ax.text(4.0, 0.18, "Best at $\\gamma{=}4$\nis Architecture B",
            fontsize=8.5, ha="center", va="top", color=COL_DARKGRAY,
            style="italic")

    ax.set_xlabel(r"Confounding strength $\gamma$")
    ax.set_ylabel("Directional reliability\n(higher is better)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_yticks([])
    ax.set_xlim(0.8, 4.5)
    ax.set_ylim(0.05, 1.05)
    ax.legend(loc="upper left", frameon=False, ncol=1)

    # Subtle background shading for tested γ range
    ax.axvspan(1.0, 4.0, alpha=0.06, color=COL_DARKGRAY)


def draw_box(ax, x, y, w, h, label, color=COL_DARKGRAY, fc="white",
             fontsize=9, lw=1.2, multiline=False):
    """Draw a rounded rectangle with a centered label."""
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                         boxstyle="round,pad=0.02,rounding_size=0.10",
                         linewidth=lw, edgecolor=color, facecolor=fc)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize, color=COL_DARKGRAY,
            multialignment="center")


def draw_arrow(ax, x0, y0, x1, y1, label="", color=COL_DARKGRAY, lw=1.5,
               label_offset=0.15, fontsize=8.5):
    arr = FancyArrowPatch((x0, y0), (x1, y1),
                          arrowstyle="->,head_length=8,head_width=5",
                          linewidth=lw, color=color)
    ax.add_patch(arr)
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + label_offset
        ax.text(mx, my, label, ha="center", va="bottom",
                fontsize=fontsize, color=color, style="italic")


def draw_step_arrow(ax, x0, y0, x1, y1, color=COL_DARKGRAY, lw=1.5):
    """Horizontal-then-vertical-then-horizontal step connector. Avoids any
    diagonal that could be visually confused with content inside a panel."""
    x_mid = x0 + 0.55 * (x1 - x0)
    # Horizontal segment 1
    ax.plot([x0, x_mid], [y0, y0], color=color, lw=lw, solid_capstyle="butt")
    # Vertical segment
    ax.plot([x_mid, x_mid], [y0, y1], color=color, lw=lw,
            solid_capstyle="butt")
    # Horizontal segment 2 with arrow head at the end
    arr = FancyArrowPatch((x_mid, y1), (x1, y1),
                          arrowstyle="->,head_length=8,head_width=5",
                          linewidth=lw, color=color)
    ax.add_patch(arr)


def panel_b_probe_and_audit(ax):
    """Right panel: two canonical probe instances (reach-avoid feasibility,
    signed effect-size sign) feed a single binary-probe stage, which is then
    audited across γ values. Top-down vertical flow: mini-panels at the top,
    binary probe box in the middle, audit row at the bottom — all connected
    by straight vertical arrows so no diagonal lines are drawn."""
    ax.set_title(r"(b) Binary directional probes + cross-$\gamma$ audit",
                 pad=8)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.0)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Horizontal centers for the two side-by-side mini-panels at the top
    cx_left = 2.7      # reach-avoid mini-panel center x
    cx_right = 7.3     # signed-effect mini-panel center x
    cx_mid = 5.0       # binary probe box and audit row center x

    # Vertical centers for the three rows (compact layout)
    row_top = 6.4      # mini-panels (top row)
    row_mid = 3.5      # binary probe box (middle row)
    row_bot = 1.0      # cross-γ audit row (bottom)

    # ===== Stage 1a (top-left): reach-avoid feasibility mini-panel =====
    # Header strip + drawing area inside one outer rectangle.
    rx, rw, rh = cx_left, 4.0, 2.4
    cy_top = row_top  # for backward compatibility with subsequent calculations
    panel_top = row_top + rh / 2
    panel_bot = row_top - rh / 2
    panel_left = rx - rw / 2
    panel_right = rx + rw / 2
    ax.add_patch(Rectangle((panel_left, panel_bot), rw, rh,
                           facecolor="white", edgecolor=COL_GRAY, lw=1.0,
                           zorder=1))
    # Header strip at the top
    header_h = 0.32
    ax.add_patch(Rectangle((panel_left, panel_top - header_h), rw, header_h,
                           facecolor=COL_BG, edgecolor=COL_GRAY, lw=1.0,
                           zorder=2))
    ax.text(rx, panel_top - header_h / 2, "Reach-avoid feasibility",
            ha="center", va="center", fontsize=9.0, color=COL_DARKGRAY,
            fontweight="bold")

    # Drawing area is below the header strip
    draw_top = panel_top - header_h
    draw_bot = panel_bot
    draw_h = draw_top - draw_bot
    draw_mid = (draw_top + draw_bot) / 2

    # Safety set S (wider band, full horizon) — inside the drawing area
    s_top_y = draw_bot + 0.20
    s_bot_y = draw_top - 0.45
    ax.add_patch(Rectangle((panel_left + 0.18, s_top_y),
                           rw - 0.36, s_bot_y - s_top_y,
                           facecolor=COL_GRAY, alpha=0.10,
                           edgecolor=COL_GRAY, lw=0.6, ls="--", zorder=2))
    ax.text(panel_left + 0.24, s_bot_y - 0.08,
            r"$\mathcal{S}$", ha="left", va="top", fontsize=8,
            color=COL_DARKGRAY)
    # Target set T at the terminal step (right edge of drawing area)
    t_x = panel_right - 0.55
    t_y0 = draw_mid - 0.18
    t_y1 = draw_mid + 0.22
    ax.add_patch(Rectangle((t_x, t_y0), 0.32, t_y1 - t_y0,
                           facecolor=COL_GOOD, alpha=0.30,
                           edgecolor=COL_GOOD, lw=1.0, zorder=2))
    ax.text(t_x + 0.16, t_y1 + 0.05,
            r"$\mathcal{T}$", ha="center", va="bottom",
            fontsize=8, color=COL_GOOD)
    # Two trajectories inside the drawing area
    t = np.linspace(0, 1, 60)
    x_traj = panel_left + 0.22 + t * (rw - 0.55)
    # Pass trajectory (green): stays in S, terminates in T
    y_pass = (draw_mid + 0.02) + 0.05 * np.sin(8 * t)
    ax.plot(x_traj, y_pass, "-", color=COL_GOOD, lw=1.6, zorder=4)
    # Fail trajectory (red): exits S at an intermediate step
    y_fail = (draw_mid + 0.02) + 0.55 * np.exp(-12 * (t - 0.45) ** 2)
    ax.plot(x_traj, y_fail, "-", color=COL_BAD, lw=1.6, zorder=4)
    bp_idx = np.argmax(y_fail)
    ax.scatter([x_traj[bp_idx]], [y_fail[bp_idx]],
               marker="x", color=COL_BAD, s=42, lw=1.8, zorder=5)

    # Subtitle below the panel — placed off-center to clear the vertical
    # arrow that exits the panel toward the binary probe box. We anchor the
    # text to the LEFT edge of the panel so it sits below the trajectories
    # without crossing the (off-center) arrow further right.
    ax.text(panel_left + 0.18, panel_bot - 0.20,
            r"$Y_{t+\tau}\in\mathcal{T}$ and $Y_s\in\mathcal{S}$ for all $s$",
            ha="left", va="top", fontsize=7.5, color=COL_DARKGRAY,
            style="italic")

    # ===== Stage 1b (top-right): signed effect-size mini-panel =====
    sx, sw, sh = cx_right, 4.0, 2.4
    cy_bot = row_top  # both mini-panels share the top row vertically
    s_panel_top = row_top + sh / 2
    s_panel_bot = row_top - sh / 2
    s_panel_left = sx - sw / 2
    s_panel_right = sx + sw / 2
    ax.add_patch(Rectangle((s_panel_left, s_panel_bot), sw, sh,
                           facecolor="white", edgecolor=COL_GRAY, lw=1.0,
                           zorder=1))
    # Header strip at the top
    s_header_h = 0.32
    ax.add_patch(Rectangle((s_panel_left, s_panel_top - s_header_h),
                           sw, s_header_h,
                           facecolor=COL_BG, edgecolor=COL_GRAY, lw=1.0,
                           zorder=2))
    ax.text(sx, s_panel_top - s_header_h / 2, "Signed effect-size",
            ha="center", va="center", fontsize=9.0, color=COL_DARKGRAY,
            fontweight="bold")

    # Drawing area below the header strip
    s_draw_top = s_panel_top - s_header_h
    s_draw_bot = s_panel_bot
    s_draw_h = s_draw_top - s_draw_bot
    s_draw_mid = (s_draw_top + s_draw_bot) / 2

    # Two rows inside the drawing area, each a self-contained text line.
    # No matplotlib annotate arrows — just mathtext directional symbols.
    y_oracle = s_draw_mid + s_draw_h * 0.22
    y_model = s_draw_mid - s_draw_h * 0.22

    # Each row: "LABEL    quantity ↓" (or ↑), all rendered as a single text
    # call so there is nothing the renderer can confuse with a stray line.
    ax.text(sx, y_oracle,
            r"ORACLE:  $Y^{\star}(a_1)-Y^{\star}(a_0)\;\;\downarrow$",
            ha="center", va="center", fontsize=10, color=COL_DARKGRAY)
    ax.text(sx, y_model,
            r"MODEL:  $\hat f(a_1)-\hat f(a_0)\;\;\uparrow$",
            ha="center", va="center", fontsize=10, color=COL_BAD,
            fontweight="bold")

    # ----- Subtitle BELOW the panel — anchored to the RIGHT edge so it
    # sits beneath the panel content but does not cross the (off-center)
    # vertical arrow that exits this panel further left.
    ax.text(s_panel_right - 0.18, s_panel_bot - 0.20,
            r"$\downarrow \neq \uparrow$ $\;\Rightarrow\;$ verdict $B(\bar a)=0$",
            ha="right", va="top", fontsize=9, color=COL_BAD,
            style="italic", fontweight="bold")

    # ===== Stage 2 (middle row): shared binary probe box =====
    bx, by, bw, bh = cx_mid, row_mid, 4.2, 1.1
    draw_box(ax, bx, by, bw, bh,
             "Binary probe\n$B(\\bar a) \\in \\{0,1\\}$",
             color=COL_DARKGRAY, fontsize=11.0)
    # Side caption to the LEFT of the box (instead of below) so the vertical
    # arrow from box → audit row has a clean centerline path.
    ax.text(bx - bw / 2 - 0.25, by + 0.10,
            "set coarsening",
            ha="right", va="bottom", fontsize=9, color=COL_DARKGRAY,
            style="italic")
    ax.text(bx - bw / 2 - 0.25, by - 0.10,
            "(Thm. 1: robust to\nvariational error)",
            ha="right", va="top", fontsize=8, color=COL_GRAY,
            multialignment="right")

    # Arrows: both top-row mini-panels → binary probe box.
    # Each arrow is offset from the panel center toward the box, so that the
    # arrow's vertical line does not cross the (also off-center) subtitle
    # below each panel.
    ra_arrow_x = panel_right - 0.30   # right side of reach-avoid panel
    se_arrow_x = s_panel_left + 0.30  # left side of signed-effect panel
    draw_arrow(ax, ra_arrow_x, panel_bot - 0.05,
               ra_arrow_x, by + bh / 2 + 0.05, label="")
    draw_arrow(ax, se_arrow_x, s_panel_bot - 0.05,
               se_arrow_x, by + bh / 2 + 0.05, label="")

    # ===== Stage 3 (bottom row): cross-γ audit row =====
    cell_w, cell_h = 0.70, 0.70
    gap = 0.18
    n_cells = 4
    total_w = n_cells * cell_w + (n_cells - 1) * gap
    gx0 = cx_mid - total_w / 2 + cell_w / 2
    gamma_labels = [r"$\gamma_1$", r"$\gamma_2$", r"$\gamma_3$",
                    r"$\gamma_4$"]
    verdicts_pos = [True, False, True, False]  # schematic only
    for i, (g_label, is_pos) in enumerate(zip(gamma_labels, verdicts_pos)):
        x = gx0 + i * (cell_w + gap)
        cell_color = COL_GOOD if is_pos else COL_BAD
        ax.add_patch(Rectangle((x - cell_w / 2, row_bot - cell_h / 2),
                               cell_w, cell_h,
                               facecolor=cell_color if is_pos else "white",
                               edgecolor=cell_color, lw=2.0,
                               alpha=0.85 if is_pos else 1.0))
        if is_pos:
            ax.text(x, row_bot, "$+$", ha="center", va="center",
                    fontsize=18, color="white", fontweight="bold")
        else:
            ax.text(x, row_bot, "$-$", ha="center", va="center",
                    fontsize=20, color=cell_color, fontweight="bold")
        ax.text(x, row_bot + cell_h / 2 + 0.12, g_label,
                ha="center", va="bottom", fontsize=10, color=COL_DARKGRAY)

    # Side caption to the LEFT of the audit row (mirroring the binary probe
    # box's side caption above) instead of below the row, for visual
    # consistency.
    leftmost_cell_left_edge = gx0 - cell_w / 2
    ax.text(leftmost_cell_left_edge - 0.30, row_bot + 0.10,
            r"audit at every $\gamma$",
            ha="right", va="bottom", fontsize=9, color=COL_DARKGRAY,
            style="italic")
    ax.text(leftmost_cell_left_edge - 0.30, row_bot - 0.10,
            "(Thm. 2: bounded\nconfounding drift)",
            ha="right", va="top", fontsize=8, color=COL_GRAY,
            multialignment="right")

    # Arrow Stage 2 → Stage 3 (straight vertical down from probe box)
    draw_arrow(ax, cx_mid, by - bh / 2 - 0.05,
               cx_mid, row_bot + cell_h / 2 + 0.30,
               label="")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 3.6),
                             gridspec_kw={"width_ratios": [1.0, 1.4]})
    panel_a_single_gamma_trap(axes[0])
    panel_b_probe_and_audit(axes[1])

    plt.tight_layout(pad=0.8)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(out_dir, "rc7_figure1_concept.pdf")
    png_path = os.path.join(out_dir, "rc7_figure1_concept.png")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"wrote {pdf_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
