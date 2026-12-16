"""
Fig. 6A - K+ permeation rate per 100 ns, GIRK1/2 vs GIRK2.

Bar = pooled rate (value printed beside the bar), error bar = 95% bootstrap CI over runs,
dots = individual runs, drawn on the bars (use --dots_beside to put them next to the bars).

Reads, for each channel, the folder written by analyze_permeation_summary.py:
  permeation_rates.csv    per-run counts and simulated time (the POOLED row is skipped)
  permeation_rate_ci.csv  pooled rate and 95% CI (Rate_per_100ns, CI95_low/high_per_100ns)

Example
  python manuscript_figures/fig6_permeation_rate.py \
      --g12 /path/G12/permeation_summary --g2 /path/G2/permeation_summary --out Fig6A
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLOR, INK, save


def load(perm_dir, metric):
    runs = pd.read_csv(f"{perm_dir}/permeation_rates.csv")
    runs = runs[~runs.Run.astype(str).str.startswith("POOLED")]
    per_run = 100 * runs[metric] / runs.Time_ns
    ci = pd.read_csv(f"{perm_dir}/permeation_rate_ci.csv").set_index("Metric").loc[metric]
    return per_run.values, ci.Rate_per_100ns, ci.CI95_low_per_100ns, ci.CI95_high_per_100ns


def draw(ax, perm_dirs, metric="Full_Permeations_Total", dots_beside=False):
    """perm_dirs: {"GIRK1/2": folder, "GIRK2": folder}"""
    for i, (ch, d) in enumerate(perm_dirs.items()):
        per_run, rate, lo, hi = load(d, metric)
        print(f"6A  {ch}: {rate:.2f} ({lo:.2f}-{hi:.2f}) per 100 ns, {len(per_run)} runs")
        if dots_beside:
            xb, width, xd, spread = i - 0.1, 0.42, i + 0.25, 0.07
        else:
            xb, width, xd, spread = i, 0.55, i, 0.17
        ax.bar(xb, rate, width, color=COLOR[ch], zorder=1)
        ax.errorbar(xb, rate, [[rate - lo], [hi - rate]], color=INK,
                    lw=0.8, capsize=3, capthick=0.8, zorder=3)
        if dots_beside:   # number above the error bar
            ax.text(xb, hi + 0.2, f"{rate:.1f}", ha="center", va="bottom",
                    fontsize=7, fontweight="bold")
        else:             # number just right of the bar top, clear of the dots
            ax.text(xb + width / 2 + 0.04, rate, f"{rate:.1f}", ha="left", va="center",
                    fontsize=7, fontweight="bold")
        jit = np.random.default_rng(1).uniform(-spread, spread, len(per_run))
        ax.scatter(xd + jit, per_run, s=9, facecolor="white", edgecolor=INK,
                   lw=0.5, zorder=2)
    if dots_beside:
        ax.set_xticks([0.05, 1.05], list(perm_dirs)); ax.set_xlim(-0.5, 1.55)
    else:
        ax.set_xticks([0, 1], list(perm_dirs)); ax.set_xlim(-0.55, 1.65)
    ax.set_ylim(0, None)
    ax.set_ylabel("K$^+$ permeations per 100 ns")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", required=True, help="GIRK1/2 permeation_summary folder")
    p.add_argument("--g2", required=True, help="GIRK2 permeation_summary folder")
    p.add_argument("--metric", default="Full_Permeations_Total",
                   help="Full_Permeations_Total (default), Full_Permeations_Unique or HBC_Permeations")
    p.add_argument("--dots_beside", action="store_true", help="draw run dots next to the bars instead of on them")
    p.add_argument("--out", default="Fig6A", help="output name without extension")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    draw(ax, {"GIRK1/2": a.g12, "GIRK2": a.g2}, a.metric, a.dots_beside)
    save(fig, a.out)


if __name__ == "__main__":
    main()
