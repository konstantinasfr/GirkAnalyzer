"""
Fig. 7C - subunit of the last stop before the ion left the cavity.

Bars = % of ions that stopped (tables/last_subunit_before_exit.csv), error bars =
ci95_low / ci95_high (bootstrap over runs). Dashed line = 25% (equal use).

Example
  python3 manuscript_figures/fig7_last_stop.py \
      --g12 /path/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 \
      --g2  /path/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out Fig7C
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLOR, INK, GREY, save


def draw(ax, residue_dirs):
    """residue_dirs: {"GIRK1/2": folder, "GIRK2": folder}"""
    fs = plt.rcParams["font.size"]           # text sizes follow the current font size
    x, ticks, labels, groups = 0.0, [], [], []
    for j, (ch, d) in enumerate(residue_dirs.items()):
        t = pd.read_csv(os.path.join(d, "tables", "last_subunit_before_exit.csv"))
        if j > 0:
            x += 0.8
        xs = []
        for _, r in t.iterrows():
            y = r.pct_of_ions_that_stopped
            ax.bar(x, y, 0.7, color=COLOR[ch])
            ax.errorbar(x, y, [[y - r.ci95_low], [r.ci95_high - y]], color=INK,
                        lw=0.8, capsize=2.5, capthick=0.8)
            if r.subunit == "G1":
                ax.text(x, r.ci95_high + 1.5, f"{y:.0f}%", ha="center", va="bottom",
                        fontsize=fs, fontweight="bold")
            print(f"7C  {ch} {r.subunit}: {y:.2f} ({r.ci95_low}-{r.ci95_high}), {r.ions} ions")
            ticks.append(x)
            labels.append("GIRK1" if r.subunit == "G1" else r.subunit)
            xs.append(x)
            x += 1
        groups.append((np.mean(xs), ch))
    ax.plot([ticks[0] - 0.6, ticks[-1] + 0.45], [25, 25], ls=(0, (3, 2)), color=GREY, lw=0.7, zorder=0)
    ax.text(ticks[-1] + 0.5, 25, "25%", color=GREY, fontsize=fs - 1, ha="left", va="center")
    ax.set_xlim(ticks[0] - 0.6, ticks[-1] + 1.3)
    ax.set_xticks(ticks, labels, fontsize=fs - 0.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Last stop (% of ions that stopped)")
    for xm, ch in groups:
        ax.text(xm, -0.17, ch, transform=ax.get_xaxis_transform(), ha="center",
                fontsize=fs, fontweight="bold")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", required=True)
    p.add_argument("--g2", required=True)
    p.add_argument("--out", default="Fig7C")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    draw(ax, {"GIRK1/2": a.g12, "GIRK2": a.g2})
    save(fig, a.out)


if __name__ == "__main__":
    main()
