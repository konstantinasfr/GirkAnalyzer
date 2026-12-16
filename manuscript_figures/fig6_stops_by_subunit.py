"""
Fig. 6C and 6D - where ions stop, per subunit, GIRK1/2 vs GIRK2.

  C  first stop per subunit (% of ions that stopped)   <- tables/first_stop_by_subunit.csv
  D  share of total stop time per subunit              <- tables/stop_time_by_subunit.csv

Bars = values in the tables, error bars = their ci95_low / ci95_high (bootstrap over runs).
Dashed line = 25% (equal share among four subunits). Only the GIRK1 bar is labelled.

Example
  python manuscript_figures/fig6_stops_by_subunit.py \
      --g12 /path/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 \
      --g2  /path/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out_dir .
Writes Fig6C.png/.pdf and Fig6D.png/.pdf.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLOR, INK, GREY, save

PANELS = {
    "C": ("first_stop_by_subunit.csv", "pct_of_ions_that_stopped", "First stop (% of ions that stopped)"),
    "D": ("stop_time_by_subunit.csv", "pct_of_stop_time", "Time at stops (% of total stop time)"),
}


def draw(ax, residue_dirs, panel):
    """residue_dirs: {"GIRK1/2": .../residue_a5b3, "GIRK2": ...}; panel: "C" or "D"."""
    fname, ycol, ylabel = PANELS[panel]
    x, ticks, labels, groups = 0.0, [], [], []
    for j, (ch, d) in enumerate(residue_dirs.items()):
        t = pd.read_csv(os.path.join(d, "tables", fname))
        t = t[t.subunit != "all subunits"]          # drop the total row
        if j > 0:
            x += 0.8                                # gap between channels
        xs = []
        for _, r in t.iterrows():
            y = r[ycol]
            ax.bar(x, y, 0.7, color=COLOR[ch])
            ax.errorbar(x, y, [[y - r.ci95_low], [r.ci95_high - y]], color=INK,
                        lw=0.8, capsize=2.5, capthick=0.8)
            if r.subunit == "G1":
                ax.text(x, r.ci95_high + 1.5, f"{y:.0f}%", ha="center", va="bottom",
                        fontsize=7, fontweight="bold")
            print(f"6{panel}  {ch} {r.subunit}: {y:.2f} ({r.ci95_low}-{r.ci95_high})")
            ticks.append(x)
            labels.append("GIRK1" if r.subunit == "G1" else r.subunit)
            xs.append(x)
            x += 1
        groups.append((np.mean(xs), ch))
    ax.plot([ticks[0] - 0.6, ticks[-1] + 0.45], [25, 25], ls=(0, (3, 2)), color=GREY, lw=0.7, zorder=0)
    ax.text(ticks[-1] + 0.5, 25, "25%", color=GREY, fontsize=6, ha="left", va="center")
    ax.set_xlim(ticks[0] - 0.6, ticks[-1] + 1.3)
    ax.set_xticks(ticks, labels, fontsize=6.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel(ylabel)
    for xm, ch in groups:
        ax.text(xm, -0.17, ch, transform=ax.get_xaxis_transform(), ha="center",
                fontsize=7, fontweight="bold")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", required=True, help="GIRK1/2 residue_a5b3 folder (contains tables/)")
    p.add_argument("--g2", required=True, help="GIRK2 residue_a5b3 folder (contains tables/)")
    p.add_argument("--out_dir", default=".", help="where to write Fig6C and Fig6D")
    a = p.parse_args()
    dirs = {"GIRK1/2": a.g12, "GIRK2": a.g2}
    for panel in "CD":
        fig, ax = plt.subplots(figsize=(3.3, 2.3))
        draw(ax, dirs, panel)
        save(fig, os.path.join(a.out_dir, f"Fig6{panel}"))


if __name__ == "__main__":
    main()
