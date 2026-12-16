"""
Fig. 7 - all panels in one figure.

  A fig7_routes.py (routes, GIRK1/2 and GIRK2)   B fig7_exchange.py   C fig7_last_stop.py

Example
  python3 manuscript_figures/fig7.py --results /path/to/results --out Figure7
"""
import argparse
import os

import matplotlib.pyplot as plt

import fig7_routes as A
import fig7_exchange as B
import fig7_last_stop as C
from style import save


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="results folder that contains G12/ and G2/")
    p.add_argument("--g12_stride", default="G12/aggregated_site_chain/t3.5_d10_stride5", help="relative to --results")
    p.add_argument("--g2_stride", default="G2/aggregated_site_chain/t3.5_d2", help="relative to --results")
    p.add_argument("--residue", default="residue_a5b3")
    p.add_argument("--bc_font", type=float, default=8.5, help="font size (pt) in panels B and C (default 8.5)")
    p.add_argument("--out", default="Figure7")
    a = p.parse_args()
    g12 = os.path.join(a.results, a.g12_stride, a.residue)
    g2 = os.path.join(a.results, a.g2_stride, a.residue)

    fig = plt.figure(figsize=(7.0, 6.6))
    top = fig.add_gridspec(1, 2, wspace=0.08, left=0.03, right=0.99, top=0.98, bottom=0.6)
    bot = fig.add_gridspec(3, 2, width_ratios=[1, 1], wspace=0.3, hspace=0.18,
                           left=0.095, right=0.985, top=0.45, bottom=0.075)
    axA1, axA2 = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    A.draw(axA1, g12, "GIRK1/2")
    A.draw(axA2, g2, "GIRK2")
    A.draw_scale(fig.add_axes([0.36, 0.525, 0.3, 0.075]))
    with plt.rc_context({"font.size": a.bc_font, "axes.labelsize": a.bc_font,
                         "xtick.labelsize": a.bc_font, "ytick.labelsize": a.bc_font}):
        axB = [fig.add_subplot(bot[0, 0])]
        axB += [fig.add_subplot(bot[k, 0], sharex=axB[0]) for k in (1, 2)]
        B.draw(axB, g12, g2)
        axC = fig.add_subplot(bot[:, 1])
        C.draw(axC, {"GIRK1/2": g12, "GIRK2": g2})
    fig.text(0.005, 0.995, "A", fontsize=14, fontweight="bold", ha="left", va="top")
    for ax, L, dx in [(axB[0], "B", -0.14), (axC, "C", -0.13)]:
        ax.text(dx, 1.06, L, transform=ax.transAxes, fontsize=14, fontweight="bold", ha="right", va="bottom")
    save(fig, a.out)


if __name__ == "__main__":
    main()
