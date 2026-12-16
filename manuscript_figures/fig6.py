"""
Fig. 6 - all four panels in one figure (7.0 x 4.9 in).

Uses the same drawing code as the single-panel scripts:
  A fig6_permeation_rate.py   B fig6_example_ion.py   C, D fig6_stops_by_subunit.py

Example
  python manuscript_figures/fig6.py --results /path/to/results \
      --g12_perm /path/G12/permeation_summary --g2_perm /path/G2/permeation_summary
"""
import argparse
import os

import matplotlib.pyplot as plt

import fig6_example_ion as B
import fig6_permeation_rate as A
import fig6_stops_by_subunit as CD
from style import save


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", required=True, help="results folder that contains G12/ and G2/")
    p.add_argument("--g12_stride", default="G12/aggregated_site_chain/t3.5_d10_stride5", help="relative to --results")
    p.add_argument("--g2_stride", default="G2/aggregated_site_chain/t3.5_d2", help="relative to --results")
    p.add_argument("--residue", default="residue_a5b3")
    p.add_argument("--g12_perm", required=True, help="GIRK1/2 permeation_summary folder")
    p.add_argument("--g2_perm", required=True, help="GIRK2 permeation_summary folder")
    p.add_argument("--run", type=int, default=8, help="example ion for panel B (GIRK1/2)")
    p.add_argument("--event", type=int, default=16)
    p.add_argument("--frame_ns", type=float, default=0.375)
    p.add_argument("--dots_beside", action="store_true", help="panel A: run dots next to the bars")
    p.add_argument("--out", default="Figure6")
    a = p.parse_args()

    g12 = os.path.join(a.results, a.g12_stride)
    g2 = os.path.join(a.results, a.g2_stride)
    res = {"GIRK1/2": os.path.join(g12, a.residue), "GIRK2": os.path.join(g2, a.residue)}

    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], hspace=0.38, wspace=0.22,
                          left=0.075, right=0.985, top=0.95, bottom=0.10)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    A.draw(axA, {"GIRK1/2": a.g12_perm, "GIRK2": a.g2_perm}, dots_beside=a.dots_beside)
    B.draw(axB, g12, a.run, a.event, a.frame_ns, a.residue, "GIRK1/2")
    CD.draw(axC, res, "C")
    CD.draw(axD, res, "D")
    for ax, L, dx in [(axA, "A", -0.12), (axB, "B", -0.24), (axC, "C", -0.12), (axD, "D", -0.08)]:
        ax.text(dx, 1.03, L, transform=ax.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
    save(fig, a.out)


if __name__ == "__main__":
    main()

'''
python3 manuscript_figures/fig6.py --results /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results --g12_perm /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12/permeation_summary --g2_perm /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G2/permeation_summary --out /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/manuscript_figures/Figure6
'''