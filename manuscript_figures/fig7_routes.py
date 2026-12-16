"""
Fig. 7A - main routes of K+ between cavity residues (GIRK1/2 and GIRK2).

Columns = subunits; top row = Glu ring (Glu141 of GIRK1, Glu152 of GIRK2),
bottom row = lower ring (Asp173 of GIRK1, Asn184 of GIRK2); "out" = left the cavity.
For every residue its TOP_N (default 2) most frequent next stops are drawn
("left the cavity" counts as a next stop). Each arrow's % of departures from the
residue it starts at is shown by its thickness and colour together; the wedge
under the diagrams is the key. Moves into a GIRK1 residue (Glu141, Asp173) are
coloured; all other moves are thin grey. All moves are in Supplementary Table S8.

Reads <residue_dir>/tables/departures_next_residue.csv for each channel.

Example
  python3 manuscript_figures/fig7_routes.py \
      --g12 /path/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 \
      --g2  /path/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out Fig7A
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib.path import Path

from style import INK, GREY, save

TOP_N = 2
SUBS = {"GIRK1/2": ["G1", "2a", "2b", "2c"], "GIRK2": ["2a", "2b", "2c", "2d"]}
RES = {"E141": "Glu141", "D173": "Asp173", "E152": "Glu152", "N184": "Asn184"}
Y_GLU, Y_LOW, R = 1.0, 0.0, 0.27
OUT = np.array([0.0, -1.05])
FILL_G1, EDGE_G1 = "#fbd5b8", "#e9a77a"     # GIRK1 residues
FILL_G2, EDGE_G2 = "#d6e3f0", "#9fb3c8"     # GIRK2 residues

# % of departures -> colour (pale to dark) and thickness, shared by both channels
PMIN, PMAX = 10, 65
CMAP = LinearSegmentedColormap.from_list("pct", ["#a9cbf2", "#6fa9ee", "#2370cd", "#0e3d7e"])
SCALE_TICKS = (10, 20, 40, 60)
OTHER = "#c8c8c8"                         # all moves not into GIRK1


def shade(pct):
    return CMAP(np.clip((pct - PMIN) / (PMAX - PMIN), 0, 1))


def width(pct):
    return 0.1 + pct * 0.042                 # ~0.5 pt at 10%, ~2.8 pt at 65%


def pos(site, ch):
    if site == "Exit":
        return OUT
    res, sub = site.split(".")
    return np.array([SUBS[ch].index(sub) * 1.0, Y_GLU if res in ("E141", "E152") else Y_LOW])


def controls(src, dst, p0, p1, both_ways, ch):
    """Bezier control points (c1, c2) and centre offsets for one move, in the
    style of the cartoon: thin curves that leave and enter the circles smoothly."""
    dx, dy = p1 - p0
    k = abs(dx)
    off = np.zeros(2)
    if dst == "Exit" or dx == 0:                         # straight; same subunit side by side
        if dx == 0 and dst != "Exit":
            off = np.array([-0.075 if dy < 0 else 0.075, 0])
        return [p0 + off + (p1 - p0) / 3, p0 + off + 2 * (p1 - p0) / 3], off
    if dst.startswith("D173") and src.startswith("E152"):     # Glu152 -> Asp173, sweeping under
        if k == 1:
            return [p0 + [-0.25, -0.35], p1 + [0.45, 0.3]], off
        w = np.array([p0[0] - 0.5, -0.05])                   # down the gap left of its column, then under the row
        return [p0 + [-0.3, -0.2], w + [0, 0.35], w, w + [0, -0.4], p1 + [0.35 + 0.1 * k, -0.45 - 0.08 * k]], off
    if dst.startswith("D173"):                                # Asn184 -> Asp173, arcs below
        if k == 1:
            return [p0 + [-0.3, -0.12], p1 + [0.3, -0.12]], off
        return [p0 + [-0.15, -0.3 - 0.12 * k], p1 + [0.25 + 0.2 * k, -0.35 - 0.15 * k]], off
    if dy == 0 and p0[1] == Y_GLU:                            # along the Glu ring
        sg = np.sign(dx)
        if k == 1:
            b = (0.1 if dx > 0 else -0.1) if both_ways else 0.0
            return [p0 + [dx / 3, b], p0 + [2 * dx / 3, b]], off
        h = 0.3 + 0.22 * k
        return [p0 + [0.12 * sg, h], p1 + [-0.12 * sg, h]], off
    if dy > 0 and k == 1:                                     # Asn184 -> next subunit's Glu152
        sg = np.sign(dx)
        return [p0 + [0.45 * sg, 0.15], p1 + [-0.15 * sg, -0.45]], off
    if dy > 0 and k >= 2:                                     # Asn184 -> Glu152 across the row: hook under and up
        sg = np.sign(dx)
        w = np.array([p1[0] + 0.55 * sg, 0.3])            # under the row, then up the outside edge
        return [p0 + [-0.2 * sg, -0.8], w + [0, -1.15], w, w + [0, 0.35], p1 + [0.6 * sg, 0]], off
    if dy < 0 and src.startswith("E141"):                     # Glu141 -> an Asn184
        return [p0 + [1.0, -0.45], p1 + [-0.8, 0.45]], off
    return [p0 + (p1 - p0) / 3 + [0, 0.15], p0 + 2 * (p1 - p0) / 3 + [0, 0.15]], off


def unit(v):
    return v / np.linalg.norm(v)


def curve(ax, src, dst, pct, ch, both_ways):
    p0, p1 = pos(src, ch), pos(dst, ch)
    pts, off = controls(src, dst, p0, p1, both_ways, ch)
    c1, c2 = pts[0], pts[-1]
    gap = 0.04
    r1 = 0.17 if dst == "Exit" else R
    a = p0 + off + (R + gap) * unit(c1 - p0 - off) if np.linalg.norm(off) == 0 else p0 + off + [0, np.sign(p1[1]-p0[1]) * (R - 0.01 + gap)]
    b = p1 + off + (r1 + gap) * unit(c2 - p1 - off) if np.linalg.norm(off) == 0 else p1 + off + [0, np.sign(p0[1]-p1[1]) * (R - 0.01 + gap)]
    to_g1 = dst.split(".")[-1] == "G1"          # highlighted: moves into a GIRK1 residue
    lw = width(pct) if to_g1 else 0.35 + pct * 0.02
    col = shade(pct) if to_g1 else OTHER
    hs = 2.2 + lw * 1.1
    ax.add_patch(FancyArrowPatch(path=Path([a, *pts, b], [Path.MOVETO] + [Path.CURVE4] * (len(pts) + 1)),
                 arrowstyle=f"-|>,head_length={0.55*hs/5:.3f},head_width={0.3*hs/5:.3f}",
                 mutation_scale=5, lw=lw, color=col, capstyle="round",
                 joinstyle="round", zorder=(2.5 if to_g1 else 2) + pct / 1000))


def node(ax, site, ch):
    p = pos(site, ch)
    res, sub = site.split(".")
    g1 = sub == "G1"
    ax.add_patch(Circle(p, R, fc=FILL_G1 if g1 else FILL_G2, ec=EDGE_G1 if g1 else EDGE_G2,
                        lw=0.6, zorder=3))
    ax.text(p[0], p[1] + 0.06, RES[res], ha="center", va="center", fontsize=6.5,
            fontweight="bold", color=INK, zorder=4)
    ax.text(p[0], p[1] - 0.1, "GIRK1" if g1 else sub, ha="center", va="center",
            fontsize=5.5, color=GREY, zorder=4)


def draw(ax, residue_dir, ch, show_title=True, top_n=TOP_N):
    d = pd.read_csv(os.path.join(residue_dir, "tables", "departures_next_residue.csv"))
    top = d.sort_values("pct_of_departures", ascending=False).groupby("from_residue").head(top_n)
    moves = set(zip(top.from_residue, top.next_residue))
    for _, r in top.sort_values("pct_of_departures").iterrows():
        pct = r.pct_of_departures
        curve(ax, r.from_residue, r.next_residue, pct, ch, (r.next_residue, r.from_residue) in moves)
        print(f"7A  {ch}: {r.from_residue} -> {r.next_residue}: {pct:.1f}% of {r.departures} departures")
    for s in d.from_residue.unique():
        node(ax, s, ch)
    if (top.next_residue == "Exit").any():
        ax.add_patch(Circle(OUT, 0.17, fc="#555555", ec="none", zorder=3))
        ax.text(*OUT, "out", color="white", ha="center", va="center", fontsize=6, zorder=4)
    ax.set_xlim(-0.65, 3.4)
    ax.set_ylim(-1.3, 2.0)
    ax.set_aspect("equal")
    ax.axis("off")
    if show_title:
        ax.set_title(ch, fontsize=7.5, loc="left", pad=2, fontweight="bold")


def draw_scale(ax):
    """Wedge key: thick and dark at high %, thin and pale at low %."""
    grad = np.linspace(PMIN, PMAX, 512)[None, :]
    im = ax.imshow(grad, extent=[PMIN, PMAX, -0.12, 0.12], cmap=CMAP, aspect="auto",
                   vmin=PMIN, vmax=PMAX, interpolation="bilinear")
    hmax, hmin = width(PMAX) / 60, width(PMIN) / 60
    wedge = Polygon([[PMAX, -hmax], [PMIN, -hmin], [PMIN, hmin], [PMAX, hmax]],
                    closed=True, fc="none", ec="none", transform=ax.transData)
    ax.add_patch(wedge)
    im.set_clip_path(wedge)
    for v in SCALE_TICKS:
        ax.plot([v, v], [-0.12, -0.15], color=GREY, lw=0.5)
        ax.text(v, -0.18, f"{v}%", ha="center", va="top", fontsize=6)
    ax.text((PMIN + PMAX) / 2, 0.16, "% of departures from the residue that go to GIRK1", ha="center",
            va="bottom", fontsize=6.5, color=INK)
    ax.set_xlim(PMAX + 1, PMIN - 1)       # high % on the left
    ax.set_ylim(-0.32, 0.3)
    ax.axis("off")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", required=True, help="GIRK1/2 residue_a5b3 folder")
    p.add_argument("--g2", required=True, help="GIRK2 residue_a5b3 folder")
    p.add_argument("--top_n", type=int, default=TOP_N, help="next stops drawn per residue (default 2)")
    p.add_argument("--out", default="Fig7A")
    a = p.parse_args()
    fig = plt.figure(figsize=(7.0, 2.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.2], wspace=0.08, hspace=0.02)
    draw(fig.add_subplot(gs[0, 0]), a.g12, "GIRK1/2", top_n=a.top_n)
    draw(fig.add_subplot(gs[0, 1]), a.g2, "GIRK2", top_n=a.top_n)
    draw_scale(fig.add_axes([0.36, 0.02, 0.3, 0.13]))
    save(fig, a.out)


if __name__ == "__main__":
    main()
