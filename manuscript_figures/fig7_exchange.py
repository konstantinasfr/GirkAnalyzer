"""
Fig. 7B - when does the previous occupant leave, relative to the arrival of a new K+?

For every arrival at a residue that already held a K+ (the previous occupant),
lag = time the previous occupant left minus time the new ion arrived.
|lag| <= 1 ns counts as an exchange (shaded); lag < -1 ns: it left before;
lag > +1 ns: it left after. Previous occupants still there at the end of the
new ion's stop have no lag and are not drawn (they are counted in the % shown).

Groups (as in tables/handover_exchange_pooled*.csv):
  GIRK1/2  GIRK1 Glu141 + Asp173
  GIRK1/2  Glu152 (GIRK2 subunits)
  GIRK2    Glu152

Reads <residue_dir>/tables/handover_exchange_arrivals.csv for each channel.
Percentages are of arrivals with a previous occupant; the exchange % printed in
each panel matches handover_exchange_pooled.csv.

Example
  python3 manuscript_figures/fig7_exchange.py \
      --g12 /path/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 \
      --g2  /path/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out Fig7B
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from style import COLOR, INK, GREY, save

WINDOW = 1.0           # ns, exchange window
XLIM = 6.0             # ns shown on each side; lags beyond are piled in the end bins
# one bar per analysed frame (frame_ns column: 0.375 ns GIRK1/2, 0.4 ns GIRK2), centred on each lag


def groups(g12_dir, g2_dir):
    a = pd.read_csv(os.path.join(g12_dir, "tables", "handover_exchange_arrivals.csv"))
    b = pd.read_csv(os.path.join(g2_dir, "tables", "handover_exchange_arrivals.csv"))
    a, b = a[a.resident.notna()], b[b.resident.notna()]
    return [
        ("GIRK1/2, GIRK1 Glu141 + Asp173", COLOR["GIRK1/2"], a[a.site.isin(["E141.G1", "D173.G1"])]),
        ("GIRK1/2, Glu152", "#84b9f3", a[a.site.str.startswith("E152")]),
        ("GIRK2, Glu152", COLOR["GIRK2"], b[b.site.str.startswith("E152")]),
    ]


def draw(axes, g12_dir, g2_dir):
    """axes: list of 3 axes (top to bottom), sharing x."""
    fs = plt.rcParams["font.size"]           # text sizes follow the current font size
    for ax, (name, c, g) in zip(axes, groups(g12_dir, g2_dir)):
        n = len(g)
        fn = float(g.frame_ns.iloc[0])
        k = int(np.ceil(XLIM / fn))
        edges = (np.arange(-k, k + 2) - 0.5) * fn
        lag = g.leave_lag_ns.dropna().clip(edges[0] + 1e-6, edges[-1] - 1e-6)
        ex = (g.leave_lag_ns.abs() <= WINDOW).sum()
        before = (g.leave_lag_ns < -WINDOW).sum()
        after = (g.leave_lag_ns > WINDOW).sum()
        print(f"7B  {name}: n={n}, exchange {ex} ({100*ex/n:.1f}%), "
              f"left before {before} ({100*before/n:.1f}%), left after {after} ({100*after/n:.1f}%)")
        h, _ = np.histogram(lag, bins=edges)
        ax.axvspan(-WINDOW, WINDOW, color="#ececec", zorder=0, lw=0)
        ax.bar(edges[:-1], 100 * h / n, width=fn, align="edge", color=c, edgecolor="white", lw=0.4, zorder=2)
        ax.text(0.01, 0.95, f"{name}\nn = {n}", transform=ax.transAxes, fontsize=fs - 0.5, va="top")
        ax.text(0.99, 0.95, f"exchange {100*ex/n:.0f}%\nleft before {100*before/n:.0f}%",
                transform=ax.transAxes, fontsize=fs - 0.5, va="top", ha="right", color=INK)
        ax.set_ylim(0, 28)
        ax.set_yticks([0, 10, 20])
        ax.set_xlim(-XLIM, XLIM)
    axes[0].text(0, 1.02, "exchange (±1 ns)", transform=axes[0].get_xaxis_transform(),
                 ha="center", va="bottom", fontsize=fs - 1, color=GREY)
    axes[1].set_ylabel("% of arrivals with a previous occupant")
    axes[-1].set_xlabel("Previous occupant left (ns) relative to new arrival")
    axes[-1].set_xticks(np.arange(-6, 7, 2))
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", required=True, help="GIRK1/2 residue_a5b3 folder")
    p.add_argument("--g2", required=True, help="GIRK2 residue_a5b3 folder")
    p.add_argument("--out", default="Fig7B")
    a = p.parse_args()
    fig, axes = plt.subplots(3, 1, figsize=(3.2, 3.2), sharex=True, gridspec_kw=dict(hspace=0.15))
    draw(axes, a.g12, a.g2)
    save(fig, a.out)


if __name__ == "__main__":
    main()
