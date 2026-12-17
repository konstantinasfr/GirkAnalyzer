"""
Fig. 6B - how stops are defined, shown for one ion, frame by frame.

Each dot is one frame, placed on the nearest residue within 3.5 A (the `contact`
column of frames_all.csv). Rows follow the pore from top to bottom: selectivity
filter (where the ion starts, t = 0), the Glu ring, the lower Asp/Asn ring, and
below the cavity (where it ends). Frames with no residue within 3.5 A sit in a
separate strip underneath, since their height in the pore is not recorded. Stops come from
visits.csv (>=2 consecutive frames at one residue) and are shaded; contacts that
are not part of a stop are open circles ("1 frame: not a stop").

Reads
  <stride_dir>/frames_all.csv            contact per frame
  <stride_dir>/<residue>/events.csv      end_1 (left the filter), end_2 (left the cavity), ion_id
  <stride_dir>/<residue>/visits.csv      stops (site, start, end)

Example (the ion in the manuscript)
  python manuscript_figures/fig6_example_ion.py \
      --stride_dir /path/G12/aggregated_site_chain/t3.5_d10_stride5 \
      --run 8 --event 16 --frame_ns 0.375 --out Fig6B
"""
import argparse
import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from style import COLOR, GREY, POINT, save

RES = {"E141": "Glu141", "D173": "Asp173", "N184": "Asn184", "E152": "Glu152"}


def label(site):
    res, sub = site.split(".")
    who = "GIRK1" if sub == "G1" else "GIRK2" + sub[1]
    return f"{who} {RES.get(res, res)}"


def draw(ax, stride_dir, run, event, frame_ns, residue="residue_a5b3", channel="GIRK1/2"):
    c = COLOR[channel]
    ev = pd.read_csv(os.path.join(stride_dir, residue, "events.csv"))
    ev = ev[(ev.run == run) & (ev.event == event)].iloc[0]
    vis = pd.read_csv(os.path.join(stride_dir, residue, "visits.csv"))
    vis = vis[(vis.run == run) & (vis.event == event)]
    fr = pd.read_csv(os.path.join(stride_dir, "frames_all.csv"), usecols=["run", "event", "frame", "contact"])
    fr = fr[(fr.run == run) & (fr.event == event) & fr.frame.between(ev.end_1, ev.end_2)]
    t0 = ev.end_1
    print(f"6B  run {run}, event {event}, ion {ev.ion_id}: {ev.path}")
    print(fr[["frame", "contact"]].to_string(index=False))

    # rows follow the pore from top to bottom: selectivity filter, Glu ring, lower ring (Asp/Asn),
    # then "left the cavity"; frames with no residue within 3.5 A go in a separate strip underneath
    sites = list(fr.contact.dropna().unique())
    glu = [s for s in ["E141.G1"] if s in sites] + sorted(s for s in sites if s.startswith("E") and not s.endswith(".G1"))
    low = [s for s in ["D173.G1"] if s in sites] + sorted(s for s in sites if not s.startswith("E") and not s.endswith(".G1"))
    order = ["SF"] + glu + low + ["EXIT"]
    rows = {s: len(order) - k for k, s in enumerate(order)}     # SF on top ... EXIT at 1
    rows[None] = -0.4                                           # strip below the axis break

    in_stop = set()
    for _, s in vis.iterrows():
        a, b, y = (s.start - t0) * frame_ns, (s.end - t0) * frame_ns, rows[s.site]
        ax.add_patch(Rectangle((a - 0.17, y - 0.22), b - a + 0.34, 0.44, color=c, alpha=0.18, lw=0, zorder=1))
        ax.text((a + b) / 2, y + 0.3, "stop", ha="center", va="bottom", fontsize=6, color=c)
        in_stop.update(range(int(s.start), int(s.end) + 1))

    path = [(0.0, rows["SF"])]                                  # left the filter at t = 0
    xs = []
    for _, r in fr.iterrows():
        site = r.contact if isinstance(r.contact, str) else None
        x, y = (r.frame - t0) * frame_ns, rows[site]
        xs.append(x)
        if site is None:
            ax.plot(x, y, "o", ms=3.2, color=POINT, zorder=3)
            continue
        path.append((x, y))
        if r.frame in in_stop:
            ax.plot(x, y, "o", ms=4, color=c, zorder=3)
        else:
            ax.plot(x, y, "o", ms=4, mfc="white", mec=c, mew=0.8, zorder=3)
    path.append((xs[-1], rows["EXIT"]))                         # left the cavity at the last frame
    px, py = zip(*path)
    ax.plot(px, py, color="#bdbdbd", lw=0.6, zorder=2)
    ax.plot(0, rows["SF"], "s", ms=4.5, color="#555555", zorder=3)
    ax.plot(xs[-1], rows["EXIT"], "v", ms=5, color="#555555", zorder=3)
    ax.text(0.15, rows["SF"], "left the filter", fontsize=6, color=GREY, va="center")
    ax.text(xs[-1] - 0.15, rows["EXIT"], "left the cavity", fontsize=6, color=GREY, va="center", ha="right")

    single = [(x, rows[r.contact]) for (_, r) in fr.iterrows()
              if isinstance(r.contact, str) and r.frame not in in_stop
              for x in [(r.frame - t0) * frame_ns]]
    if single:  # label the first single-frame contact only
        x, y = single[0]
        ax.annotate("", xy=(x, y + 0.12), xytext=(x + 0.15, y + 0.7),
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
        ax.text(x + 0.15, y + 0.75, "1 frame: not a stop", fontsize=6, color=GREY, va="bottom")

    names = {"SF": "Selectivity filter", "EXIT": "Below the cavity"}
    ax.set_yticks([rows[s] for s in order] + [rows[None]],
                  [names.get(s) or label(s) for s in order] + ["No residue\nwithin 3.5 Å"])
    ax.axhline(0.3, color="#9e9e9e", lw=0.6, ls=(0, (2, 2)), zorder=0)   # break between pore rows and the strip
    ax.set_ylim(-0.9, len(order) + 0.75)
    ax.set_xlabel("Time after leaving the selectivity filter (ns)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#ececec", lw=0.6, zorder=0)
    ax.text(1.0, 1.04, f"{channel}, run {run}, ion {ev.ion_id}; one dot per frame ({frame_ns:g} ns)",
            transform=ax.transAxes, ha="right", color=GREY, fontsize=6.5)
    ax.set_xlim(-0.3, xs[-1] + 0.3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stride_dir", required=True, help="folder with frames_all.csv and the residue folder")
    p.add_argument("--residue", default="residue_a5b3", help="residue folder name (default residue_a5b3)")
    p.add_argument("--run", type=int, default=8)
    p.add_argument("--event", type=int, default=16)
    p.add_argument("--frame_ns", type=float, default=0.375, help="time per analysed frame (0.375 G12, 0.4 G2)")
    p.add_argument("--channel", default="GIRK1/2", choices=["GIRK1/2", "GIRK2"])
    p.add_argument("--out", default="Fig6B")
    a = p.parse_args()
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    draw(ax, a.stride_dir, a.run, a.event, a.frame_ns, a.residue, a.channel)
    save(fig, a.out)


if __name__ == "__main__":
    main()
