#!/usr/bin/env python3
"""
count_permeations.py - count K+ permeation events the same way GirkAnalyzer does,
in one standalone file (needs only MDAnalysis + numpy).

It reproduces, step by step, what main.py does with
analysis/channels.py (Channel) and analysis/ion_analysis.py (IonPermeationAnalysis):

  * 4 cylinders ("regions") along the pore, each between an upper and a lower
    ring of 4 CA atoms (one per subunit), recomputed every frame:
        region 1: Y after GYG   -> SF (T of TIGYG)      radius  2.5 A  (lower end -3 A)
        region 2: SF            -> Asn (cavity)          radius 15.0 A  (both ends -3 A)
        region 3: Asn           -> HBC                   radius 15.0 A  (lower end -2 A)
        region 4: HBC           -> upper G-loop          radius 10.0 A
    An ion is in the first region (1..4) whose cylinder contains it, else 0.
  * An ion is tracked from the first frame it is in region 1 (or in region 2 at
    the first frame) until the end of the trajectory.
  * Its region sequence is turned into stretches, and a permeation is counted
    when the ion has gone 1 -> (2 and/or 3) -> 4 and then leaves (region 0).
    Going back up resets the later stages; an ion can permeate more than once.

Usage
-----
  # default residues (current system: T154 = 100, HBC 138.., G-loop 265.., Asn 130..):
  python count_permeations.py --top com_4fs.prmtop --traj protein.nc

  # or an older preset (residue numbers copied from main.py):
  python count_permeations.py --top com_4fs.prmtop --traj protein.nc --channel_type G12 --run_number 3

  # or give the 5 residue rings yourself (4 resids each, same subunit order):
  python count_permeations.py --top com.prmtop --traj protein.nc \
      --sf_top 105,429,754,1080 --sf 100,424,749,1075 --asn 130,454,779,1105 \
      --hbc 138,462,787,1113 --gloop 265,589,914,1240

Output (in --out, default ./permeation_count/):
  permeation_table.csv / .json   one row per event, frames where each region starts/ends
  ion_region_tracking.json       region of every tracked ion in every frame
  ion_stages_reached.json        the stretches each tracked ion went through
"""
import argparse
import copy
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import MDAnalysis as mda


# ---------------------------------------------------------------------------
# Residue presets (from main.py). Each: Y-after-GYG, SF, Asn, HBC, upper G-loop
# ---------------------------------------------------------------------------
_GAT_NUMBERING = dict(
    sf_top=[105, 429, 754, 1080], sf=[100, 424, 749, 1075], asn=[130, 454, 779, 1105],
    hbc=[138, 462, 787, 1113], gloop=[265, 589, 914, 1240])

PRESETS = {
    # current system (default when no --channel_type is given):
    # SF tube 100-106 / 424-430 / 748-754 / 1072-1078 = T154..R160 -> T = 100.., Y159 = 105..
    "current": dict(sf_top=[105, 429, 753, 1077], sf=[100, 424, 748, 1072], asn=[130, 454, 778, 1102],
                    hbc=[138, 462, 786, 1110], gloop=[265, 589, 913, 1237]),
    "G4": dict(sf_top=[106, 431, 756, 1081], sf=[100, 425, 750, 1075], asn=[130, 455, 780, 1105],
               hbc=[138, 463, 788, 1113], gloop=[265, 590, 915, 1240]),
    "G2": dict(sf_top=[105, 433, 761, 1089], sf=[100, 428, 756, 1084], asn=[130, 458, 786, 1114],
               hbc=[138, 466, 794, 1122], gloop=[265, 593, 921, 1249]),
    # G12 WT, runs 1-20
    "G12": dict(sf_top=[106, 431, 755, 1080], sf=[101, 426, 750, 1075], asn=[131, 456, 780, 1105],
                hbc=[139, 464, 788, 1113], gloop=[266, 591, 915, 1240]),
    # G12 WT runs > 20 use the GAT / D173N numbering (see main.py)
    "G12_new": _GAT_NUMBERING,
    "G12_ML": dict(sf_top=[106, 431, 756, 1081], sf=[101, 426, 751, 1076], asn=[131, 456, 781, 1106],
                   hbc=[139, 464, 789, 1114], gloop=[266, 591, 916, 1241]),
    "G12_GAT": _GAT_NUMBERING,
    "G12_D173N": _GAT_NUMBERING,
    "G12_D173N_4fs": _GAT_NUMBERING,
    "G12_E141Q": _GAT_NUMBERING,
    "G12_E141Q_4fs": _GAT_NUMBERING,
}

# (radius, gate_num) per region, as in main.py / Channel.compute_geometry
REGION_SETUP = [(2.5, 1), (15.0, 2), (15.0, 3), (10.0, 4)]


# ---------------------------------------------------------------------------
# Geometry (= analysis/channels.py Channel)
# ---------------------------------------------------------------------------
class Region:
    def __init__(self, u, upper_resids, lower_resids, gate_num, radius):
        self.upper = self._ca(u, upper_resids)
        self.lower = self._ca(u, lower_resids)
        self.gate_num = gate_num
        self.radius = radius

    @staticmethod
    def _ca(u, resids):
        idx = []
        for r in resids:
            sel = u.select_atoms(f"resid {r} and name CA")
            if len(sel) == 0:
                raise SystemExit(f"No CA atom for resid {r} - check the residue numbers.")
            idx.append(sel[0].index)
        return u.atoms[idx]

    def update(self):
        offset = 3
        up = self.upper.center_of_mass()
        lo = self.lower.center_of_mass()
        if self.gate_num == 2:
            up[2] -= offset
            lo[2] -= offset
        elif self.gate_num == 1:
            lo[2] -= offset
        elif self.gate_num == 3:
            lo[2] -= 2
        vec = lo - up
        self.length = np.linalg.norm(vec)
        self.axis = vec / self.length
        self.center = (up + lo) / 2

    def contains(self, pos):
        rel = pos - self.center
        axial = np.dot(rel, self.axis)
        radial = np.linalg.norm(rel - axial * self.axis)
        return radial <= self.radius and abs(axial) <= self.length / 2


def region_of(regions, pos):
    for i, reg in enumerate(regions, start=1):
        if reg.contains(pos):
            return i
    return 0


# ---------------------------------------------------------------------------
# Tracking (= IonPermeationAnalysis.ion_counter)
# ---------------------------------------------------------------------------
def track_ions(u, regions, ions, start_frame, end_frame):
    tracking = {}            # ion resid -> {frame: region}
    n = end_frame - start_frame + 1
    for k, ts in enumerate(u.trajectory[start_frame:end_frame + 1]):
        if k % 500 == 0:
            print(f"  frame {ts.frame} ({k + 1}/{n})", flush=True)
        for reg in regions:
            reg.update()
        for ion in ions:
            ion_id = int(ion.resid)
            r = region_of(regions, ion.position)
            if (r == 1 or (ts.frame == start_frame and r == 2)) and ion_id not in tracking:
                tracking[ion_id] = {}
            if ion_id in tracking:
                tracking[ion_id][ts.frame] = r
    return tracking


# ---------------------------------------------------------------------------
# Event detection (= detect_permeation_events + extract_permeation_events)
# ---------------------------------------------------------------------------
def stages_from_tracking(region_seq, start_frame):
    stages = []
    prev_region = 0
    seg_start = min(region_seq.keys())
    for frame, region in region_seq.items():
        if prev_region != region:
            if region == 1 and frame == start_frame:
                stages.append({"state": 0, "start": start_frame, "end": start_frame})
            elif region == 2 and frame == start_frame:
                stages.append({"state": 0, "start": start_frame, "end": start_frame})
                stages.append({"state": 1, "start": start_frame, "end": start_frame})
            else:
                stages.append({"state": prev_region, "start": seg_start, "end": frame - 1})
            seg_start = frame
        prev_region = region
    stages.append({"state": prev_region, "start": seg_start, "end": frame})
    return stages


def events_from_stages(stages_reached):
    """Assumption (as in GirkAnalyzer): ions always pass region 4 before leaving."""
    all_events = []
    stage_seq = []
    prev_state = 0
    timeline = {i: {"start": None, "end": None} for i in range(1, 5)}

    def reset():
        for i in range(1, 5):
            timeline[i]["start"] = None
            timeline[i]["end"] = None

    s = 0
    for e in stages_reached:
        s = e["state"]
        if s == 0:
            if prev_state in [1, 2, 3]:
                reset()
                stage_seq = []
            else:
                continue
        else:
            if s == 1 and prev_state == 0 and (1 in stage_seq and 4 in stage_seq):
                all_events.append(copy.deepcopy(timeline))
                reset()
                stage_seq = []
            for ls in [n for n in stage_seq if n >= s]:
                timeline[ls]["start"] = None
                timeline[ls]["end"] = None
                stage_seq.remove(ls)
            timeline[s]["start"] = e["start"]
            timeline[s]["end"] = e["end"]
            stage_seq.append(s)
        # NOTE: like the original code, prev_state is never updated (stays 0)

    if (1 in stage_seq and 4 in stage_seq and (2 in stage_seq or 3 in stage_seq)) and s == 0:
        all_events.append(copy.deepcopy(timeline))
    return all_events


def to_row(ion_id, ev):
    def g(i, k):
        return ev[i][k]
    s1 = g(1, "start")
    e1 = g(1, "end") if g(1, "end") is not None else g(2, "start")
    s2 = g(2, "start") if g(2, "start") is not None else g(1, "end")
    e2 = g(2, "end") if g(2, "end") is not None else g(3, "start")
    s3 = g(3, "start") if g(3, "start") is not None else g(2, "end")
    e3 = g(3, "end") if g(3, "end") is not None else g(4, "start")
    s4 = g(4, "start") if g(4, "start") is not None else g(3, "end")
    e4 = g(4, "end")
    return {"ion_id": int(ion_id), "R1_start": int(s1), "R1_end": int(e1),
            "R2_start": int(s2), "R2_end": int(e2), "R3_start": int(s3), "R3_end": int(e3),
            "R4_start": int(s4), "R4_end": int(e4), "total_time": int(e4) - int(s1)}


# ---------------------------------------------------------------------------
def parse_resids(text):
    vals = [int(x) for x in text.replace(" ", "").split(",") if x]
    if len(vals) != 4:
        raise argparse.ArgumentTypeError("give 4 resids, e.g. 100,424,749,1075")
    return vals


def main():
    p = argparse.ArgumentParser(description="Count K+ permeation events (GirkAnalyzer method).")
    p.add_argument("--top", required=True, help="topology (e.g. com_4fs.prmtop)")
    p.add_argument("--traj", required=True, help="trajectory (e.g. protein.nc)")
    p.add_argument("--channel_type", choices=sorted(PRESETS), default="current",
                   help="residue preset (default 'current' = the new numbering; others from main.py)")
    p.add_argument("--run_number", type=int, default=None,
                   help="with --channel_type G12: runs > 20 use the newer numbering (as main.py)")
    for name, helptext in [("sf_top", "Y after GYG"), ("sf", "SF, T of TIGYG"),
                           ("asn", "cavity Asn"), ("hbc", "HBC gate residue"),
                           ("gloop", "upper G-loop residue")]:
        p.add_argument(f"--{name}", type=parse_resids, default=None,
                       help=f"4 resids ({helptext}); overrides the preset")
    p.add_argument("--ion_selection", default="resname K+ K")
    p.add_argument("--start_frame", type=int, default=0)
    p.add_argument("--end_frame", type=int, default=None, help="default: last frame")
    p.add_argument("--frame_duration", type=float, default=None,
                   help="ns per frame (G12: 0.075, G2: 0.4); if given, also prints events per microsecond")
    p.add_argument("--out", default="permeation_count", help="output folder")
    args = p.parse_args()

    # residue rings
    ct = args.channel_type
    if ct == "G12" and args.run_number is not None and args.run_number > 20:
        ct = "G12_new"
    res = dict(PRESETS[ct]) if ct else {}
    for k in ["sf_top", "sf", "asn", "hbc", "gloop"]:
        if getattr(args, k) is not None:
            res[k] = getattr(args, k)
    missing = [k for k in ["sf_top", "sf", "asn", "hbc", "gloop"] if k not in res]
    if missing:
        raise SystemExit(f"Missing residues: {missing}. Give --channel_type or --{' --'.join(missing)}.")

    rings = [res["sf_top"], res["sf"], res["asn"], res["hbc"], res["gloop"]]
    print(f"System: {ct or 'custom'}")
    for name, ring in zip(["Y after GYG", "SF", "Asn", "HBC", "G-loop"], rings):
        print(f"  {name:<12} {ring}")

    u = mda.Universe(args.top, args.traj)
    ions = u.select_atoms(args.ion_selection)
    if len(ions) == 0:
        raise SystemExit(f"No ions for selection '{args.ion_selection}'.")
    regions = [Region(u, rings[i], rings[i + 1], gate_num=g, radius=rad)
               for i, (rad, g) in enumerate(REGION_SETUP)]

    start = args.start_frame
    end = len(u.trajectory) - 1 if args.end_frame is None else args.end_frame
    print(f"{len(ions)} ions, frames {start}-{end}")

    tracking = track_ions(u, regions, ions, start, end)

    table, stages_all = [], {}
    for ion_id, seq in tracking.items():
        stages = stages_from_tracking(seq, start)
        stages_all[ion_id] = stages
        for ev in events_from_stages(stages):
            table.append(to_row(ion_id, ev))
    table.sort(key=lambda r: r["R1_start"])

    # ---- print ----
    cols = ["ion_id", "R1_start", "R1_end", "R2_start", "R2_end",
            "R3_start", "R3_end", "R4_start", "R4_end", "total_time"]
    print("\n" + "=" * 100)
    print("".join(f"{c:<10}" for c in cols))
    print("-" * 100)
    for r in table:
        print("".join(f"{r[c]:<10}" for c in cols))
    print("-" * 100)
    print(f"Total permeation events: {len(table)}")
    multi = {i: c for i, c in Counter(r["ion_id"] for r in table).items() if c > 1}
    if multi:
        print("Ions that permeated more than once: " +
              ", ".join(f"{i} ({c}x)" for i, c in sorted(multi.items())))
    if args.frame_duration:
        t_us = (end - start + 1) * args.frame_duration / 1000.0
        print(f"Simulated time: {t_us:.3f} us -> {len(table) / t_us:.2f} events/us")

    # ---- save ----
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "permeation_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(table)
    with open(out / "permeation_table.json", "w") as f:
        json.dump(table, f, indent=2)
    with open(out / "ion_region_tracking.json", "w") as f:
        json.dump({str(i): {str(fr): r for fr, r in s.items()} for i, s in tracking.items()}, f, indent=2)
    with open(out / "ion_stages_reached.json", "w") as f:
        json.dump({str(i): s for i, s in stages_all.items()}, f, indent=2)
    print(f"Saved to {out.resolve()}/")


if __name__ == "__main__":
    main()
