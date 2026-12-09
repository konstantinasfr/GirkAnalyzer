"""
aggregate_site_chain.py
=======================
Pools analysis/site_chain.py over all runs of one or more systems: the frames,
stays and events CSVs of every RUN* are joined and the site-to-site chain is
analysed on the pooled ions, for both models (all residues, and grouped).

Input:  <base>/RUN*/site_chain/<settings>/{frames,stays,events,rmsd}_run*.csv
Output: <base>/aggregated_site_chain/<settings>/<model>_a<max_above>b<max_below>[_frame0][_preeq]/
        plus frames_all.csv / stays_all.csv / events_all.csv and equilibration.csv / .png
        (start frame of each run) in <settings>/
Only ions leaving the SF after their run has equilibrated are analysed (see
analysis/site_chain.py); --start_frames takes a CSV with columns run,start_frame
whose runs use that start instead of the one found from the RMSD.
<settings>: t<cutoff>_d<min_duration>, e.g. t3.5_d10

USAGE
-----
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12 \\
        [/path/girk_analyser_results/G2 ...] [--models residue grouped]
        [--max_above 5] [--max_below 3] [--max_sf 5] [--window N] [--include_frame0]
        [--start_frames starts.csv] [--eq_max_slope 0.5] [--eq_window_ns 30] [--include_preequil]
        [--crowded N]   (crowding checks: N+ other K+ = crowded; default 3 for G2, 4 otherwise)
        [--stride N [--stride_min_frames M]]
Each system folder is aggregated on its own, for every <settings> folder found in its runs.

COARSER TIME RESOLUTION  --stride N keeps only every N-th frame of the trajectory (frame % N == 0),
renumbers the kept frames 0, 1, 2 ... and rebuilds the stays from them: a stay = >= M kept frames in a
row closest to the same residue (M = --stride_min_frames, default: the settings' min_duration / N,
rounded, at least 2). Everything else (visits, hand-over, occupancy, plots) is the same analysis with
frame duration dt x N and occupancy / hand-over hold = M frames, window 1. E.g. G12 at 0.075 ns with
--stride 5 -> 0.375 ns frames, stays >= 2 frames (0.75 ns), comparable with G2 (0.4 ns, d2).
Output: <base>/aggregated_site_chain/<settings>_stride<N>/ . The per-run CSVs are not changed.
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12 --stride 5

RUN GROUPS  --groups FILE.csv [--group_col category] [--group_name by_ligand]: FILE has one row per
run (column 'run' or 'Run', e.g. 3 or RUN3) and a group column. After the pooled analysis, every group
is analysed again on its runs only, with the same outputs, in
<base>/aggregated_site_chain/<settings>[_strideN]/<group_name>/<group>/ . Runs not in FILE are left
out of the groups (still in the pooled analysis). E.g. the ML297 ligand categories (E = ligand on
Glu141, D = on Asp173, ...):
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12_ML --stride 5 \\
        --groups /path/girk_analyser_results/G12_ML/ligand_inter_class/ligand_categories.csv

MANUSCRIPT NUMBERS  every residue-model folder (residue_a*b*) also gets manuscript_numbers.txt:
direct crossings, first stop by subunit and residue (with bootstrap CIs and tests) and the share of
stop time per residue and subunit (see the MANUSCRIPT NUMBERS section of this file). To (re)write only these files
from the events.csv / visits.csv already there, without rerunning the aggregation (this also writes
the departure and last-stop tables in <model folder>/tables/, see DEPARTURE TABLES and LAST-STOP
TABLES below):
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12 /path/girk_analyser_results/G2 --numbers_only
"""

import argparse
import re
from math import comb, exp
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from aggregate_duration_results import run_sort_key
from analysis.site_chain import (OUT_FOLDER, add_analysis_args, analyze_all, default_crowded, default_window,
                                 read_csv_or_empty)

FRAME_DURATION = {"G2": 0.4}                 # ns per frame; everything else 0.075
STAY_COLS = ["run", "event", "residue_id", "residue_pdb", "resname", "ring", "start_frame", "end_frame"]


def subsample(data, stride, min_frames):
    """Keep every stride-th frame (frame % stride == 0), renumber them frame // stride and rebuild the
    stays from the kept frames' contacts (>= min_frames in a row on the same residue)."""
    fr = data["frames"]
    fr = fr[fr["frame"] % stride == 0].copy()
    fr["frame"] = fr["frame"] // stride
    ev = data["events"].copy()
    ev["end_1"] = -(-ev["end_1"] // stride)                      # first kept frame >= end_1
    ev["end_2"] = ev["end_2"] // stride                          # last kept frame <= end_2
    # ions faster than one coarse frame (no two kept frames inside end_1..end_2): keep them, as a coarse
    # trajectory would show them, with a 1-frame transit (end_1 // stride -> +1) and no contact (no visit)
    fast = ev["end_2"] <= ev["end_1"]
    if fast.any():
        orig = data["frames"]
        add = []
        for e in ev[fast].itertuples():
            k = int(data["events"].loc[e.Index, "end_1"]) // stride
            g = orig[(orig["run"] == e.run) & (orig["event"] == e.event)].sort_values("frame")
            if not len(g):
                continue
            fr = fr[~((fr["run"] == e.run) & (fr["event"] == e.event))]
            for i, src in ((0, g.iloc[0]), (1, g.iloc[-1])):
                row = src.copy()
                row["frame"], row["contact"] = k + i, ""
                add.append(row)
            ev.loc[e.Index, ["end_1", "end_2"]] = [k, k + 1]
        if add:
            fr = pd.concat([fr, pd.DataFrame(add)], ignore_index=True)
        print(f"  [stride] {int(fast.sum())} ions faster than one coarse frame kept with a 1-frame transit, no visit")
    # residue details of each contact label, from the original stays
    from analysis.site_chain import site_label
    st0 = data["stays"]
    info = {site_label(r.residue_pdb, r.resname): (r.residue_id, r.residue_pdb, r.resname, r.ring)
            for r in st0.drop_duplicates(["residue_pdb", "resname"]).itertuples()}
    one = {"E": ("GLU", "GLU"), "D": ("ASP", "GLU"), "N": ("ASN", "LOWER"), "Q": ("GLN", "GLU")}
    stays, missing = [], set()
    for (run, event), g in fr.groupby(["run", "event"], sort=False):
        g = g.sort_values("frame")
        c, f = g["contact"].fillna("").astype(str).to_numpy(), g["frame"].to_numpy()
        i = 0
        while i < len(c):
            j = i
            while j + 1 < len(c) and c[j + 1] == c[i] and f[j + 1] == f[j] + 1:
                j += 1
            if c[i] and j - i + 1 >= min_frames:
                if c[i] not in info:
                    missing.add(c[i])
                    rn, ring = one.get(c[i][0], ("UNK", "LOWER"))
                    info[c[i]] = (-1, c[i][1:], rn, ring)
                rid, pdb, rn, ring = info[c[i]]
                stays.append(dict(run=run, event=event, residue_id=rid, residue_pdb=pdb, resname=rn,
                                  ring=ring, start_frame=int(f[i]), end_frame=int(f[j])))
            i = j + 1
    if missing:
        print(f"  [stride] contact labels with no stay at full resolution (residue id unknown): {sorted(missing)}")
    out = dict(data, frames=fr, events=ev, stays=pd.DataFrame(stays, columns=STAY_COLS))
    if data.get("rmsd") is not None:
        r = data["rmsd"]
        r = r[r["frame"] % stride == 0].copy()
        r["frame"] = r["frame"] // stride
        out["rmsd"] = r
    print(f"  [stride {stride}] frames {len(data['frames'])} -> {len(fr)}, stays {len(st0)} -> {len(stays)}"
          f" (>= {min_frames} kept frames)")
    return out


def settings_folders(base):
    return sorted({d.name for run_dir in Path(base).glob("RUN*")
                   for d in (run_dir / OUT_FOLDER).glob("t*_d*") if d.is_dir()})


def load(base, settings):
    out = {"frames": [], "stays": [], "events": []}
    rmsd = []
    for run_dir in sorted(Path(base).glob("RUN*"), key=lambda p: run_sort_key(p.name)):
        d = run_dir / OUT_FOLDER / settings
        for f_csv in d.glob("frames_run*.csv"):
            parts = {k: d / f_csv.name.replace("frames_", f"{k}_") for k in out}
            if not all(p.exists() for p in parts.values()):
                print(f"  [SKIP] {f_csv}: stays / events CSV missing")
                continue
            frames = read_csv_or_empty(parts["frames"], keep_default_na=False)
            events = read_csv_or_empty(parts["events"])
            if not len(frames) or not len(events):
                print(f"  [SKIP] {run_dir.name}: no permeation events")
                continue
            out["frames"].append(frames)
            out["stays"].append(read_csv_or_empty(parts["stays"]))
            out["events"].append(events)
            r_csv = d / f_csv.name.replace("frames_", "rmsd_")
            if r_csv.exists():
                rmsd.append(pd.read_csv(r_csv))
            else:
                print(f"  [NOTE] {r_csv.name} missing: all ions of that run kept (rerun the run to add it)")
    if not out["events"]:
        return None
    data = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    data["rmsd"] = pd.concat(rmsd, ignore_index=True) if rmsd else None
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bases", nargs="+", help="system folders holding RUN*/")
    add_analysis_args(p)
    p.add_argument("--start_frames", help="CSV with columns run,start_frame: equilibration start of those runs")
    p.add_argument("--stride", type=int, default=1,
                   help="keep only every N-th frame (coarser time resolution, see COARSER TIME RESOLUTION)")
    p.add_argument("--stride_min_frames", type=int, default=None,
                   help="with --stride: frames in a row for a stay (default: min_duration / stride, at least 2)")
    p.add_argument("--groups", default=None,
                   help="CSV with a run column ('run'/'Run') and a group column: also analyse each group of runs")
    p.add_argument("--group_col", default="category", help="group column of --groups (default: category)")
    p.add_argument("--group_name", default="by_ligand", help="output subfolder for --groups (default: by_ligand)")
    p.add_argument("--numbers_only", action="store_true",
                   help="only (re)write manuscript_numbers.txt from the existing aggregated output")
    args = p.parse_args()
    if args.numbers_only:
        for base in args.bases:
            numbers_only(Path(base))
        return
    groups = read_groups(args.groups, args.group_col) if args.groups else {}
    starts = None
    if args.start_frames:
        t = pd.read_csv(args.start_frames)
        starts = dict(zip(t["run"].astype(int), t["start_frame"].astype(int)))

    for base in args.bases:
        base = Path(base)
        system = base.name
        dt = FRAME_DURATION.get(system.upper(), 0.075)
        window = default_window(system) if args.window is None else args.window
        crowded = default_crowded(system) if args.crowded is None else args.crowded
        for settings in settings_folders(base):
            data = load(base, settings)
            if data is None:
                continue
            occ_frames, starts_used, tag = int(settings.split("_d")[-1]), starts, settings
            if args.stride > 1:
                # equilibration start from the FULL-resolution RMSD, so the same ions are analysed
                from analysis.site_chain import equilibration
                import tempfile
                eq_full = equilibration(data["rmsd"], dt, Path(tempfile.mkdtemp()),
                                        args.eq_max_slope, args.eq_window_ns, starts) \
                    if data.get("rmsd") is not None else dict(starts or {})
                m = args.stride_min_frames or max(2, int(round(occ_frames / args.stride)))
                print(f"\n{system} {settings}: every {args.stride}th frame ({dt * args.stride:g} ns), stays >= {m} frames")
                data = subsample(data, args.stride, m)
                dt, occ_frames, tag = dt * args.stride, m, f"{settings}_stride{args.stride}"
                if args.window is None:
                    window = 1
                # first kept frame at or after the full-resolution start
                starts_used = {int(r): -(-int(f) // args.stride) for r, f in eq_full.items()} or None
            out = base / f"aggregated_{OUT_FOLDER}" / tag
            out.mkdir(parents=True, exist_ok=True)
            for k in ("frames", "stays", "events"):
                data[k].to_csv(out / f"{k}_all.csv", index=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                analyze_all(data["frames"], data["stays"], data["events"], out,
                            f"{system} ({data['events']['run'].nunique()} runs)", dt, window,
                            models=args.models, max_above=args.max_above, max_below=args.max_below,
                            max_sf=args.max_sf, include_frame0=args.include_frame0, rmsd=data["rmsd"],
                            eq_max_slope=args.eq_max_slope,
                            eq_window_ns=args.eq_window_ns, start_frames=starts_used,
                            include_preequil=args.include_preequil, crowded=crowded,
                            occ_frames=occ_frames)   # occupancy / hand-over hold: as long as a stay
            numbers_for(out, dt, f"{system} {tag}")
            for grp in sorted(set(groups.values())):
                runs = {r for r, k in groups.items() if k == grp}
                sub = {k: (v[v["run"].isin(runs)] if v is not None else None) for k, v in data.items()}
                if not len(sub["events"]):
                    print(f"  [groups] {grp}: none of its runs {sorted(runs)} in {system} {tag}")
                    continue
                g_out = out / args.group_name / safe_name(grp)
                g_out.mkdir(parents=True, exist_ok=True)
                n_runs = sub["events"]["run"].nunique()
                print(f"\n{system} {tag}: group {grp} ({n_runs} runs: "
                      f"{sorted(int(r) for r in sub['events']['run'].unique())}) -> {g_out}")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    analyze_all(sub["frames"], sub["stays"], sub["events"], g_out,
                                f"{system} {grp} ({n_runs} runs)", dt, window,
                                models=args.models, max_above=args.max_above, max_below=args.max_below,
                                max_sf=args.max_sf, include_frame0=args.include_frame0, rmsd=sub["rmsd"],
                                eq_max_slope=args.eq_max_slope,
                                eq_window_ns=args.eq_window_ns, start_frames=starts_used,
                                include_preequil=args.include_preequil, crowded=crowded,
                                occ_frames=occ_frames)
                numbers_for(g_out, dt, f"{system} {tag} group {grp}")
            dt = FRAME_DURATION.get(system.upper(), 0.075)


# ─────────────────────────────────────────────────────────────────────────────
#  MANUSCRIPT NUMBERS  -> <residue model folder>/manuscript_numbers.txt
#  Inputs (written by analyze_all): events.csv (one row per permeating ion; n_visits = stops,
#  0 = direct crossing) and visits.csv (one row per stop; visit = 0 is the ion's first stop;
#  residue_frames = length of the stop).
#   1. direct crossings       events.csv, n_visits == 0, divided by all ions
#   2. first stop by subunit  visits.csv rows with visit == 0; subunit = text after '.' in site
#                             (D173.G1 -> G1); G1 present -> exact one-sided binomial of the G1
#                             count against 1/(number of subunits); chi-square against equal use
#   3. first stop by residue  same rows, by site and by residue type
#   4. time at residues       residue_frames x frame_ns per site / subunit over total stop time
#   95% CI: bootstrap over runs (whole runs resampled 20,000 times, seed 0).
#   First-stop percentages use the ions that stopped (not all ions) as denominator.
# ─────────────────────────────────────────────────────────────────────────────
N_BOOT, SEED = 20000, 0


def subunit(site):            # "D173.G1" -> "G1", "E152.2a" -> "2a"
    return site.split(".")[1]


def residue(site):            # "D173.G1" -> "D173"
    return site.split(".")[0]


def binom_sf(k, n, p):        # P(X >= k), exact
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def chi2_sf(x, df):
    """P(chi2_df >= x). scipy if available, exact closed forms for df 1-3 otherwise."""
    try:
        from scipy.stats import chi2
        return float(chi2.sf(x, df))
    except ImportError:
        from math import erf, erfc, sqrt, pi
        if df == 1:
            return erfc(sqrt(x / 2))
        if df == 2:
            return exp(-x / 2)
        if df == 3:
            return erfc(sqrt(x / 2)) + sqrt(2 * x / pi) * exp(-x / 2)
        return float("nan")


def boot_share(df, mask_col, rng=None):
    """CI of sum(mask)/n, resampling whole runs. A fresh generator (seed SEED) is used for every
    CI, so each value is the same whatever else is computed, and in whatever order."""
    rng = np.random.default_rng(SEED)
    g = df.groupby("run")[mask_col].agg(["sum", "size"])
    k, n = g["sum"].values, g["size"].values
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s = k[idx].sum(1) / n[idx].sum(1)
    return 100 * np.percentile(s, 2.5), 100 * np.percentile(s, 97.5)


def boot_time_share(v, mask_col, rng=None):
    rng = np.random.default_rng(SEED)              # fresh generator per CI, as in boot_share
    g = v.assign(t_sel=v.t * v[mask_col]).groupby("run")[["t_sel", "t"]].sum()
    a, b = g.t_sel.values, g.t.values
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s = a[idx].sum(1) / b[idx].sum(1)
    return 100 * np.percentile(s, 2.5), 100 * np.percentile(s, 97.5)


def numbers_text(model_dir, frame_ns, title=""):
    """Text of manuscript_numbers.txt for one residue-model folder (events.csv + visits.csv)."""
    d = Path(model_dir)
    rng = np.random.default_rng(SEED)
    e = pd.read_csv(d / "events.csv")
    v = pd.read_csv(d / "visits.csv")
    v["t"] = v.residue_frames * frame_ns
    v["sub"] = v.site.map(subunit)
    v["res"] = v.site.map(residue)
    e["direct"] = e.n_visits == 0
    first = v[v.visit == 0].copy()
    n_ion, n_first, n_direct = len(e), len(first), int(e["direct"].sum())
    out = []
    P = out.append
    P("=" * 78)
    P(f"MANUSCRIPT NUMBERS  {title}")
    P(f"folder: {d}")
    P(f"frame = {frame_ns:g} ns; stop = nearest residue within the cutoff for the minimum stay")
    P("CI = 95% bootstrap over runs (20,000 resamples, seed 0)")
    P("=" * 78)
    P(f"runs with ions: {e.run.nunique()}   permeating ions: {n_ion}   stops (visits): {len(v)}")

    P("\n1. DIRECT CROSSINGS (no stop at any residue)   [events.csv: n_visits == 0]")
    lo, hi = boot_share(e, "direct", rng)
    P(f"  {n_direct}/{n_ion} = {100*n_direct/max(n_ion,1):.1f}%  (CI {lo:.0f}-{hi:.0f}%)")
    P(f"  ions with >= 1 stop: {n_first}")

    P("\n2. FIRST STOP BY SUBUNIT, % of ions that stopped   [visits.csv: visit == 0]")
    cnt = first["sub"].value_counts().sort_index()
    for s, c in cnt.items():
        first["m"] = first["sub"] == s
        lo, hi = boot_share(first, "m", rng)
        P(f"  {s:3s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%   (CI {lo:.0f}-{hi:.0f}%)")
    k_sub = len(cnt)
    if "G1" in cnt and k_sub > 1:
        k = int(cnt["G1"])
        P(f"  G1 vs {100/k_sub:.0f}% expected for equal use: exact one-sided binomial "
          f"P(X >= {k} | n={n_first}, p=1/{k_sub}) = {binom_sf(k, n_first, 1/k_sub):.1e}")
    if k_sub > 1:
        exp_ = n_first / k_sub
        chi = float(((cnt - exp_) ** 2 / exp_).sum())
        P(f"  equal use of the {k_sub} subunits: chi2 = {chi:.2f}, df = {k_sub-1}, p = {chi2_sf(chi, k_sub-1):.2g}")

    P("\n3. FIRST STOP BY RESIDUE, % of ions that stopped   [visits.csv: visit == 0]")
    for s, c in first.site.value_counts().items():
        P(f"  {s:9s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%")
    P("  by residue type:")
    for r, c in first.res.value_counts().items():
        P(f"  {r:9s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%")

    P("\n4. TIME AT RESIDUES, share of all stop time   [visits.csv: residue_frames x frame]")
    tot = v.t.sum()
    P(f"  total stop time: {tot:.1f} ns  ({tot/max(n_ion,1):.1f} ns per ion)")
    for s, g in v.groupby("site"):
        v["m"] = v.site == s
        lo, hi = boot_time_share(v, "m", rng)
        P(f"  {s:9s} stops {len(g):4d}  time {g.t.sum():7.1f} ns = {100*g.t.sum()/tot:5.1f}%  "
          f"(CI {lo:.0f}-{hi:.0f}%)  median stop {g.t.median():.2f} ns")
    P("  by subunit:")
    for s, g in v.groupby("sub"):
        v["m"] = v["sub"] == s
        lo, hi = boot_time_share(v, "m", rng)
        P(f"  {s:3s} stops {len(g):4d}  time {g.t.sum():7.1f} ns = {100*g.t.sum()/tot:5.1f}%  (CI {lo:.0f}-{hi:.0f}%)")
    return "\n".join(out) + "\n"


def write_manuscript_numbers(model_dir, frame_ns, title=""):
    """Write manuscript_numbers.txt in a residue-model folder; returns its path (None if inputs missing)."""
    d = Path(model_dir)
    if not ((d / "events.csv").exists() and (d / "visits.csv").exists()):
        return None
    f = d / "manuscript_numbers.txt"
    f.write_text(numbers_text(d, frame_ns, title))
    print(f"  manuscript numbers -> {f}")
    return f


# ─────────────────────────────────────────────────────────────────────────────
#  DEPARTURE TABLES  -> <residue model folder>/tables/
#  Every residue, every destination; written next to manuscript_numbers.txt.
#   departures_next_residue.csv            one row per (from residue, next residue): departures,
#                                          count, % of departures, same / other subunit
#   departures_next_residue_matrix.csv     the same %, from residue (rows) x next residue (columns)
#   departures_newcomer_share.csv          per residue: departures, how many had a newcomer
#   departures_next_residue_by_newcomer.csv  per (from, next): % with a newcomer vs without,
#                                          two-sided Fisher exact p
#  departure = end of a stop (visits.csv row); next residue = next_site (Exit = left the cavity).
#  newcomer = another K+ (permeating or not) that is at the same residue within +-W frames of
#  the departure frame and was not there the frame before; W = ceil(1 ns / frame) (3 frames at
#  0.375 and 0.4 ns). Residue occupants: frames_all.csv 'occupants' plus the stops in visits.csv.
# ─────────────────────────────────────────────────────────────────────────────
def fisher_two_sided(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]."""
    n, r1, c1 = a + b + c + d, a + b, a + c
    den = comb(n, c1)
    def pr(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / den
    p0 = pr(a)
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    return min(1.0, sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-9)))


def _find_frames_all(model_dir):
    for up in (model_dir.parent, model_dir.parent.parent.parent):
        f = up / "frames_all.csv"
        if f.exists():
            return f
    return None


def _newcomer_flags(v, frames_csv, frame_ns):
    """True for each visit whose departure has a newcomer at that residue within +-W frames."""
    import math
    from collections import defaultdict
    w = int(math.ceil(1.0 / frame_ns - 1e-9))
    occ = defaultdict(set)
    if frames_csv is not None:
        f = pd.read_csv(frames_csv, usecols=["run", "frame", "occupants"])
        f = f[f["run"].isin(v["run"].unique())].dropna()
        for r, fr, o in f.itertuples(index=False):
            for tok in str(o).split(";"):
                if ":" in tok:
                    site, ion = tok.rsplit(":", 1)
                    occ[(r, site, fr)].add(int(ion))
    for t in v.itertuples():
        for fr in range(int(t.start), int(t.end) + 1):
            occ[(t.run, t.site, fr)].add(int(t.ion_id))
    flags = []
    for t in v.itertuples():
        found = False
        for fr in range(int(t.end) - w, int(t.end) + w + 1):
            now, prev = occ.get((t.run, t.site, fr), ()), occ.get((t.run, t.site, fr - 1), ())
            if any(i != t.ion_id and i not in prev for i in now):
                found = True
                break
        flags.append(found)
    return flags, w


def write_departure_tables(model_dir, frame_ns):
    d = Path(model_dir)
    v = pd.read_csv(d / "visits.csv")
    v = v[v["next_site"].notna()].copy()
    out = d / "tables"
    out.mkdir(exist_ok=True)
    sub = lambda s: s.split(".")[1] if "." in s else ""
    v["newcomer"], w = _newcomer_flags(v, _find_frames_all(d), frame_ns)
    sites = sorted(v["site"].unique(), key=lambda s: (sub(s) != "G1", sub(s), s))
    dests = sites + ["Exit"]
    rows, nc_rows, by_rows = [], [], []
    for s in sites:
        g = v[v["site"] == s]
        gw, go = g[g["newcomer"]], g[~g["newcomer"]]
        nc_rows.append({"residue": s, "departures": len(g), "with_newcomer": len(gw),
                        "pct_with_newcomer": round(100 * len(gw) / len(g), 2), "window_frames": w,
                        "window_ns": round(w * frame_ns, 3)})
        for t in (x for x in dests if x != s):          # a stop never continues at the same residue
            k = int((g["next_site"] == t).sum())
            rel = "left the cavity" if t == "Exit" else ("same subunit" if sub(t) == sub(s) else "other subunit")
            rows.append({"from_residue": s, "next_residue": t, "relation": rel, "departures": len(g),
                         "count": k, "pct_of_departures": round(100 * k / len(g), 2)})
            kw, ko = int((gw["next_site"] == t).sum()), int((go["next_site"] == t).sum())
            by_rows.append({"from_residue": s, "next_residue": t, "relation": rel,
                            "departures_with_newcomer": len(gw), "count_with_newcomer": kw,
                            "pct_with_newcomer": round(100 * kw / len(gw), 2) if len(gw) else float("nan"),
                            "departures_without_newcomer": len(go), "count_without_newcomer": ko,
                            "pct_without_newcomer": round(100 * ko / len(go), 2) if len(go) else float("nan"),
                            "fisher_p_two_sided": round(fisher_two_sided(kw, len(gw) - kw, ko, len(go) - ko), 4)})
    long = pd.DataFrame(rows)
    long.to_csv(out / "departures_next_residue.csv", index=False)
    long.pivot(index="from_residue", columns="next_residue", values="pct_of_departures") \
        .reindex(index=sites, columns=dests).to_csv(out / "departures_next_residue_matrix.csv")
    pd.DataFrame(nc_rows).to_csv(out / "departures_newcomer_share.csv", index=False)
    pd.DataFrame(by_rows).to_csv(out / "departures_next_residue_by_newcomer.csv", index=False)
    print(f"  departure tables -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  LAST-STOP TABLES  -> <residue model folder>/tables/
#   last_residue_before_exit.csv   per residue: ions whose last stop it was, % of ions that stopped,
#                                  % of all ions, median last stop (ns), median time from leaving it
#                                  to leaving the cavity (ns)
#   last_subunit_before_exit.csv   the same per subunit, with 95% bootstrap CI over runs
#   last_ring_before_exit.csv      the same per ring (GLU = Glu141/Glu152, LOWER = Asp173/Asn184), with CI
#   last_stop_tests.txt            GIRK1 share vs 1/(subunits) (exact binomial) and equal use (chi-square)
#  last stop = the visit with the highest visit number of each ion (its next_site is Exit).
#  Percentages use the ions that stopped at least once; direct crossings are listed separately.
# ─────────────────────────────────────────────────────────────────────────────
def write_last_stop_tables(model_dir, frame_ns):
    d = Path(model_dir)
    e = pd.read_csv(d / "events.csv")
    v = pd.read_csv(d / "visits.csv")
    out = d / "tables"
    out.mkdir(exist_ok=True)
    last = v.sort_values("visit").groupby(["run", "event"]).tail(1).copy()
    last["sub"] = last["site"].str.split(".").str[1]
    last["last_ns"] = last["residue_frames"] * frame_ns
    last["to_exit_ns"] = last["moving_after"] * frame_ns
    n_st, n_all = len(last), len(e)
    sub_key = lambda x: (x != "G1", x)
    rows = []
    for site, g in sorted(last.groupby("site"), key=lambda t: (sub_key(t[0].split(".")[1]), t[0])):
        rows.append({"residue": site, "ions": len(g), "pct_of_ions_that_stopped": round(100 * len(g) / n_st, 2),
                     "pct_of_all_ions": round(100 * len(g) / n_all, 2),
                     "median_last_stop_ns": round(g["last_ns"].median(), 3),
                     "median_time_to_leave_cavity_ns": round(g["to_exit_ns"].median(), 3)})
    rows.append({"residue": "no stop (direct crossing)", "ions": n_all - n_st, "pct_of_ions_that_stopped": float("nan"),
                 "pct_of_all_ions": round(100 * (n_all - n_st) / n_all, 2),
                 "median_last_stop_ns": float("nan"), "median_time_to_leave_cavity_ns": float("nan")})
    pd.DataFrame(rows).to_csv(out / "last_residue_before_exit.csv", index=False)

    def grouped(col, keys):
        rr = []
        for k in keys:
            g = last[last[col] == k]
            last["m"] = last[col] == k
            lo, hi = boot_share(last, "m")
            rr.append({col if col != "sub" else "subunit": k, "ions": len(g),
                       "pct_of_ions_that_stopped": round(100 * len(g) / n_st, 2),
                       "ci95_low": round(lo, 2), "ci95_high": round(hi, 2),
                       "pct_of_all_ions": round(100 * len(g) / n_all, 2)})
        return pd.DataFrame(rr)
    subs = sorted(last["sub"].unique(), key=sub_key)
    grouped("sub", subs).to_csv(out / "last_subunit_before_exit.csv", index=False)
    grouped("ring", sorted(last["ring"].unique())).to_csv(out / "last_ring_before_exit.csv", index=False)

    cnt = last["sub"].value_counts()
    k_sub = len(cnt)
    lines = [f"last stop before leaving the cavity: {n_st} ions that stopped, {n_all} permeating ions"]
    if "G1" in cnt and k_sub > 1:
        k = int(cnt["G1"])
        lines.append(f"G1 {k}/{n_st} = {100*k/n_st:.1f}% vs {100/k_sub:.0f}% for equal use: exact one-sided binomial "
                     f"P(X >= {k} | n={n_st}, p=1/{k_sub}) = {binom_sf(k, n_st, 1/k_sub):.2e}")
    if k_sub > 1:
        ex = n_st / k_sub
        chi = float(((cnt - ex) ** 2 / ex).sum())
        lines.append(f"equal use of the {k_sub} subunits: chi2 = {chi:.2f}, df = {k_sub-1}, p = {chi2_sf(chi, k_sub-1):.2g}")
    (out / "last_stop_tests.txt").write_text("\n".join(lines) + "\n")
    print(f"  last-stop tables -> {out}")


def numbers_for(folder, frame_ns, title):
    """manuscript_numbers.txt in every residue-model subfolder (residue_a*b*...) of folder."""
    for d in sorted(Path(folder).glob("residue_a*b*")):
        if d.is_dir():
            write_manuscript_numbers(d, frame_ns, f"{title}  {d.name}")
            if (d / "visits.csv").exists():
                write_departure_tables(d, frame_ns)
                write_last_stop_tables(d, frame_ns)


def numbers_only(base):
    """--numbers_only: manuscript numbers for every aggregated settings folder (and group) of base."""
    root = base / f"aggregated_{OUT_FOLDER}"
    if not root.is_dir():
        print(f"  [SKIP] {root}: not found (run the aggregation first)")
        return
    dt0 = FRAME_DURATION.get(base.name.upper(), 0.075)
    for tag_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        m = re.search(r"_stride(\d+)$", tag_dir.name)
        dt = dt0 * (int(m.group(1)) if m else 1)
        print(f"\n{base.name} {tag_dir.name}: frame {dt:g} ns")
        numbers_for(tag_dir, dt, f"{base.name} {tag_dir.name}")
        for grp_dir in sorted({m.parent for m in tag_dir.glob("*/*/residue_a*b*")}):  # <group_name>/<group>/
            numbers_for(grp_dir, dt, f"{base.name} {tag_dir.name} group {grp_dir.name}")


def read_groups(path, col):
    """{run number: group} from a CSV with a 'run'/'Run' column (3 or RUN3) and the group column."""
    g = pd.read_csv(path)
    rc = "run" if "run" in g.columns else "Run"
    if rc not in g.columns or col not in g.columns:
        sys.exit(f"--groups {path}: needs columns run/Run and {col} (has {list(g.columns)})")
    out = {}
    for r, k in zip(g[rc], g[col]):
        m = re.search(r"\d+", str(r))
        if m and pd.notna(k) and str(k).strip():
            out[int(m.group())] = str(k).strip()
    print(f"--groups: {len(out)} runs in groups " +
          ", ".join(f"{k} ({sum(v == k for v in out.values())}: {sorted(r for r, v in out.items() if v == k)})"
                    for k in sorted(set(out.values()))))
    return out


def safe_name(group):
    """Folder name of a group (E+D -> E+D; spaces and slashes -> _)."""
    return re.sub(r"[\s/\\]+", "_", group)


if __name__ == "__main__":
    main()


'''
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G2
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_GAT
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_ML
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_E141Q
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_D173N --crowded 3
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_E141Q_4fs
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_D173N_4fs


python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_ML --stride 5
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_GAT --stride 5
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12 --stride 5
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_E141Q_4fs --stride 5
python3 aggregate_site_chain.py /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12_D173N_4fs --stride 5


'''