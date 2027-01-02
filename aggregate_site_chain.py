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

TABLES  every residue-model folder (residue_a*b*) also gets a tables/ folder with one CSV per
quantity, for all residues: direct crossings, first stop by residue / subunit / residue type, stop
time per residue and subunit (with bootstrap CIs and tests), departures and last stops (see the
FIRST-STOP AND STOP-TIME, DEPARTURE and LAST-STOP TABLES sections of this file). To (re)write only
the tables from the events.csv / visits.csv already there, without rerunning the aggregation:
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12 /path/girk_analyser_results/G2 --numbers_only

SITE CHAIN AT ONE CAVITY LOAD  --at_cavity_k N: first stop, transitions and last stop counted only at
N K+ in the cavity (the ion + N-1 others), next to the same numbers over all loads, in
residue_a*b*/tables/at_<N>K/ (from the existing aggregated output; nothing else is rerun):
    python3 aggregate_site_chain.py /path/girk_analyser_results/G2 --at_cavity_k 4
    python3 aggregate_site_chain.py /path/girk_analyser_results/G12 --at_cavity_k 5
This also writes the EXIT PUSH TABLES (is the exiting ion pushed out by another K+?) over all loads in
tables/ and at the load in tables/at_<N>K/ (see the EXIT PUSH TABLES section of this file).

POOLED EXCHANGE COMPARISON  (after the tables are written) GIRK1 Glu141+Asp173 vs Glu152 of both
channels, and Glu152 of one channel vs the other, with two-sided Fisher exact tests; also the direct
exit (no stop in the cavity) of the two channels compared at equal cavity load:
    python3 aggregate_site_chain.py --compare_exchange \
        /path/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 /path/G2/aggregated_site_chain/t3.5_d2/residue_a5b3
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
    p.add_argument("bases", nargs="*", help="system folders holding RUN*/")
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
                   help="only (re)write the tables/ of every residue model from the existing aggregated output")
    p.add_argument("--at_cavity_k", type=int, nargs="+", default=None,
                   help="K+ in the cavity counting the ion (e.g. 4 for G2, 5 for G12): write the first-stop, "
                        "transition and last-stop tables at that load only, in tables/at_<N>K/ "
                        "(see SITE CHAIN AT ONE CAVITY LOAD); with no other option, only these tables are written "
                        "from the existing aggregated output; if <base>/stop_forces_pooled_<base name>/ exists, "
                        "the exit force tables too (see EXIT FORCES)")
    p.add_argument("--compare_exchange", nargs=2, metavar=("MODEL_DIR_A", "MODEL_DIR_B"),
                   help="compare the pooled exchange of two residue-model folders (tables/ already written)")
    p.add_argument("--compare_out", default=None, help="output CSV of --compare_exchange")
    args = p.parse_args()
    if args.compare_exchange:
        compare_exchange(*args.compare_exchange, args.compare_out)
        compare_direct_exit(*args.compare_exchange)
        if not args.bases:
            return
    if not args.bases:
        p.error("give at least one system folder (or --compare_exchange)")
    if args.numbers_only or args.at_cavity_k:
        for base in args.bases:
            if args.numbers_only:
                numbers_only(Path(base))
            if args.at_cavity_k:
                load_tables_only(Path(base), args.at_cavity_k)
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
            numbers_for(out, dt, f"{system} {tag}", hold=occ_frames)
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
                numbers_for(g_out, dt, f"{system} {tag} group {grp}", hold=occ_frames)
            dt = FRAME_DURATION.get(system.upper(), 0.075)


# ─────────────────────────────────────────────────────────────────────────────
#  FIRST-STOP AND STOP-TIME TABLES  -> <residue model folder>/tables/
#  Inputs (written by analyze_all): events.csv (one row per permeating ion; n_visits = stops,
#  0 = direct crossing) and visits.csv (one row per stop; visit = 0 is the ion's first stop;
#  residue_frames = length of the stop).
#   direct_crossings.csv           ions with no stop (n_visits == 0) / all permeating ions, with CI
#   first_stop_by_residue.csv      per residue: ions whose first stop it was, % of ions that stopped
#                                  (with CI), % of all ions
#   first_stop_by_subunit.csv      the same per subunit (subunit = text after '.': D173.G1 -> G1)
#   first_stop_by_residue_type.csv the same per residue type (D173, E141, E152, N184)
#   first_stop_tests.txt           G1 share vs 1/(subunits) (exact one-sided binomial), chi-square
#                                  against equal use of the subunits
#   stop_time_by_residue.csv       per residue: stops, % of all stops, ions with a stop there, stop time
#                                  (residue_frames x frame), % of all stop time (with CI), median and
#                                  mean stop (ns); last row = all residues
#   stop_time_by_subunit.csv       the same per subunit; last row = all subunits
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


def _sub_order(x):
    return (x != "G1", x)


def _site_order(site):
    return (_sub_order(subunit(site)), site)


def write_first_stop_tables(model_dir, frame_ns):
    """FIRST-STOP AND STOP-TIME TABLES (see the section header above) in <model folder>/tables/."""
    d = Path(model_dir)
    if not ((d / "events.csv").exists() and (d / "visits.csv").exists()):
        return None
    e = pd.read_csv(d / "events.csv")
    v = pd.read_csv(d / "visits.csv")
    out = d / "tables"
    out.mkdir(exist_ok=True)
    v["t"] = v.residue_frames * frame_ns
    v["sub"] = v.site.map(subunit)
    v["res"] = v.site.map(residue)
    e["direct"] = e.n_visits == 0
    first = v[v.visit == 0].copy()
    n_ion, n_st, n_dir = len(e), len(first), int(e["direct"].sum())
    r2 = lambda x: round(float(x), 2)

    lo, hi = boot_share(e, "direct")
    pd.DataFrame([{"runs_with_ions": e.run.nunique(), "permeating_ions": n_ion,
                   "direct_crossings": n_dir, "pct_direct": r2(100 * n_dir / max(n_ion, 1)),
                   "ci95_low": r2(lo), "ci95_high": r2(hi), "ions_that_stopped": n_st,
                   "frame_ns": frame_ns}]).to_csv(out / "direct_crossings.csv", index=False)

    def first_rows(col, keys, name):
        rows = []
        for k in keys:
            first["m"] = first[col] == k
            c = int(first["m"].sum())
            lo, hi = boot_share(first, "m")
            rows.append({name: k, "ions": c, "pct_of_ions_that_stopped": r2(100 * c / n_st),
                         "ci95_low": r2(lo), "ci95_high": r2(hi),
                         "pct_of_all_ions": r2(100 * c / n_ion)})
        return pd.DataFrame(rows)
    first_rows("site", sorted(v.site.unique(), key=_site_order), "residue") \
        .to_csv(out / "first_stop_by_residue.csv", index=False)
    subs = sorted(v["sub"].unique(), key=_sub_order)
    first_rows("sub", subs, "subunit").to_csv(out / "first_stop_by_subunit.csv", index=False)
    first_rows("res", sorted(v.res.unique()), "residue_type") \
        .to_csv(out / "first_stop_by_residue_type.csv", index=False)

    cnt = first["sub"].value_counts().reindex(subs, fill_value=0)
    k_sub = len(cnt)
    lines = [f"first stop: {n_st} ions that stopped, {n_ion} permeating ions"]
    if "G1" in cnt and k_sub > 1:
        k = int(cnt["G1"])
        lines.append(f"G1 {k}/{n_st} = {100*k/n_st:.1f}% vs {100/k_sub:.0f}% for equal use: exact one-sided binomial "
                     f"P(X >= {k} | n={n_st}, p=1/{k_sub}) = {binom_sf(k, n_st, 1/k_sub):.2e}")
    if k_sub > 1:
        ex = n_st / k_sub
        chi = float(((cnt - ex) ** 2 / ex).sum())
        lines.append(f"equal use of the {k_sub} subunits: chi2 = {chi:.2f}, df = {k_sub-1}, p = {chi2_sf(chi, k_sub-1):.2g}")
    (out / "first_stop_tests.txt").write_text("\n".join(lines) + "\n")

    tot, n_stops = v.t.sum(), len(v)

    def time_rows(col, keys, name, per_stop):
        rows = []
        for k in keys:
            g = v[v[col] == k]
            v["m"] = v[col] == k
            lo, hi = boot_time_share(v, "m")
            r = {name: k, "stops": len(g), "pct_of_all_stops": r2(100 * len(g) / n_stops),
                 "ions_with_a_stop": int(g[["run", "event"]].drop_duplicates().shape[0]),
                 "stop_time_ns": r2(g.t.sum()), "pct_of_stop_time": r2(100 * g.t.sum() / tot),
                 "ci95_low": r2(lo), "ci95_high": r2(hi)}
            if per_stop:
                r.update({"median_stop_ns": round(g.t.median(), 3), "mean_stop_ns": round(g.t.mean(), 3)})
            rows.append(r)
        return rows
    res_rows = time_rows("site", sorted(v.site.unique(), key=_site_order), "residue", True)
    sub_rows = time_rows("sub", subs, "subunit", False)
    total = {"stops": n_stops, "pct_of_all_stops": 100.0,
             "ions_with_a_stop": n_st, "stop_time_ns": r2(tot), "pct_of_stop_time": 100.0}
    pd.DataFrame(res_rows + [dict(residue="all residues", **total,
                                  median_stop_ns=round(v.t.median(), 3), mean_stop_ns=round(v.t.mean(), 3))]) \
        .to_csv(out / "stop_time_by_residue.csv", index=False)
    pd.DataFrame(sub_rows + [dict(subunit="all subunits", **total)]) \
        .to_csv(out / "stop_time_by_subunit.csv", index=False)
    print(f"  first-stop and stop-time tables -> {out}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  DEPARTURE TABLES  -> <residue model folder>/tables/
#  Every residue, every destination.
#   departures_next_residue.csv            one row per (from residue, next residue): departures,
#                                          count, % of departures, same / other subunit
#   departures_next_residue_matrix.csv     the same %, from residue (rows) x next residue (columns)
#   departures_by_destination_type.csv     per residue: % of departures to the other residue of the
#                                          same subunit, to the Glu ring of another subunit, to the
#                                          lower ring (Asp173/Asn184) of another subunit, and out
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
    glu = lambda x: x[:1] in ("E", "Q")                     # Glu141 / Glu152 (Q: E->Q mutant)
    kind = lambda r: ("left the cavity" if r.next_residue == "Exit" else "same subunit" if r.relation == "same subunit"
                      else "Glu ring, other subunit" if glu(r.next_residue) else "lower ring, other subunit")
    long["destination_type"] = [kind(r) for r in long.itertuples()]
    types = ["same subunit", "Glu ring, other subunit", "lower ring, other subunit", "left the cavity"]
    dt_rows = []
    for s in sites:
        g = long[long["from_residue"] == s]
        n = int(g["departures"].iloc[0])
        row = {"from_residue": s, "departures": n}
        for t in types:
            k = int(g.loc[g["destination_type"] == t, "count"].sum())
            row[f"count_{t}"], row[f"pct_{t}"] = k, round(100 * k / n, 2)
        dt_rows.append(row)
    pd.DataFrame(dt_rows).rename(columns=lambda c: c.replace(", ", "_").replace(" ", "_")) \
        .to_csv(out / "departures_by_destination_type.csv", index=False)
    long.pivot(index="from_residue", columns="next_residue", values="pct_of_departures") \
        .reindex(index=sites, columns=dests).to_csv(out / "departures_next_residue_matrix.csv")
    pd.DataFrame(nc_rows).to_csv(out / "departures_newcomer_share.csv", index=False)
    pd.DataFrame(by_rows).to_csv(out / "departures_next_residue_by_newcomer.csv", index=False)
    print(f"  departure tables -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  EXCHANGE TABLES  -> <residue model folder>/tables/
#   handover_exchange_arrivals.csv        one row per arrival (= stop) of a permeating ion: the resident
#                                         K+ found there (if any), lag (ns), where the resident went
#   handover_exchange_by_residue.csv      per residue: arrivals, arrivals that found another K+ there
#                                         (resident), exchanges (the resident left within +-1 ns of the
#                                         arrival), resident left > 1 ns before / > 1 ns after / still
#                                         there, median lag (ns)
#   handover_exchange_destinations.csv    per residue: where the K+ displaced in an exchange went next
#                                         (residue, SF, out of the cavity, free in cavity)
#  Same rule as the stops (analysis.site_chain.handover_table_stays, hold = the stay length in frames,
#  2 at 0.375 / 0.4 ns): resident = another K+ (permeating or not, frames_all occupants) at the residue
#  in >= hold frames of the arriving ion's trip there (from its previous stop, or from leaving the SF,
#  to its arrival; all trip frames if the trip is shorter), the one seen there last if several; it
#  leaves at the first of >= hold frames in a row away from the residue (a 1-frame wobble is not a
#  departure); lag = leave frame - arrival frame (< 0: it left before the arrival); where it went = the
#  first place it then stays >= hold frames (residue, SF, out of the cavity). Exchange: |lag| <= 1 ns.
# ─────────────────────────────────────────────────────────────────────────────
EXCHANGE_NS = 1.0


def stay_frames(folder):
    """Stay length (frames) of an aggregated settings folder: t<c>_d<N> -> N; t<c>_d<N>_stride<S> ->
    max(2, round(N / S)) (the aggregator's default for --stride)."""
    for part in reversed(Path(folder).parts):
        m = re.search(r"_d(\d+)(?:_stride(\d+))?$", part)
        if m:
            n = int(m.group(1))
            return max(2, int(round(n / int(m.group(2))))) if m.group(2) else n
    return 2


def write_exchange_tables(model_dir, frame_ns, hold=None):
    from analysis.site_chain import handover_table_stays
    d = Path(model_dir)
    hold = stay_frames(d) if hold is None else int(hold)
    fa = _find_frames_all(d)
    if fa is None or not (d / "events.csv").exists():
        print(f"  [SKIP] exchange tables: frames_all.csv / events.csv not found for {d}")
        return
    v, e = pd.read_csv(d / "visits.csv"), pd.read_csv(d / "events.csv")
    frames = pd.read_csv(fa, keep_default_na=False)
    frames = frames[frames["run"].isin(e["run"].unique())]
    h = handover_table_stays(e, frames, v, 5, frame_ns, hold=hold)
    if not len(h):
        print(f"  [SKIP] exchange tables: no occupant identities in {fa}")
        return
    out = d / "tables"
    out.mkdir(exist_ok=True)
    h[["run", "event", "visit", "site", "resident", "resident_frames", "leave_lag_ns", "resident_went",
       "resident_went_to"]].assign(stay_frames=hold, frame_ns=frame_ns) \
        .to_csv(out / "handover_exchange_arrivals.csv", index=False)
    sub = lambda s: s.split(".")[1] if "." in s else ""
    sites = sorted(h["site"].unique(), key=lambda s: (sub(s) != "G1", sub(s), not s.startswith("E"), s))
    pct = lambda a, b: round(100 * a / b, 2) if b else float("nan")
    rows, dest_rows = [], []
    for s in sites:
        g = h[h["site"] == s]
        r = g[g["resident"].notna()]
        lag = r["leave_lag_ns"]
        ex = r[lag.abs() <= EXCHANGE_NS]
        n_before, n_after = int((lag < -EXCHANGE_NS).sum()), int((lag > EXCHANGE_NS).sum())
        n_still = int(lag.isna().sum())
        rows.append({"residue": s, "arrivals": len(g),
                     "arrivals_with_resident": len(r), "pct_arrivals_with_resident": pct(len(r), len(g)),
                     "exchanges": len(ex), "pct_exchange_of_arrivals_with_resident": pct(len(ex), len(r)),
                     "pct_exchange_of_all_arrivals": pct(len(ex), len(g)),
                     "resident_left_before": n_before, "pct_left_before": pct(n_before, len(r)),
                     "resident_left_after": n_after, "pct_left_after": pct(n_after, len(r)),
                     "resident_still_there": n_still, "pct_still_there": pct(n_still, len(r)),
                     "median_lag_ns": round(float(lag.median()), 3) if lag.notna().any() else float("nan"),
                     "exchange_window_ns": EXCHANGE_NS, "stay_frames": hold, "frame_ns": frame_ns})
        went = ex["resident_went_to"].fillna("").astype(str)
        went = went.where(went != "", ex["resident_went"].fillna("").astype(str))
        vc = went.value_counts()
        for t, k in sorted(vc.items(), key=lambda x: (-x[1], x[0])):      # ties by name: same order anywhere
            rel = (t if t in ("SF", "out of the cavity", "free in cavity", "still there")
                   else ("same subunit" if sub(t) == sub(s) else "other subunit"))
            dest_rows.append({"residue": s, "exchanges": len(ex), "displaced_ion_went_to": t, "relation": rel,
                              "count": int(k), "pct_of_exchanges": pct(int(k), len(ex))})
    pd.DataFrame(rows).to_csv(out / "handover_exchange_by_residue.csv", index=False)
    pd.DataFrame(dest_rows, columns=["residue", "exchanges", "displaced_ion_went_to", "relation", "count",
                                     "pct_of_exchanges"]).to_csv(out / "handover_exchange_destinations.csv",
                                                                 index=False)
    write_exchange_pooled(h, out, hold, frame_ns)
    print(f"  exchange tables -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  POOLED EXCHANGE  (same rule and counts as handover_exchange_by_residue.csv, summed over residues)
#   handover_exchange_pooled.csv                per channel: the GIRK1 residues together
#                                               ("GIRK1 Glu141+Asp173") and each residue of the other
#                                               subunits together over subunits ("Glu152", "Asn184")
#   handover_exchange_pooled_comparison_<A>_vs_<B>.csv   (--compare_exchange A B) pooled groups of two
#                                               channels compared, with a two-sided Fisher exact test per
#                                               quantity (exchange / left before / left after, % of
#                                               arrivals with a resident; resident present, % of arrivals)
# ─────────────────────────────────────────────────────────────────────────────
RES_NAME = {"E": "Glu", "D": "Asp", "N": "Asn", "Q": "Gln"}


def exchange_group(site):
    """'E141.G1' / 'D173.G1' -> 'GIRK1 Glu141+Asp173' (every GIRK1 residue together: the relay);
    'E152.2a' -> 'Glu152' (one residue over all subunits)."""
    res, _, sub = site.partition(".")
    if sub == "G1":
        return "GIRK1 Glu141+Asp173"
    return RES_NAME.get(res[:1], res[:1]) + res[1:]


def exchange_counts(g):
    """Counts of the exchange table for the arrivals in g (rows of handover_exchange_arrivals.csv)."""
    r = g[g["resident"].notna()]
    lag = r["leave_lag_ns"]
    return {"arrivals": len(g), "arrivals_with_resident": len(r),
            "exchanges": int((lag.abs() <= EXCHANGE_NS).sum()),
            "resident_left_before": int((lag < -EXCHANGE_NS).sum()),
            "resident_left_after": int((lag > EXCHANGE_NS).sum()),
            "resident_still_there": int(lag.isna().sum()),
            "median_lag_ns": round(float(lag.median()), 3) if lag.notna().any() else float("nan")}


def write_exchange_pooled(h, out, hold, frame_ns):
    pct = lambda a, b: round(100 * a / b, 2) if b else float("nan")
    h = h.assign(group=h["site"].map(exchange_group))
    order = lambda x: (not x.startswith("GIRK1"), x)
    rows = []
    for grp in sorted(h["group"].unique(), key=order):
        g = h[h["group"] == grp]
        c = exchange_counts(g)
        n = c["arrivals_with_resident"]
        rows.append({"group": grp, "residues": ";".join(sorted(g["site"].unique())), **c,
                     "pct_arrivals_with_resident": pct(n, c["arrivals"]),
                     "pct_exchange_of_arrivals_with_resident": pct(c["exchanges"], n),
                     "pct_left_before": pct(c["resident_left_before"], n),
                     "pct_left_after": pct(c["resident_left_after"], n),
                     "pct_still_there": pct(c["resident_still_there"], n),
                     "exchange_window_ns": EXCHANGE_NS, "stay_frames": hold, "frame_ns": frame_ns})
    pd.DataFrame(rows).to_csv(out / "handover_exchange_pooled.csv", index=False)


def channel_name(model_dir):
    """System folder name of a residue-model folder (<base>/aggregated_.../<settings>/residue_...)."""
    for q in Path(model_dir).resolve().parents:
        if q.name.startswith("aggregated_"):
            return q.parent.name
    return Path(model_dir).resolve().parent.name


def compare_exchange(dir_a, dir_b, out_file=None):
    """--compare_exchange: pooled groups of channel A vs channel B (and within A), Fisher exact tests."""
    A, B = Path(dir_a), Path(dir_b)
    na, nb = channel_name(A), channel_name(B)
    ha = pd.read_csv(A / "tables" / "handover_exchange_arrivals.csv")
    hb = pd.read_csv(B / "tables" / "handover_exchange_arrivals.csv")
    groups = {}
    for name, h in ((na, ha), (nb, hb)):
        for grp, g in h.groupby(h["site"].map(exchange_group)):
            groups[(name, grp)] = exchange_counts(g)
    girk1 = [k for k in groups if k[1].startswith("GIRK1")]
    pairs = [(k1, k2) for k1 in girk1 for k2 in groups if k2 != k1 and k2[1] == "Glu152"]   # GIRK1 vs every Glu152
    pairs += [((na, "Glu152"), (nb, "Glu152"))] if (na, "Glu152") in groups and (nb, "Glu152") in groups else []
    quantities = [("exchange (left within 1 ns)", "exchanges", "arrivals_with_resident"),
                  ("resident left > 1 ns before the arrival", "resident_left_before", "arrivals_with_resident"),
                  ("resident left > 1 ns after the arrival", "resident_left_after", "arrivals_with_resident"),
                  ("resident present at the arrival", "arrivals_with_resident", "arrivals")]
    rows = []
    for k1, k2 in pairs:
        c1, c2 = groups[k1], groups[k2]
        for label, num, den in quantities:
            a, n1, c, n2 = c1[num], c1[den], c2[num], c2[den]
            b, d = n1 - a, n2 - c
            odds = (a * d / (b * c)) if b * c else float("inf")
            rows.append({"group_1": f"{k1[0]} {k1[1]}", "group_2": f"{k2[0]} {k2[1]}", "quantity": label,
                         "count_1": a, "n_1": n1, "pct_1": round(100 * a / n1, 2) if n1 else float("nan"),
                         "count_2": c, "n_2": n2, "pct_2": round(100 * c / n2, 2) if n2 else float("nan"),
                         "odds_ratio": round(odds, 3), "fisher_p_two_sided": float(f"{fisher_two_sided(a, b, c, d):.3g}")})
    out = Path(out_file) if out_file else A / "tables" / f"handover_exchange_pooled_comparison_{na}_vs_{nb}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  pooled exchange comparison -> {out}")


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


# ─────────────────────────────────────────────────────────────────────────────
#  DIRECT EXIT BY CAVITY LOAD  -> <residue model folder>/tables/
#   direct_exit_by_cavity_load.csv   per number of other K+ in the cavity when the ion left the SF
#                                    (events.csv sf_count: other K+ in the cavity above + below the ion,
#                                    SF ions not counted; top bin 5+): permeating ions, direct exits
#                                    (no stop in the cavity, n_visits == 0), % with Wilson 95% CI, median
#                                    time from leaving the SF to leaving the cavity of the direct exits and
#                                    of the ions that stopped (ns)
#   direct_exit_trend_test.txt       Cochran-Armitage test for a trend of direct exit with the load
#   direct_exit_by_cavity_load_comparison_<A>_vs_<B>.csv  (--compare_exchange A B) channel A vs B at
#                                    every load present in both, and overall: two-sided Fisher exact test
# ─────────────────────────────────────────────────────────────────────────────
def wilson_ci(k, n, z=1.959964):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def load_label(k, top=5):
    return f"{k}" if k < top else f"{top}+"


def direct_exit_counts(e, top=5):
    """{load label: (ions, direct exits, rows)} from events.csv, loads in order."""
    e = e.assign(load=e["sf_count"].clip(upper=top).astype(int), direct=e["n_visits"] == 0)
    return {load_label(k, top): g for k, g in sorted(e.groupby("load"), key=lambda t: t[0])}


def cochran_armitage(x, k, n):
    """Two-sided Cochran-Armitage trend test (scores x, k successes of n per group): (z, p)."""
    x, k, n = map(np.asarray, (x, k, n))
    N, K = n.sum(), k.sum()
    pbar = K / N
    t = (x * (k - n * pbar)).sum()
    var = pbar * (1 - pbar) * ((n * x * x).sum() - (n * x).sum() ** 2 / N)
    if var <= 0:
        return float("nan"), float("nan")
    z = t / np.sqrt(var)
    return float(z), chi2_sf(z * z, 1)


def write_direct_exit_tables(model_dir, frame_ns):
    d = Path(model_dir)
    e = pd.read_csv(d / "events.csv")
    if "sf_count" not in e.columns or "n_visits" not in e.columns:
        print(f"  [SKIP] direct-exit tables: sf_count / n_visits not in {d / 'events.csv'}")
        return
    out = d / "tables"
    out.mkdir(exist_ok=True)
    groups = direct_exit_counts(e)
    rows = []
    for lab, g in groups.items():
        n, k = len(g), int(g["direct"].sum())
        lo, hi = wilson_ci(k, n)
        t = (g["end_2"] - g["end_1"]) * frame_ns
        rows.append({"other_K_in_cavity": lab, "ions": n, "pct_of_ions": round(100 * n / len(e), 2),
                     "direct_exits": k, "pct_direct": round(100 * k / n, 2),
                     "ci95_low": round(lo, 2), "ci95_high": round(hi, 2),
                     "median_time_to_leave_cavity_direct_ns": round(float(t[g["direct"]].median()), 3) if k else float("nan"),
                     "median_time_to_leave_cavity_stopped_ns": round(float(t[~g["direct"]].median()), 3) if k < n else float("nan"),
                     "frame_ns": frame_ns})
    n_all, k_all = len(e), int((e["n_visits"] == 0).sum())
    lo, hi = wilson_ci(k_all, n_all)
    t = (e["end_2"] - e["end_1"]) * frame_ns
    dmask = e["n_visits"] == 0
    rows.append({"other_K_in_cavity": "all", "ions": n_all, "pct_of_ions": 100.0, "direct_exits": k_all,
                 "pct_direct": round(100 * k_all / n_all, 2), "ci95_low": round(lo, 2), "ci95_high": round(hi, 2),
                 "median_time_to_leave_cavity_direct_ns": round(float(t[dmask].median()), 3),
                 "median_time_to_leave_cavity_stopped_ns": round(float(t[~dmask].median()), 3), "frame_ns": frame_ns})
    pd.DataFrame(rows).to_csv(out / "direct_exit_by_cavity_load.csv", index=False)
    x = [int(l.rstrip("+")) for l in groups]
    kk = [int(g["direct"].sum()) for g in groups.values()]
    nn = [len(g) for g in groups.values()]
    z, pt = cochran_armitage(x, kk, nn)
    (out / "direct_exit_trend_test.txt").write_text(
        f"direct exit (no stop in the cavity) vs other K+ in the cavity when the ion left the SF: "
        f"{n_all} permeating ions, {k_all} direct exits\n"
        + "".join(f"  {l} other K+: {k}/{n}\n" for l, k, n in zip(groups, kk, nn))
        + f"Cochran-Armitage trend test (scores = number of other K+, top bin 5): z = {z:.2f}, "
          f"two-sided p = {pt:.2g}\n")
    print(f"  direct-exit tables -> {out}")


def compare_direct_exit(dir_a, dir_b, out_file=None):
    """Direct exit of channel A vs B at every load present in both, and overall (Fisher exact)."""
    A, B = Path(dir_a), Path(dir_b)
    na, nb = channel_name(A), channel_name(B)
    ga = direct_exit_counts(pd.read_csv(A / "events.csv"))
    gb = direct_exit_counts(pd.read_csv(B / "events.csv"))
    ea, eb = pd.read_csv(A / "events.csv"), pd.read_csv(B / "events.csv")
    pairs = [(l, ga[l], gb[l]) for l in ga if l in gb]
    pairs.append(("all", ea.assign(direct=ea["n_visits"] == 0), eb.assign(direct=eb["n_visits"] == 0)))
    rows = []
    for lab, g1, g2 in pairs:
        a, n1, c, n2 = int(g1["direct"].sum()), len(g1), int(g2["direct"].sum()), len(g2)
        b, dd = n1 - a, n2 - c
        odds = (a * dd / (b * c)) if b * c else float("inf")
        rows.append({"other_K_in_cavity": lab, f"direct_{na}": a, f"ions_{na}": n1,
                     f"pct_direct_{na}": round(100 * a / n1, 2) if n1 else float("nan"),
                     f"direct_{nb}": c, f"ions_{nb}": n2, f"pct_direct_{nb}": round(100 * c / n2, 2) if n2 else float("nan"),
                     "odds_ratio": round(odds, 3), "fisher_p_two_sided": float(f"{fisher_two_sided(a, b, c, dd):.3g}")})
    out = Path(out_file) if out_file else A / "tables" / f"direct_exit_by_cavity_load_comparison_{na}_vs_{nb}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  direct-exit comparison -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  SITE CHAIN AT ONE CAVITY LOAD  -> <residue model folder>/tables/at_<N>K/   (--at_cavity_k N)
#   N = K+ in the cavity counting the ion itself (N - 1 other K+): every step is classed by the load
#   at its own moment, the same counts as in the other tables:
#     first stop       ions entering the cavity (leaving the SF) with N - 1 other K+ (events.csv sf_count)
#     transitions      departures from a residue with N - 1 other K+ when leaving (visits.csv above + below)
#     last stop        exits at that load: the departure from the last stop to the exit with N - 1 other K+,
#                      plus the direct crossings that entered with N - 1 other K+
#   first_stop_by_residue.csv / first_stop_by_residue_type.csv   ions, % of the ions entering at N that
#                      stopped, % of all ions entering at N; the same over all loads for comparison
#   departures_next_residue.csv     from residue x next residue (or Exit): departures, count, % at N and
#                      over all loads;  departures_next_residue_matrix.csv  the % at N as a matrix
#   departures_by_residue_type.csv  the same from residue type to residue type (or Exit)
#   last_residue_before_exit.csv / last_residue_type_before_exit.csv   exits at N by last stop (or
#                      direct crossing), % of the exits at N; the same over all exits for comparison
#   handover_exchange_pooled.csv       hand-over (exchange) at the load vs all loads, same rule and groups
#                      as handover_exchange_pooled.csv (needs tables/handover_exchange_arrivals.csv); an arrival
#                      is classed by the load of the step that brought the ion there (leaving the SF / the
#                      previous stop)
#   handover_exchange_destinations.csv where the displaced K+ went, per arrival residue, at the load and all loads
#   first_stop_by_subunit.csv / last_subunit_before_exit.csv   the same by subunit, at the load vs the other
#                      loads;  subunit_tests.txt   GIRK1 vs equal use, equal use, load vs other loads
#   load_vs_other_loads_tests.csv / .txt   every share above (direct crossing, first stop, departures, the
#                      D173<->E141 shuttle, last stop, hand-over, where the displaced K+ went) at the load vs the
#                      OTHER loads: two-sided Fisher exact p, odds ratio, Holm-adjusted p over all rows
#   summary.txt        the counts
# ─────────────────────────────────────────────────────────────────────────────
def write_load_tables(model_dir, frame_ns, total_k):
    d = Path(model_dir)
    e = pd.read_csv(d / "events.csv")
    v = pd.read_csv(d / "visits.csv")
    k = int(total_k) - 1
    out = d / "tables" / f"at_{int(total_k)}K"
    out.mkdir(parents=True, exist_ok=True)
    r2 = lambda x: round(float(x), 2)
    pct = lambda a, b: r2(100 * a / b) if b else float("nan")
    v["res"] = v.site.map(residue)
    v["others"] = v["above"] + v["below"]
    sites = sorted(v.site.unique(), key=_site_order)
    types = sorted(v.res.unique())
    e_at = e[e["sf_count"] == k]
    first = v[v.visit == 0]
    first_at = first.merge(e_at[["run", "event"]], on=["run", "event"])

    def share(rows_at, rows_all, col, keys, name, n_at, n_all, label_at, label_all, extra=None):
        rr = []
        for key in keys:
            a, b = int((rows_at[col] == key).sum()), int((rows_all[col] == key).sum())
            rr.append({name: key, f"{label_at}": a, f"pct_{label_at}": pct(a, n_at), f"{label_all}": b,
                       f"pct_{label_all}": pct(b, n_all)})
        if extra:
            rr.append(extra)
        return pd.DataFrame(rr)

    # first stop: % of the ions that stopped, among the ions entering at N / all ions
    n_at, n_all = len(first_at), len(first)
    for col, keys, name, fn in (("site", sites, "residue", "first_stop_by_residue.csv"),
                                ("res", types, "residue_type", "first_stop_by_residue_type.csv")):
        t = share(first_at, first, col, keys, name, n_at, n_all, f"ions_entering_with_{k}_other_K", "ions_all_loads")
        t = t.rename(columns={f"pct_ions_entering_with_{k}_other_K": "pct_of_ions_that_stopped_at_load",
                              "pct_ions_all_loads": "pct_of_ions_that_stopped_all_loads"})
        dir_at, dir_all = int((e_at.n_visits == 0).sum()), int((e.n_visits == 0).sum())
        t = pd.concat([t, pd.DataFrame([{name: "no stop (direct crossing)", f"ions_entering_with_{k}_other_K": dir_at,
                                         "ions_all_loads": dir_all}])], ignore_index=True)
        t["pct_of_all_ions_at_load"] = [pct(x, len(e_at)) for x in t[f"ions_entering_with_{k}_other_K"]]
        t["pct_of_all_ions_all_loads"] = [pct(x, len(e)) for x in t["ions_all_loads"]]
        t.to_csv(out / fn, index=False)

    # transitions: departures from each residue with N - 1 other K+ when leaving
    dep = v[v["next_site"].notna()].copy()
    dep["next_res"] = dep.next_site.map(lambda x: "Exit" if x == "Exit" else residue(x))
    dep_at = dep[dep["others"] == k]
    rows = []
    for s in sites:
        ga, gl = dep_at[dep_at.site == s], dep[dep.site == s]
        for t in [x for x in sites if x != s] + ["Exit"]:
            a, b = int((ga.next_site == t).sum()), int((gl.next_site == t).sum())
            rows.append({"from_residue": s, "next_residue": t, "departures_at_load": len(ga), "count_at_load": a,
                         "pct_at_load": pct(a, len(ga)), "departures_all_loads": len(gl), "count_all_loads": b,
                         "pct_all_loads": pct(b, len(gl))})
    long = pd.DataFrame(rows)
    long.to_csv(out / "departures_next_residue.csv", index=False)
    long.pivot(index="from_residue", columns="next_residue", values="pct_at_load") \
        .reindex(index=sites, columns=sites + ["Exit"]).to_csv(out / "departures_next_residue_matrix.csv")
    rows = []
    for s in types:
        ga, gl = dep_at[dep_at.res == s], dep[dep.res == s]
        for t in types + ["Exit"]:
            a, b = int((ga.next_res == t).sum()), int((gl.next_res == t).sum())
            rows.append({"from_residue_type": s, "next_residue_type": t, "departures_at_load": len(ga), "count_at_load": a,
                         "pct_at_load": pct(a, len(ga)), "departures_all_loads": len(gl), "count_all_loads": b,
                         "pct_all_loads": pct(b, len(gl))})
    pd.DataFrame(rows).to_csv(out / "departures_by_residue_type.csv", index=False)

    # last stop: exits at the load (last stop -> Exit with N - 1 other K+, plus direct crossings entering at N)
    last = v.sort_values("visit").groupby(["run", "event"]).tail(1)
    last = last[last.next_site == "Exit"]
    last_at = last[last["others"] == k]
    d_at, d_all = int((e_at.n_visits == 0).sum()), int((e.n_visits == 0).sum())
    x_at, x_all = len(last_at) + d_at, len(e)
    for col, keys, name, fn in (("site", sites, "residue", "last_residue_before_exit.csv"),
                                ("res", types, "residue_type", "last_residue_type_before_exit.csv")):
        t = share(last_at, last, col, keys, name, x_at, x_all, "exits_at_load", "exits_all_loads",
                  extra={name: "no stop (direct crossing)", "exits_at_load": d_at, "pct_exits_at_load": pct(d_at, x_at),
                         "exits_all_loads": d_all, "pct_exits_all_loads": pct(d_all, x_all)})
        t.to_csv(out / fn, index=False)

    # hand-over: arrivals classed by the load of the step that brought the ion there (leaving the SF for the
    # first stop, leaving the previous stop otherwise); same exchange rule and counts as handover_exchange_*
    ha = d / "tables" / "handover_exchange_arrivals.csv"
    h = ex = None
    if ha.exists():
        h = pd.read_csv(ha)
        prev = v[["run", "event", "visit", "others"]].assign(visit=v["visit"] + 1)
        h = h.merge(prev, on=["run", "event", "visit"], how="left").merge(e[["run", "event", "sf_count"]],
                                                                            on=["run", "event"], how="left")
        h["load_in"] = h["others"].where(h["visit"] > 0, h["sf_count"])
        h["group"] = h["site"].map(exchange_group)
        rows = []
        for grp in sorted(h["group"].unique(), key=lambda x: (not x.startswith("GIRK1"), x)):
            for lab, g in (("at_load", h[(h["group"] == grp) & (h["load_in"] == k)]), ("all_loads", h[h["group"] == grp])):
                c = exchange_counts(g)
                n = c["arrivals_with_resident"]
                rows.append({"group": grp, "loads": lab, **c, "pct_arrivals_with_resident": pct(n, c["arrivals"]),
                             "pct_exchange_of_arrivals_with_resident": pct(c["exchanges"], n),
                             "pct_exchange_of_all_arrivals": pct(c["exchanges"], c["arrivals"]),
                             "pct_left_before": pct(c["resident_left_before"], n),
                             "pct_left_after": pct(c["resident_left_after"], n)})
        pd.DataFrame(rows).to_csv(out / "handover_exchange_pooled.csv", index=False)
        ex = h[h["resident"].notna() & (h["leave_lag_ns"].abs() <= EXCHANGE_NS)].copy()
        went = ex["resident_went_to"].fillna("").astype(str)
        ex["went"] = went.where(went != "", ex["resident_went"].fillna("").astype(str))
        rows = []
        for lab, g in (("at_load", ex[ex["load_in"] == k]), ("all_loads", ex)):
            for (site, w), n in g.groupby(["site", "went"]).size().items():
                rows.append({"arrival_residue": site, "loads": lab, "displaced_ion_went_to": w, "count": int(n),
                             "exchanges_at_this_residue": int((g["site"] == site).sum()),
                             "pct_of_exchanges_at_this_residue": pct(int(n), int((g["site"] == site).sum()))})
        pd.DataFrame(rows).to_csv(out / "handover_exchange_destinations.csv", index=False)

    # at the load vs the OTHER loads (not all loads, which include this one): two-sided Fisher exact test for
    # every share above; Holm-adjusted p over all rows of the table
    tests = []
    def test(section, item, a, n, b, m):
        if not n or not m:
            return
        orr = (a * (m - b)) / ((n - a) * b) if (n - a) * b else float("inf")
        tests.append({"section": section, "item": item, "count_at_load": a, "n_at_load": n, "pct_at_load": pct(a, n),
                      "count_other_loads": b, "n_other_loads": m, "pct_other_loads": pct(b, m),
                      "odds_ratio": round(orr, 3), "fisher_p_two_sided": fisher_two_sided(a, n - a, b, m - b)})
    e_ot = e[e["sf_count"] != k]
    test("entry", "no stop (direct crossing), % of ions", d_at, len(e_at), d_all - d_at, len(e_ot))
    first_ot = first.merge(e_ot[["run", "event"]], on=["run", "event"])
    for t in types:
        test("first stop", f"{t}, % of ions that stopped", int((first_at.res == t).sum()), len(first_at),
             int((first_ot.res == t).sum()), len(first_ot))
    dep_ot = dep[dep["others"] != k]
    for s_ in types:
        ga, go = dep_at[dep_at.res == s_], dep_ot[dep_ot.res == s_]
        for t in types + ["Exit"]:
            test("departures", f"{s_} -> {t}, % of departures from {s_}", int((ga.next_res == t).sum()), len(ga),
                 int((go.next_res == t).sum()), len(go))
    if "D173" in types and "E141" in types:
        pair = lambda g: int((((g.res == "D173") & (g.next_res == "E141")) | ((g.res == "E141") & (g.next_res == "D173"))).sum())
        test("departures", "D173 <-> E141, % of all departures", pair(dep_at), len(dep_at), pair(dep_ot), len(dep_ot))
    last_ot = last[last["others"] != k]
    x_ot = len(last_ot) + (d_all - d_at)
    for t in types:
        test("last stop", f"{t}, % of exits", int((last_at.res == t).sum()), x_at, int((last_ot.res == t).sum()), x_ot)
    test("last stop", "no stop (direct crossing), % of exits", d_at, x_at, d_all - d_at, x_ot)
    if h is not None:
        for grp in sorted(h["group"].unique(), key=lambda x: (not x.startswith("GIRK1"), x)):
            ca, co = exchange_counts(h[(h["group"] == grp) & (h["load_in"] == k)]), \
                exchange_counts(h[(h["group"] == grp) & (h["load_in"] != k)])
            test("hand-over", f"{grp}: resident present, % of arrivals", ca["arrivals_with_resident"], ca["arrivals"],
                 co["arrivals_with_resident"], co["arrivals"])
            test("hand-over", f"{grp}: exchange, % of arrivals with a resident", ca["exchanges"],
                 ca["arrivals_with_resident"], co["exchanges"], co["arrivals_with_resident"])
            test("hand-over", f"{grp}: exchange, % of all arrivals", ca["exchanges"], ca["arrivals"],
                 co["exchanges"], co["arrivals"])
        ex["arr_res"], ex["went_res"] = ex["site"].map(residue), ex["went"].map(lambda x: residue(x) if "." in x else x)
        if {"D173", "E141"} <= set(ex["arr_res"]):
            for a_, b_ in (("E141", "D173"), ("D173", "E141")):
                ga, go = ex[(ex.arr_res == a_) & (ex.load_in == k)], ex[(ex.arr_res == a_) & (ex.load_in != k)]
                test("hand-over", f"arrival at {a_}: displaced K+ went to {b_}, % of exchanges",
                     int((ga.went_res == b_).sum()), len(ga), int((go.went_res == b_).sum()), len(go))
            ga, go = ex[ex.arr_res.isin(["D173", "E141"]) & (ex.load_in == k)], ex[ex.arr_res.isin(["D173", "E141"]) & (ex.load_in != k)]
            part = lambda g: int((((g.arr_res == "E141") & (g.went_res == "D173")) | ((g.arr_res == "D173") & (g.went_res == "E141"))).sum())
            test("hand-over", "arrival at D173 or E141: displaced K+ went to the partner, % of exchanges",
                 part(ga), len(ga), part(go), len(go))
    tt = pd.DataFrame(tests)
    if len(tt):
        order = tt["fisher_p_two_sided"].sort_values().index
        m_, run_max, holm = len(tt), 0.0, {}
        for i, ix in enumerate(order):
            run_max = max(run_max, min(1.0, (m_ - i) * tt.at[ix, "fisher_p_two_sided"]))
            holm[ix] = run_max
        tt["holm_p"] = pd.Series(holm)
        for c in ("fisher_p_two_sided", "holm_p"):
            tt[c] = tt[c].map(lambda x: float(f"{x:.3g}"))
        tt.to_csv(out / "load_vs_other_loads_tests.csv", index=False)
        (out / "load_vs_other_loads_tests.txt").write_text(
            f"at {total_k} K+ ({k} other K+) vs the other loads: two-sided Fisher exact tests; Holm over all "
            f"{m_} tests\n" + "\n".join(
                f"  [{r.section}] {r.item}: {r.pct_at_load}% ({r.count_at_load}/{r.n_at_load}) vs {r.pct_other_loads}% "
                f"({r.count_other_loads}/{r.n_other_loads}), p = {r.fisher_p_two_sided:.3g}, Holm p = {r.holm_p:.3g}"
                + ("  <- holds after Holm" if r.holm_p < 0.05 else "")
                for r in tt.sort_values("fisher_p_two_sided").itertuples()) + "\n")

    # subunits: first stop (ions that stopped, entering at the load) and last stop (exits from a last stop at the
    # load), at the load vs the other loads; tests: GIRK1 vs equal use, equal use of the subunits, load vs other loads
    subs = sorted(v.site.map(subunit).unique(), key=_sub_order)
    first, first_at = (d.assign(sub=d.site.map(subunit)) for d in (first, first_at))
    last, last_at = (d.assign(sub=d.site.map(subunit)) for d in (last, last_at))
    first_oth = first.merge(e[e["sf_count"] != k][["run", "event"]], on=["run", "event"])
    last_oth = last[last["others"] != k]
    lines = []
    for tag, at, oth, fn in (("first stop", first_at, first_oth, "first_stop_by_subunit.csv"),
                             ("last stop", last_at, last_oth, "last_subunit_before_exit.csv")):
        rows = []
        for sb in subs:
            a, b = int((at["sub"] == sb).sum()), int((oth["sub"] == sb).sum())
            rows.append({"subunit": sb, "ions_at_load": a, "pct_at_load": pct(a, len(at)),
                         "ions_other_loads": b, "pct_other_loads": pct(b, len(oth))})
        pd.DataFrame(rows).to_csv(out / fn, index=False)
        cnt = at["sub"].value_counts().reindex(subs, fill_value=0)
        n, m = len(at), len(subs)
        lines.append(f"{tag} at {total_k} K+: {n} ions that stopped (other loads: {len(oth)})")
        if "G1" in subs and n:
            a, b = int(cnt["G1"]), int((oth["sub"] == "G1").sum())
            lines.append(f"  G1 {a}/{n} = {100*a/n:.1f}% vs {100/m:.0f}% for equal use: exact one-sided binomial "
                         f"p = {binom_sf(a, n, 1/m):.2e}; other loads {b}/{len(oth)} = {pct(b, len(oth))}%: "
                         f"two-sided Fisher p = {fisher_two_sided(a, n - a, b, len(oth) - b):.2g}")
        if m > 1 and n:
            ex_ = n / m
            chi = float(((cnt - ex_) ** 2 / ex_).sum())
            lines.append(f"  equal use of the {m} subunits: chi2 = {chi:.2f}, df = {m-1}, p = {chi2_sf(chi, m-1):.2g}")
    (out / "subunit_tests.txt").write_text("\n".join(lines) + "\n")

    (out / "summary.txt").write_text(
        f"site chain at {total_k} K+ in the cavity (the ion + {k} other K+); frame {frame_ns:g} ns\n"
        f"  first stop: {len(e_at)} of {len(e)} permeating ions entered the cavity with {k} other K+; "
        f"{len(first_at)} of them stopped, {d_at} crossed without a stop\n"
        f"  transitions: {len(dep_at)} of {len(dep)} departures from a residue left with {k} other K+\n"
        f"  last stop: {x_at} exits at this load ({len(last_at)} from a last stop, {d_at} direct crossings) "
        f"of {x_all} exits in all\n")
    print(f"  tables at {total_k} K+ -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  EXIT PUSH TABLES  -> <residue model folder>/tables/  (all loads)  and  tables/at_<N>K/  (--at_cavity_k N)
#  Is a permeating ion pushed out of the cavity by another K+? Every departure from a stop (visits.csv row)
#  is an EXIT (next_site = Exit) or a MOVE (to another residue); exits are compared with moves from the
#  same residue type ("all" = every residue). Direct crossings (no stop) are not departures from a stop
#  and are left out.
#   exit_occupancy.csv   per from-residue type x measure: exits with the measure / exits, moves with it /
#                        moves, %, two-sided Fisher exact p; over all loads also the Cochran-Mantel-Haenszel
#                        p and the Mantel-Haenszel odds ratio with the load (other K+ in the cavity when
#                        leaving) as strata, so the exit-vs-move difference is not only a load difference.
#                        Measures:
#                          <residue type> occupied   another K+ on a residue of that type at the leave
#                                                    frame (visits.csv occupied_leave_frame)
#                          same residue occupied     another K+ on the very residue the ion leaves
#                          newcomer before/at leaving   another K+ arrives at the residue the ion leaves
#                                                    in the W frames before the leave frame or at it
#                                                    (it was not there the frame before; W = ceil(1 ns /
#                                                    frame), as departures_newcomer_share.csv)
#                          newcomer only after leaving  the same, but only in the W frames after it
#                          newcomer within +-W       either. Positions: a permeating ion is where its stop
#                                                    (visits.csv) puts it, other K+ where frames_all.csv
#                                                    'occupants' puts them; departures_newcomer_share.csv
#                                                    instead counts an ion at every residue either source
#                                                    names, so ions flickering between two close residues
#                                                    (E141/D173) give it a few more newcomers (G12: 994 vs
#                                                    933 of 2275 departures; G2: 252 vs 244 of 1219)
#   exit_newest_sf_ion.csv   per from-residue type x exit / move: the newest other permeating ion that had
#                        left the SF (events_all.csv end_1 <= leave frame) and was still in the cavity
#                        (end_2 >= leave frame): time since it left the SF (median, quartiles), % of
#                        departures with such an ion that left the SF within 1 / 2 / 5 ns, and where it
#                        was at the leave frame (% at each residue type, or not at a residue); on the exit
#                        rows the Mann-Whitney p (exits vs moves, time since the newest SF ion; departures
#                        without one ranked last) and the Fisher p of the within-2-ns share; over all loads
#                        also its CMH p / MH odds ratio with the load as strata
#   exit_newest_sf_ion_by_load.csv   (all loads only) the same counts per load, exits vs moves
#   exit_newest_sf_ion_departures.csv   one row per departure
#   exit_push_tests.txt   the main comparisons in words
# ─────────────────────────────────────────────────────────────────────────────
def cmh_test(strata):
    """Cochran-Mantel-Haenszel chi2 (continuity corrected) p and MH odds ratio for 2x2 tables [[a,b],[c,d]]."""
    sa = se = sv = num = den = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n < 2 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
            continue
        sa += a
        se += (a + b) * (a + c) / n
        sv += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        num += a * d / n
        den += b * c / n
    if sv == 0:
        return float("nan"), float("nan")
    chi = (abs(sa - se) - 0.5) ** 2 / sv
    return chi2_sf(chi, 1), (num / den if den else float("inf"))


def mann_whitney_p(x, y):
    """Two-sided Mann-Whitney U p (normal approximation, tie corrected); inf values rank last."""
    import math
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan")
    allv = pd.Series(list(x) + list(y), dtype=float)
    r = allv.rank()
    u = r.iloc[:nx].sum() - nx * (nx + 1) / 2
    n = nx + ny
    ties = allv.value_counts()
    sd = math.sqrt(nx * ny / 12 * ((n + 1) - float((ties ** 3 - ties).sum()) / (n * (n - 1))))
    if sd == 0:
        return float("nan")
    z = (abs(u - nx * ny / 2) - 0.5) / sd
    return math.erfc(z / math.sqrt(2))


def _exit_push_data(d, frame_ns):
    """Departures (visits.csv rows with a next site) with load, kind, occupancy, newcomer and newest-SF-ion columns."""
    import math
    from collections import defaultdict
    v = pd.read_csv(d / "visits.csv")
    v = v[v["next_site"].notna()].copy()
    v["res"] = v.site.map(residue)
    v["others"] = v["above"] + v["below"]
    v["kind"] = np.where(v["next_site"] == "Exit", "exit", "move")
    col = "occupied_leave_frame" if "occupied_leave_frame" in v else "occupied_leave"
    v["occ"] = [set(str(o).split(";")) if isinstance(o, str) and o else set() for o in v[col]]
    w = int(math.ceil(1.0 / frame_ns - 1e-9))
    pos = defaultdict(dict)                         # (run, frame) -> {ion: residue it occupies}
    fa = _find_frames_all(d)
    if fa is not None:
        f = pd.read_csv(fa, usecols=["run", "frame", "occupants"])
        f = f[f["run"].isin(v["run"].unique())].dropna().drop_duplicates(["run", "frame", "occupants"])
        for r, fr, o in f.itertuples(index=False):
            for tok in str(o).split(";"):
                if ":" in tok:
                    site, ion = tok.rsplit(":", 1)
                    pos[(r, fr)][int(ion)] = site
    allv = pd.read_csv(d / "visits.csv")
    for t in allv.itertuples():
        for fr in range(int(t.start), int(t.end) + 1):
            pos[(t.run, fr)][int(t.ion_id)] = t.site
    at = lambda r, site, fr: {i for i, s in pos.get((r, fr), {}).items() if s == site}
    before, after = [], []
    for t in v.itertuples():
        b = a = False
        for fr in range(int(t.end) - w, int(t.end) + w + 1):
            new = {i for i in at(t.run, t.site, fr) - at(t.run, t.site, fr - 1) if i != t.ion_id}
            if new:
                if fr <= t.end:
                    b = True
                else:
                    a = True
        before.append(b)
        after.append(a and not b)
    v["nc_before"], v["nc_after_only"] = before, after
    v["nc_any"] = v["nc_before"] | v["nc_after_only"]
    # newest other permeating ion out of the SF and still in the cavity at the leave frame
    ea = None
    for up in (d.parent, d.parent.parent.parent):
        if (up / "events_all.csv").exists():
            ea = pd.read_csv(up / "events_all.csv")
            break
    if ea is None:
        ea = pd.read_csv(d / "events.csv")
    if "starts_at_frame0" in ea:
        ea = ea[~ea["starts_at_frame0"].astype(bool)]
    arr = {r: g[["ion_id", "end_1", "end_2"]].to_numpy() for r, g in ea.groupby("run")}
    lag, nid, nres = [], [], []
    for t in v.itertuples():
        g = arr.get(t.run)
        best = None
        if g is not None:
            m = (g[:, 1] <= t.end) & (g[:, 2] >= t.end) & (g[:, 0] != t.ion_id)
            if m.any():
                best = g[m][np.argmax(g[m][:, 1])]
        if best is None:
            lag.append(np.inf); nid.append(np.nan); nres.append("none in the cavity")
        else:
            lag.append((t.end - best[1]) * frame_ns); nid.append(int(best[0]))
            s_ = pos.get((t.run, int(t.end)), {}).get(int(best[0]))
            nres.append(residue(s_) if s_ else "not at a residue")
    v["newest_lag_ns"], v["newest_ion"], v["newest_at"] = lag, nid, nres
    return v, w


def write_exit_push_tables(model_dir, frame_ns, total_k=None, data=None):
    d = Path(model_dir)
    v, w = data if data is not None else _exit_push_data(d, frame_ns)
    out = d / "tables" if total_k is None else d / "tables" / f"at_{int(total_k)}K"
    out.mkdir(parents=True, exist_ok=True)
    if total_k is not None:
        v = v[v["others"] == int(total_k) - 1]
    r2 = lambda x: round(float(x), 2)
    pct = lambda a, b: r2(100 * a / b) if b else float("nan")
    types = sorted(v.res.unique())
    froms = types + ["all"]
    measures = [(f"{t} occupied", lambda g, t=t: g.occ.map(lambda o: any(residue(x) == t for x in o))) for t in types]
    measures += [("same residue occupied", lambda g: pd.Series([s in o for s, o in zip(g.site, g.occ)], index=g.index)),
                 ("newcomer before/at leaving", lambda g: g.nc_before),
                 ("newcomer only after leaving", lambda g: g.nc_after_only),
                 (f"newcomer within +-{w} frames", lambda g: g.nc_any)]
    rows, lines = [], []
    where = f"over all loads" if total_k is None else f"at {total_k} K+ in the cavity (the ion + {int(total_k) - 1} other K+)"
    lines.append(f"exit push tables {where}; frame {frame_ns:g} ns, W = {w} frames ({w * frame_ns:g} ns)")
    for fr_ in froms:
        g = v if fr_ == "all" else v[v.res == fr_]
        ex, mv = g[g.kind == "exit"], g[g.kind == "move"]
        for name, fn in measures:
            fe, fm = fn(ex).astype(bool), fn(mv).astype(bool)
            a, c = int(fe.sum()), int(fm.sum())
            row = {"from_residue": fr_, "measure": name, "exits": len(ex), "exits_with": a, "pct_exits": pct(a, len(ex)),
                   "moves": len(mv), "moves_with": c, "pct_moves": pct(c, len(mv)),
                   "fisher_p_two_sided": fisher_two_sided(a, len(ex) - a, c, len(mv) - c) if len(ex) and len(mv) else float("nan")}
            if total_k is None:
                strata = []
                for _, gk in g.groupby("others"):
                    e_, m_ = gk[gk.kind == "exit"], gk[gk.kind == "move"]
                    ae, cm = int(fn(e_).astype(bool).sum()), int(fn(m_).astype(bool).sum())
                    strata.append((ae, len(e_) - ae, cm, len(m_) - cm))
                row["cmh_p_by_load"], row["mh_odds_ratio_by_load"] = cmh_test(strata)
            rows.append(row)
    occ_t = pd.DataFrame(rows)
    for c in [c for c in occ_t if c.endswith("_p_two_sided") or c.endswith("by_load")]:
        occ_t[c] = occ_t[c].map(lambda x: float(f"{x:.3g}") if pd.notna(x) else x)
    occ_t.to_csv(out / "exit_occupancy.csv", index=False)

    wins = (1, 2, 5)
    places = types + ["not at a residue", "none in the cavity"]
    def newest_row(g, fr_, kind, extra=None):
        n = len(g)
        fin = g.newest_lag_ns[np.isfinite(g.newest_lag_ns)]
        row = {"from_residue": fr_, "kind": kind, **(extra or {}), "departures": n,
               "with_newest_sf_ion_in_cavity": len(fin),
               "median_ns_since_newest_left_sf": r2(fin.median()) if len(fin) else float("nan"),
               "q1_ns": r2(fin.quantile(0.25)) if len(fin) else float("nan"),
               "q3_ns": r2(fin.quantile(0.75)) if len(fin) else float("nan")}
        for W in wins:
            k_ = int((g.newest_lag_ns <= W).sum())
            row[f"within_{W}ns"], row[f"pct_within_{W}ns"] = k_, pct(k_, n)
        for pl in places:
            row[f"pct_newest_at_{pl.replace(' ', '_')}"] = pct(int((g.newest_at == pl).sum()), n)
        return row
    nrows = []
    for fr_ in froms:
        g = v if fr_ == "all" else v[v.res == fr_]
        ex, mv = g[g.kind == "exit"], g[g.kind == "move"]
        re_, rm_ = newest_row(ex, fr_, "exit"), newest_row(mv, fr_, "move")
        re_["mann_whitney_p_exit_vs_move"] = float(f"{mann_whitney_p(ex.newest_lag_ns, mv.newest_lag_ns):.3g}")
        a, c = re_["within_2ns"], rm_["within_2ns"]
        re_["fisher_p_within_2ns"] = float(f"{fisher_two_sided(a, len(ex) - a, c, len(mv) - c):.3g}") if len(ex) and len(mv) else float("nan")
        if total_k is None:
            strata = []
            for _, gk in g.groupby("others"):
                e_, m_ = gk[gk.kind == "exit"], gk[gk.kind == "move"]
                ae, cm = int((e_.newest_lag_ns <= 2).sum()), int((m_.newest_lag_ns <= 2).sum())
                strata.append((ae, len(e_) - ae, cm, len(m_) - cm))
            cp, orr = cmh_test(strata)
            re_["cmh_p_within_2ns_by_load"], re_["mh_odds_ratio_within_2ns_by_load"] = float(f"{cp:.3g}"), round(orr, 2)
        nrows += [re_, rm_]
    pd.DataFrame(nrows).to_csv(out / "exit_newest_sf_ion.csv", index=False)
    if total_k is None:
        lrows = []
        for fr_ in froms:
            g = v if fr_ == "all" else v[v.res == fr_]
            for k_, gk in g.groupby("others"):
                for kind in ("exit", "move"):
                    lrows.append(newest_row(gk[gk.kind == kind], fr_, kind, {"other_K_in_cavity": int(k_)}))
        pd.DataFrame(lrows).to_csv(out / "exit_newest_sf_ion_by_load.csv", index=False)
    v[["run", "event", "ion_id", "visit", "site", "next_site", "kind", "others", "end", "nc_before", "nc_after_only",
       "newest_ion", "newest_lag_ns", "newest_at"]].rename(columns={"end": "leave_frame"}) \
        .to_csv(out / "exit_newest_sf_ion_departures.csv", index=False)

    for fr_ in froms:
        o = occ_t[occ_t.from_residue == fr_].set_index("measure")
        nn = [r for r in nrows if r["from_residue"] == fr_]
        if not len(o) or not o["exits"].iloc[0]:
            continue
        lines.append(f"\nfrom {fr_}: {int(o['exits'].iloc[0])} exits vs {int(o['moves'].iloc[0])} moves")
        for name in o.index:
            r = o.loc[name]
            extra = (f"; by load CMH p = {r['cmh_p_by_load']:.3g}, MH OR = {r['mh_odds_ratio_by_load']:.2f}"
                     if "cmh_p_by_load" in o and pd.notna(r["cmh_p_by_load"]) else "")
            lines.append(f"  {name}: exits {r['pct_exits']}% vs moves {r['pct_moves']}% "
                         f"(Fisher p = {r['fisher_p_two_sided']:.3g}{extra})")
        e_, m_ = nn
        lines.append(f"  newest SF ion: median {e_['median_ns_since_newest_left_sf']} vs {m_['median_ns_since_newest_left_sf']} ns "
                     f"since it left the SF (Mann-Whitney p = {e_['mann_whitney_p_exit_vs_move']:.3g}); within 2 ns "
                     f"{e_['pct_within_2ns']}% vs {m_['pct_within_2ns']}% (Fisher p = {e_['fisher_p_within_2ns']:.3g}"
                     + (f"; by load CMH p = {e_['cmh_p_within_2ns_by_load']:.3g}, MH OR = {e_['mh_odds_ratio_within_2ns_by_load']}"
                        if "cmh_p_within_2ns_by_load" in e_ else "") + ")")
        lines.append("  where the newest SF ion is at the leave frame (exits / moves): " + ", ".join(
            f"{pl} {e_['pct_newest_at_' + pl.replace(' ', '_')]}/{m_['pct_newest_at_' + pl.replace(' ', '_')]}%"
            for pl in places))
    (out / "exit_push_tests.txt").write_text("\n".join(lines) + "\n")
    print(f"  exit push tables ({where}) -> {out}")


# ─────────────────────────────────────────────────────────────────────────────
# EXIT FORCES  (why an ion leaving a residue exits the cavity instead of moving to another residue)
#
# Electrostatic force on the ion (analysis/stop_forces.py, pooled by aggregate_stop_forces.py into
# <base>/stop_forces_pooled_<base name>/) for every departure of visits.csv, exits vs moves:
#   depart   the last window at the residue before the ion leaves it (stop_forces "depart" row)
#   launch   the first window after the ion leaves it (stop_forces "launch" row; none for a departure
#            straight out of the cavity with no trip frame)
# Axial component along the pore axis, kcal/mol/A, POSITIVE = pushed OUT of the cavity (towards the HBC),
# negative = held back towards the SF (1 kcal/mol/A = 69.5 pN). Sources:
#   K_above       the other cavity K+ ABOVE the ion (SF side): repulsion, pushes it out (+)
#   K_below       the other cavity K+ BELOW the ion (HBC side): repulsion, pushes it back (-)
#   K_cavity      all other cavity K+ (K_above + K_below)
#   K_filter      K+ in the selectivity filter: repulsion from above (+)
#   Glu_ring      the four Glu-ring side chains (Glu141 GIRK1 + Glu152 GIRK2): attraction, + when the
#                 ring is below the ion, - when it is above and holds the ion back
#   DN_ring       the four lower-ring side chains (Asp173 GIRK1 + Asn184 GIRK2): the same sign rule
#   water_cavity  cavity water;  protein_rest  the rest of the protein
#   total_core    cavity K+ + filter K+ + both rings + cavity water;  total_protein  total_core + rest of protein
#   n_above_K, n_below_K   mean number of other cavity K+ above / below the ion (counts, not forces)
#   K_at_<residue>  the part of K_cavity from other K+ that occupy that residue (E141, E152, D173, N184: the
#                 frames_all.csv occupants and the stops of visits.csv, as in the exit push tables), and
#                 K_at_none from cavity K+ at no residue; n_at_<residue> how many other K+ sit there
#   axial_pos, radial_pos  the ion's mean position (A; axial + = lower, towards the HBC), because a ring's
#                 force changes sign as the ion passes its plane
# K_above and K_below are rebuilt per frame from the per-frame trace (stop_forces_frames_all.csv.gz:
# every other cavity K+ with its axial position and distance), F = 332.0637 (a_ion - a_j) / d^3 for
# unit charges, averaged over the same frames as the moment; their sum is checked against K_cavity.
# Load = other K+ in the cavity when leaving (visits.csv above + below), as in the other load tables.
# exit - move: mean difference; 95% CI from 5,000 bootstrap resamples of whole runs (seed 0); p from
# 5,000 label permutations (seed 0). Over all loads both are STRATIFIED by load: the difference is the
# mean of the per-load differences weighted by the exits at each load, and labels are permuted within a
# load, so a load effect alone cannot make a difference. Holm over every residue x source of a moment.
# Outputs (tables/ for all loads, tables/at_<N>K/ at one load):
#   exit_forces.csv            moment x from residue x source: n, means, exit - move, CI, p, Holm p
#   exit_forces_by_load.csv    (all loads only) mean of every source per moment, residue, load and kind
#   exit_forces_departures.csv (all loads only) one row per departure with both moments
#   exit_forces_tests.txt      the comparisons in words
# ─────────────────────────────────────────────────────────────────────────────
COULOMB = 332.0637
FORCE_SOURCES = [
    ("K_above", "other cavity K+ above the ion (repulsion, + = out)"),
    ("K_below", "other cavity K+ below the ion (repulsion, - = back)"),
    ("K_cavity", "all other cavity K+"),
    ("K_filter", "K+ in the selectivity filter"),
    ("Glu_ring", "Glu ring side chains (Glu141 + Glu152)"),
    ("DN_ring", "lower ring side chains (Asp173 + Asn184)"),
    ("water_cavity", "cavity water"),
    ("protein_rest", "rest of the protein"),
    ("total_core", "cavity K+ + filter K+ + rings + cavity water"),
    ("total_protein", "total_core + rest of the protein"),
    ("n_above_K", "other cavity K+ above the ion (count)"),
    ("n_below_K", "other cavity K+ below the ion (count)"),
    ("axial_pos", "ion position along the pore axis (A from the cavity middle, + = lower, towards the HBC)"),
    ("radial_pos", "ion distance from the pore axis (A)"),
]
FORCE_BOOT, FORCE_PERM = 5000, 5000


def holm(p):
    """Holm step-down adjusted p values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run_max = 0.0
    for i, ix in enumerate(order):
        run_max = max(run_max, min(1.0, (len(p) - i) * p[ix]))
        adj[ix] = run_max
    return adj


def find_stop_forces_dir(base):
    d = Path(base) / f"stop_forces_pooled_{Path(base).name}"
    return d if (d / "stop_forces_all.csv").exists() and (d / "stop_forces_frames_all.csv.gz").exists() else None


def _k_split(axial, cavity_k):
    """Axial force from the other cavity K+ above / below the ion, and how many, from one trace cell."""
    up = down = 0.0
    na = nb = 0
    if isinstance(cavity_k, str) and cavity_k:
        for tok in cavity_k.split(";"):
            p = tok.split(":")
            if len(p) < 4:
                continue
            aj, dist = float(p[1]), float(p[3])
            if dist <= 0:
                continue
            f = COULOMB * (axial - aj) / dist ** 3
            if aj < axial:
                up += f
                na += 1
            else:
                down += f
                nb += 1
    return up, down, na, nb


def _site_positions(d, runs=None):
    """(run, site-chain frame) -> {ion: site it occupies}, from frames_all.csv occupants and the visits.csv stops."""
    from collections import defaultdict
    pos = defaultdict(dict)
    fa = _find_frames_all(d)
    if fa is not None:
        f = pd.read_csv(fa, usecols=["run", "frame", "occupants"]).dropna()
        if runs is not None:
            f = f[f["run"].isin(runs)]
        for r, fr, o in f.drop_duplicates(["run", "frame", "occupants"]).itertuples(index=False):
            for tok in str(o).split(";"):
                if ":" in tok:
                    site, ion = tok.rsplit(":", 1)
                    pos[(r, fr)][int(ion)] = site
    for t in pd.read_csv(d / "visits.csv").itertuples():
        for fr in range(int(t.start), int(t.end) + 1):
            pos[(t.run, fr)][int(t.ion_id)] = t.site
    return pos


def _force_sources(df):
    """FORCE_SOURCES plus the per-residue K+ push and counts present in df."""
    extra = [(c, f"other cavity K+ at {c[5:]} ({'at no residue' if c.endswith('none') else 'occupying it'})")
             for c in df.columns if c.startswith("K_at_")]
    extra += [(c, f"other cavity K+ at {c[5:]} (count)") for c in df.columns if c.startswith("n_at_")]
    return FORCE_SOURCES + extra


def _exit_force_data(model_dir, sf_dir, step):
    """Departures with both moments' forces, or (None, match share) if the stop forces are from other stops."""
    d = Path(model_dir)
    v = pd.read_csv(d / "visits.csv")
    v = v[v["next_site"].notna()].copy()
    v["res"] = v.site.map(residue)
    v["others"] = v["above"] + v["below"]
    v["kind"] = np.where(v["next_site"] == "Exit", "exit", "move")
    keys = ["run", "event", "ion_id", "visit"]
    cols = keys + ["moment", "ref_frame", "n_frames"] + [s for s, _ in FORCE_SOURCES
                                                         if s not in ("K_above", "K_below", "n_above_K", "n_below_K",
                                                                      "axial_pos", "radial_pos")]
    m = pd.read_csv(sf_dir / "stop_forces_all.csv", usecols=lambda c: c in cols)
    dep = v[keys + ["end", "site", "res", "others", "kind"]].merge(m[m.moment == "depart"], on=keys)
    dep = dep[dep["ref_frame"] == dep["end"] * step]
    match = dep.drop_duplicates(keys).shape[0] / max(len(v), 1)
    if match < 0.95:
        return None, match
    tr = pd.read_csv(sf_dir / "stop_forces_frames_all.csv.gz",
                     usecols=["run", "event", "ion_id", "frame", "state", "visit", "axial_pos", "radial_pos",
                              "cavity_k", "K_cavity"])
    tr = tr.merge(v[keys].drop_duplicates(), on=keys)
    split = [_k_split(a, c) for a, c in zip(tr["axial_pos"], tr["cavity_k"])]
    tr["K_above"], tr["K_below"], tr["n_above_K"], tr["n_below_K"] = zip(*split) if split else ([], [], [], [])
    # the same K+ push split by the residue each other cavity K+ occupies in that frame
    pos = _site_positions(d, tr["run"].unique())
    res_all = sorted({residue(s) for s in pd.read_csv(d / "visits.csv", usecols=["site"])["site"]})
    by_res = {r: [] for r in res_all + ["none"]}
    n_res = {r: [] for r in res_all}
    for r_, fr, a_, c_ in zip(tr["run"], tr["frame"], tr["axial_pos"], tr["cavity_k"]):
        o = pos.get((r_, int(fr) // step), {}) if int(fr) % step == 0 else {}
        f = dict.fromkeys(by_res, 0.0)
        n = dict.fromkeys(n_res, 0)
        if isinstance(c_, str) and c_:
            for tok in c_.split(";"):
                p = tok.split(":")
                if len(p) < 4 or float(p[3]) <= 0:
                    continue
                s = o.get(int(p[0]))
                rr = residue(s) if s else "none"
                rr = rr if rr in f else "none"
                f[rr] += COULOMB * (a_ - float(p[1])) / float(p[3]) ** 3
                if rr in n:
                    n[rr] += 1
        for k in by_res:
            by_res[k].append(f[k])
        for k in n_res:
            n_res[k].append(n[k])
    for k in by_res:
        tr[f"K_at_{k}"] = by_res[k]
    for k in n_res:
        tr[f"n_at_{k}"] = n_res[k]
    tr = tr.rename(columns={"K_cavity": "K_cavity_trace"})
    add = ["K_above", "K_below", "n_above_K", "n_below_K", "axial_pos", "radial_pos", "K_cavity_trace"] + \
          [f"K_at_{k}" for k in by_res] + [f"n_at_{k}" for k in n_res]

    def window(rows, state, first):
        w = tr[tr.state == state].merge(rows[keys + ["ref_frame", "n_frames"]].drop_duplicates(keys), on=keys)
        w = w[(w.frame >= w.ref_frame) if first else (w.frame <= w.ref_frame)]
        w = w.sort_values("frame", ascending=first)
        w = w[w.groupby(keys).cumcount() < w["n_frames"]]
        return w.groupby(keys)[add].mean().reset_index()

    out = {"depart": dep.merge(window(dep, "stop", False), on=keys, how="left")}
    lau = v[keys + ["end", "site", "res", "others", "kind"]].merge(m[m.moment == "launch"], on=keys)
    lau = lau[lau["ref_frame"] > lau["end"] * step]
    out["launch"] = lau.merge(window(lau, "trip", True), on=keys, how="left")
    return out, match


def _strat_test(g, col, rng_seed=0):
    """exit - move of col, stratified by load (one stratum at one load): point, run-bootstrap CI, permutation p."""
    g = g[g[col].notna()]
    ex = (g["kind"] == "exit").to_numpy()
    if ex.sum() == 0 or (~ex).sum() == 0:
        return dict(n_exit=int(ex.sum()), n_move=int((~ex).sum()))
    val = g[col].to_numpy(float)
    runs = {r: i for i, r in enumerate(sorted(g["run"].unique()))}
    loads = {k: i for i, k in enumerate(sorted(g["others"].unique()))}
    ri = g["run"].map(runs).to_numpy()
    li = g["others"].map(loads).to_numpy()
    R, L = len(runs), len(loads)
    S = np.zeros((R, L, 2))
    C = np.zeros((R, L, 2))
    np.add.at(S, (ri, li, ex.astype(int)), val)
    np.add.at(C, (ri, li, ex.astype(int)), 1)

    def stat(Sw, Cw):
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = Sw / Cw
            ok = (Cw[..., 0] > 0) & (Cw[..., 1] > 0)
            wt = np.where(ok, Cw[..., 1], 0.0)
            diff = np.where(ok, mean[..., 1] - mean[..., 0], 0.0)
            return (diff * wt).sum(-1) / wt.sum(-1)

    point = float(stat(S.sum(0), C.sum(0)))
    rng = np.random.default_rng(rng_seed)
    W = rng.multinomial(R, np.full(R, 1.0 / R), size=FORCE_BOOT).astype(float)
    bs = stat(np.einsum("br,rlk->blk", W, S), np.einsum("br,rlk->blk", W, C))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (np.nan, np.nan)
    # permutation p: exit labels shuffled within each load
    rng = np.random.default_rng(rng_seed)
    num = np.zeros(FORCE_PERM)
    den = 0.0
    for k in range(L):
        idx = np.where(li == k)[0]
        ne, n = int(ex[idx].sum()), len(idx)
        if ne == 0 or ne == n:
            continue
        x = val[idx]
        lab = rng.permuted(np.tile(ex[idx], (FORCE_PERM, 1)), axis=1)
        se = lab @ x
        num += ne * (se / ne - (x.sum() - se) / (n - ne))
        den += ne
    perm = num / den if den else np.full(FORCE_PERM, np.nan)
    p = (1 + np.sum(np.abs(perm) >= abs(point) - 1e-12)) / (1 + FORCE_PERM) if den else np.nan
    return dict(n_exit=int(ex.sum()), n_move=int((~ex).sum()),
                mean_exit=float(val[ex].mean()), mean_move=float(val[~ex].mean()),
                diff=point, ci_lo=float(lo), ci_hi=float(hi), p=float(p))


def write_exit_force_tables(model_dir, frame_ns, sf_dir, step, total_k=None, data=None):
    d = Path(model_dir)
    data, match = data if data is not None else _exit_force_data(d, sf_dir, step)
    if data is None:
        print(f"  [SKIP] exit forces: {sf_dir} holds other stops than {d} ({100 * match:.0f}% matched)")
        return
    out = d / "tables" if total_k is None else d / "tables" / f"at_{int(total_k)}K"
    out.mkdir(parents=True, exist_ok=True)
    where = "all loads, stratified by load" if total_k is None else \
        f"at {int(total_k)} K+ in the cavity (the ion + {int(total_k) - 1} other K+)"
    rows = []
    for moment, df in data.items():
        if total_k is not None:
            df = df[df["others"] == int(total_k) - 1]
        groups = [(r, df[df.res == r]) for r in sorted(df.res.unique())] + [("all", df)]
        for res, g in groups:
            for src, meaning in _force_sources(g):
                if src not in g:
                    continue
                t = _strat_test(g, src)
                rows.append(dict(moment=moment, from_residue=res, source=src, meaning=meaning, **t))
    t = pd.DataFrame(rows)
    if t.empty:
        print(f"  [SKIP] exit forces ({where}): no departures")
        return
    t["holm_p"] = np.nan
    for moment in t.moment.unique():
        mk = (t.moment == moment) & t["p"].notna() & ~t.source.isin(["n_above_K", "n_below_K", "axial_pos", "radial_pos"]) \
            & ~t.source.str.startswith("n_at_")
        t.loc[mk, "holm_p"] = holm(t.loc[mk, "p"].to_numpy())
    t.to_csv(out / "exit_forces.csv", index=False, float_format="%.4g")
    if total_k is None:
        srcs = [s for s, _ in _force_sources(data["depart"])]
        bl = []
        for moment, df in data.items():
            for res, g in [(r, df[df.res == r]) for r in sorted(df.res.unique())] + [("all", df)]:
                a = g.groupby(["others", "kind"])[[s for s in srcs if s in g]].mean()
                a.insert(0, "n", g.groupby(["others", "kind"]).size())
                a = a.reset_index().rename(columns={"others": "other_K_in_cavity"})
                a.insert(0, "from_residue", res)
                a.insert(0, "moment", moment)
                bl.append(a)
        pd.concat(bl).to_csv(out / "exit_forces_by_load.csv", index=False, float_format="%.4g")
        keys = ["run", "event", "ion_id", "visit"]
        base = data["depart"][keys + ["site", "res", "others", "kind"] + [s for s in srcs if s in data["depart"]]]
        lau = data["launch"][keys + [s for s in srcs if s in data["launch"]]]
        base.merge(lau, on=keys, how="left", suffixes=("_depart", "_launch")).to_csv(
            out / "exit_forces_departures.csv", index=False, float_format="%.4g")
    dep = data["depart"]
    chk = dep[["K_cavity", "K_cavity_trace"]].dropna()
    chk2 = (dep["K_above"] + dep["K_below"] - dep["K_cavity"]).abs().dropna()
    lines = [f"exit forces {where}; frame {frame_ns:g} ns",
             "axial electrostatic force on the ion, kcal/mol/A, + = pushed OUT of the cavity, - = held back (1 kcal/mol/A = 69.5 pN)",
             "depart = last window at the residue before leaving it; launch = first window after leaving it",
             "exit - move with 95% run-bootstrap CI and permutation p" + (" (both stratified by load)" if total_k is None else ""),
             f"check: K_above + K_below vs K_cavity of the depart rows, median |difference| {chk2.median():.3f}, "
             f"95th percentile {chk2.quantile(0.95):.3f} (cavity K+ positions in the trace are rounded to 0.1 A)", ""]
    show = ["K_above", "K_below"] + [s for s, _ in _force_sources(dep) if s.startswith("K_at_")] + \
           ["K_filter", "Glu_ring", "DN_ring", "water_cavity", "protein_rest", "total_core", "total_protein",
            "n_above_K", "n_below_K"] + [s for s, _ in _force_sources(dep) if s.startswith("n_at_")] + \
           ["axial_pos", "radial_pos"]
    for moment in ["depart", "launch"]:
        for res in [r for r in t[t.moment == moment].from_residue.unique()]:
            s = t[(t.moment == moment) & (t.from_residue == res)]
            if s.empty or "diff" not in s or s["diff"].isna().all():
                continue
            r0 = s.iloc[0]
            lines.append(f"{moment}, from {res}: {int(r0.n_exit)} exits vs {int(r0.n_move)} moves")
            for src in show:
                q = s[s.source == src]
                if q.empty or pd.isna(q.iloc[0].get("diff")):
                    continue
                q = q.iloc[0]
                flag = "  <- holds after Holm" if pd.notna(q.holm_p) and q.holm_p < 0.05 else ""
                hp = "" if pd.isna(q.holm_p) else f", Holm p = {q.holm_p:.3g}"
                lines.append(f"  {src:13s} exits {q.mean_exit:7.2f} vs moves {q.mean_move:7.2f}: exit - move "
                             f"{q['diff']:+.2f} [{q.ci_lo:+.2f}, {q.ci_hi:+.2f}], p = {q.p:.3g}{hp}{flag}")
            lines.append("")
    (out / "exit_forces_tests.txt").write_text("\n".join(lines) + "\n")
    print(f"  exit force tables ({where}) -> {out}")


def numbers_for(folder, frame_ns, title, hold=None):
    """All tables (tables/) in every residue-model subfolder (residue_a*b*...) of folder."""
    for d in sorted(Path(folder).glob("residue_a*b*")):
        if d.is_dir():
            if (d / "visits.csv").exists():
                write_first_stop_tables(d, frame_ns)
                write_departure_tables(d, frame_ns)
                write_exchange_tables(d, frame_ns, hold)
                write_last_stop_tables(d, frame_ns)
                write_direct_exit_tables(d, frame_ns)
                write_exit_push_tables(d, frame_ns)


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


def load_tables_only(base, ks):
    """--at_cavity_k: the tables at each load in ks for every aggregated settings folder (and group) of base."""
    root = base / f"aggregated_{OUT_FOLDER}"
    if not root.is_dir():
        print(f"  [SKIP] {root}: not found (run the aggregation first)")
        return
    dt0 = FRAME_DURATION.get(base.name.upper(), 0.075)
    sf_dir = find_stop_forces_dir(base)         # exit forces only if the pooled stop forces are there
    if sf_dir is None:
        print(f"  exit forces: no {base / ('stop_forces_pooled_' + base.name)} with stop_forces_all.csv and "
              f"stop_forces_frames_all.csv.gz, skipped")
    for tag_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        m = re.search(r"_stride(\d+)$", tag_dir.name)
        step = int(m.group(1)) if m else 1
        dt = dt0 * step
        for d in sorted(tag_dir.glob("residue_a*b*")) + sorted(tag_dir.glob("*/*/residue_a*b*")):
            if d.is_dir() and (d / "visits.csv").exists() and (d / "events.csv").exists():
                push = _exit_push_data(d, dt)
                write_exit_push_tables(d, dt, data=push)
                forces = _exit_force_data(d, sf_dir, step) if sf_dir is not None else (None, 0.0)
                if forces[0] is not None:
                    write_exit_force_tables(d, dt, sf_dir, step, data=forces)
                elif sf_dir is not None:
                    print(f"  [SKIP] exit forces for {d}: {sf_dir} holds other stops ({100 * forces[1]:.0f}% matched)")
                for k in ks:
                    write_load_tables(d, dt, k)
                    write_exit_push_tables(d, dt, k, data=push)
                    if forces[0] is not None:
                        write_exit_force_tables(d, dt, sf_dir, step, k, data=forces)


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