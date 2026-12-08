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
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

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
    args = p.parse_args()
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
            dt = FRAME_DURATION.get(system.upper(), 0.075)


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