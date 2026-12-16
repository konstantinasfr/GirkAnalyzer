#!/usr/bin/env python
"""Find bad frames in Amber NetCDF trajectory pieces (also ones named .mdcrd).

Amber writes binary NetCDF by default (ioutfm=1) whatever the file is called,
so 05_ProdN.mdcrd files are usually NetCDF. This script reads each piece
directly (no cpptraj, no MDAnalysis reader) and, frame by frame, checks:

  * the box (cell_lengths): missing, zero, NaN, or a jump vs. the previous frame;
  * coordinates: NaN/inf, |x| > 10000 A, atoms sitting at exactly (0,0,0);
  * the protein (needs --top): largest displacement of any protein atom since
    the previous frame (minimum image, flagged above 30 A). A real blow-up
    shows up here;
    a broken write shows up as zeros/NaN/bad box. The per-frame CSV always has
    the largest step and Rg, so you can look at them yourself.

It prints, for each piece, its frame count, the frame range it occupies in
the combined trajectory, and the first bad frame (if any), and writes a
per-frame CSV with --report.

Usage
-----
    python check_nc_pieces.py --top ./1/com_4fs.prmtop \\
        --nc ./1/traj/05_Prod1.mdcrd ./1/traj/05_Prod2.mdcrd ./1/traj/05_Prod3.mdcrd \\
             ./1/traj/05_Prod4.mdcrd ./1/traj/05_Prod5.mdcrd \\
        --report ./1/nc_check.csv

The combined protein.nc can be checked the same way (--nc ./1/protein.nc).
"""
import argparse
import csv
import warnings
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

HUGE = 1.0e4          # A
JUMP_PROTEIN = 30.0   # A between frames (minimum image): a flexible terminus can move ~10 A in 75 ps
BOX_JUMP = 0.05       # relative box change between consecutive frames


def protein_indices(top):
    if top is None:
        return None
    import MDAnalysis as mda
    u = mda.Universe(str(top), format="PRMTOP")
    return u.select_atoms("protein").indices


def check_piece(path, prot, global_start, writer, log=print):
    """Return dict with n_frames, first_bad (in-file frame), reasons."""
    path = Path(path)
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic[:3] != b"CDF":
        kind = "HDF5/NetCDF4" if magic == b"\x89HDF" else "not NetCDF (ASCII mdcrd?)"
        log(f"{path.name}: {kind}; magic={magic!r}. Skipped.")
        return {"n_frames": 0, "first_bad": None, "reasons": [kind]}

    try:
        nc = netcdf_file(str(path), "r", mmap=True)
    except Exception as e:                                         # truncated header etc.
        log(f"{path.name}: cannot open as NetCDF: {e}")
        return {"n_frames": 0, "first_bad": None, "reasons": [f"open failed: {e}"]}

    v = nc.variables
    X = v["coordinates"]
    n_frames, n_atoms = X.shape[0], X.shape[1]
    L = np.array(v["cell_lengths"][:]) if "cell_lengths" in v else None
    T = np.array(v["time"][:]) if "time" in v else None
    size = path.stat().st_size
    log(f"{path.name}: {n_frames} frames, {n_atoms} atoms, box={'yes' if L is not None else 'NO'}, "
        f"time {T[0]:.1f}-{T[-1]:.1f} ps" if T is not None and n_frames else
        f"{path.name}: {n_frames} frames, {n_atoms} atoms")

    first_bad, reasons = None, []
    prev_prot = prev_box = None
    for i in range(n_frames):
        try:
            c = np.asarray(X[i], dtype=np.float64)
        except Exception as e:                                     # file shorter than header says
            reasons.append(f"frame {i}: unreadable ({e}) - file truncated?")
            first_bad = i if first_bad is None else first_bad
            log(f"  ! frame {i}: unreadable ({e}); file size {size} bytes - truncated?")
            break
        finite = np.isfinite(c).all(axis=1)
        n_nan = int((~finite).sum())
        n_huge = int((np.abs(np.where(np.isfinite(c), c, 0)) > HUGE).any(axis=1).sum())
        n_zero = int((c == 0).all(axis=1).sum())
        box = L[i] if L is not None else None
        box_bad = box is None or not np.all(np.isfinite(box)) or not np.all(box > 0)
        box_jump = (not box_bad and prev_box is not None
                    and np.max(np.abs(box - prev_box) / prev_box) > BOX_JUMP)
        dmax = rg = np.nan
        if prot is not None:
            p = c[prot]
            if np.isfinite(p).all():
                rg = float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))
                if prev_prot is not None:
                    d = p - prev_prot
                    if not box_bad:                                # ignore periodic wrapping jumps
                        d -= box[:3] * np.round(d / box[:3])
                    dmax = float(np.sqrt((d ** 2).sum(1)).max())
                prev_prot = p
        why = []
        if n_nan:
            why.append(f"{n_nan} NaN atoms")
        if n_huge:
            why.append(f"{n_huge} atoms beyond {HUGE:g} A")
        if n_zero > 1:
            why.append(f"{n_zero} atoms at (0,0,0)")
        if box_bad:
            why.append(f"bad box {None if box is None else np.round(box, 3).tolist()}")
        if box_jump:
            why.append(f"box jump {np.round(prev_box, 2).tolist()} -> {np.round(box, 2).tolist()}")
        if np.isfinite(dmax) and dmax > JUMP_PROTEIN:
            why.append(f"protein atom moved {dmax:.1f} A in one frame")
        if why and first_bad is None:
            first_bad = i
            log(f"  ! FIRST BAD FRAME: {i} in file = frame {global_start + i} combined: "
                + "; ".join(why))
        if why and len(reasons) < 2000:
            reasons.append(f"frame {i}: " + "; ".join(why))
        if writer:
            writer.writerow([global_start + i, path.name, i,
                             f"{T[i]:.3f}" if T is not None else "",
                             *(np.round(box, 3).tolist() if box is not None else ["", "", ""]),
                             n_nan, n_huge, n_zero,
                             "" if np.isnan(dmax) else f"{dmax:.3f}",
                             "" if np.isnan(rg) else f"{rg:.3f}",
                             "; ".join(why)])
        if not box_bad:
            prev_box = box
    n_bad = sum(1 for r in reasons if r.startswith("frame"))
    if first_bad is None:
        log("  ok: no bad frames")
    else:
        log(f"  {n_bad} bad frames in this piece")
    del X, v
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        nc.close()
    return {"n_frames": n_frames, "first_bad": first_bad, "reasons": reasons}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nc", nargs="+", required=True, help="trajectory pieces, in order")
    ap.add_argument("--top", help="prmtop, enables the protein displacement / Rg checks")
    ap.add_argument("--report", help="per-frame CSV")
    a = ap.parse_args(argv)

    prot = protein_indices(a.top)
    fh = open(a.report, "w", newline="") if a.report else None
    w = csv.writer(fh) if fh else None
    if w:
        w.writerow(["frame", "file", "frame_in_file", "time_ps", "box_x", "box_y", "box_z",
                    "n_nan", "n_huge", "n_zero", "protein_max_step_A", "protein_rg_A", "problems"])
    g = 0
    summary = []
    try:
        for p in a.nc:
            r = check_piece(p, prot, g, w)
            summary.append((Path(p).name, g, r))
            g += r["n_frames"]
    finally:
        if fh:
            fh.close()

    print("\n" + "=" * 70 + "\nSUMMARY (combined frame numbers)\n" + "=" * 70)
    for name, start, r in summary:
        n = r["n_frames"]
        fb = r["first_bad"]
        state = "ok" if fb is None and n else (f"FIRST BAD at {start + fb} (frame {fb} of piece)"
                                               if fb is not None else "; ".join(r["reasons"]))
        print(f"  {name:28s} {start:6d} - {start + n - 1:6d}  ({n:5d} frames)  {state}")
    print(f"  total frames: {g}")
    if a.report:
        print(f"  per-frame CSV: {a.report}")



if __name__ == "__main__":
    main()
