#!/usr/bin/env python
"""Salvage ASCII Amber trajectories (.mdcrd) whose coordinates overflowed.

An ASCII mdcrd stores every coordinate in a fixed 8-character field (F8.3), so
it cannot hold values above 9999.999 or below -999.999 A. With iwrap=0, waters
and ions drift that far over a long run, and Amber writes them as '********'.
cpptraj/MDAnalysis then misread those frames (garbage coordinates, zero box).

This script reads the mdcrd pieces in order, turns every '********' into NaN,
keeps all other coordinates exactly, and:

  * prints a summary and writes a per-frame CSV of how many atoms were lost in
    each group (protein, K+, Cl-, water, other = lipids/PIP2/...);
  * lists every K+ that is ever lost, with the first frame it is lost in;
  * optionally (--out) writes an AMBER NetCDF with the lost atoms set to NaN.

It also reports the other ways a trajectory file breaks: a stray title line
between frames (from `cat`) is skipped, a truncated last frame is dropped, and
a frame with a malformed line ends the reading of that file (the frame layout
cannot be trusted after it).

Usage
-----
Report only (run this first; it does not write a trajectory):

    python salvage_mdcrd.py --top RUN1/com_4fs.prmtop \\
        --mdcrd RUN1/traj/05_Prod1.mdcrd RUN1/traj/05_Prod2.mdcrd ... \\
        --report RUN1/salvage_report.csv

Report and write a salvaged NetCDF:

    python salvage_mdcrd.py --top ... --mdcrd ... --report ... \\
        --out RUN1/protein_salvaged.nc

Reading the result
------------------
If no K+ and no protein atom is ever NaN, the ion/permeation analysis can be
run on the salvaged trajectory. Lost waters are then the only loss: those
waters are > 1000 A from the origin in unwrapped coordinates, but after
periodic wrapping they could be anywhere in the box, so water analyses are
not reliable from the first frame where water is lost.

If K+ are lost, ion results from those frames are biased: a lost K+ can be in
or near the pore once wrapped, and the analysis would not see it. Use only the
frames before the first lost K+, or regenerate the segment (see the README
notes printed at the end of the report).

NaN coordinates can make MDAnalysis distance searches (around, capped_distance,
PBC wrapping) fail or return NaN, so select frames/atoms accordingly.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

FIELD = 8          # F8.3
PER_LINE = 10      # 10 values per line
LINE_LEN = FIELD * PER_LINE

WATER = ("WAT", "HOH", "SOL", "TIP3", "TIP3P", "TIP4", "TP3", "SPC", "OPC")
POTASSIUM = ("K+", "K")
CHLORIDE = ("Cl-", "CL", "CLA", "CL-")


class BinaryTrajectoryError(Exception):
    """The file is a binary NetCDF trajectory, not ASCII mdcrd."""


class FrameLayout:
    """Byte layout of the coordinate block of one frame."""

    def __init__(self, n_atoms):
        self.n_atoms = n_atoms
        self.n_values = 3 * n_atoms
        self.n_lines = math.ceil(self.n_values / PER_LINE)
        self.last_len = FIELD * (self.n_values - PER_LINE * (self.n_lines - 1))


def _is_numeric_line(line):
    """True if a line holds only fixed-width numbers or overflow stars."""
    body = line.rstrip(b"\r\n")
    return len(body) > 0 and all(c in b" 0123456789.-*+" for c in body)


def parse_fields(buf, n_values):
    """Convert n_values 8-char fields to float64; '********' and blanks -> NaN.

    Returns (values, n_overflow).
    """
    raw = np.frombuffer(buf, dtype="S8", count=n_values).copy()
    chars = raw.view(np.uint8).reshape(n_values, FIELD)
    overflow = (chars == ord("*")).any(axis=1)
    blank = (chars == ord(" ")).all(axis=1)
    bad = overflow | blank
    if bad.any():
        raw[bad] = b"     nan"
    return raw.astype(np.float64), int(overflow.sum())


def iter_mdcrd(path, n_atoms, log):
    """Yield (frame_in_file, coords (n_atoms, 3), box (6,) or None, n_overflow).

    Problems (stray title lines, truncated frames, malformed lines) are passed
    to log(message) and the affected frame is skipped.
    """
    lay = FrameLayout(n_atoms)
    full = LINE_LEN
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic[:3] == b"CDF" or magic == b"\x89HDF":
            raise BinaryTrajectoryError(
                f"{path} is a binary NetCDF file (Amber ioutfm=1), not ASCII mdcrd. "
                f"It cannot overflow; use check_nc_pieces.py on it instead.")
        f.seek(0)
        f.readline()                                  # title
        frame = 0
        while True:
            # ---- coordinate block --------------------------------------
            first = f.readline()
            if not first:
                return
            if not _is_numeric_line(first):
                log(f"{path.name}: non-numeric line before frame {frame} skipped "
                    f"(stray title from cat?): {first[:60]!r}")
                continue
            lines = [first]
            for _ in range(lay.n_lines - 1):
                ln = f.readline()
                if not ln:
                    break
                lines.append(ln)
            if len(lines) < lay.n_lines:
                log(f"{path.name}: truncated frame {frame} at end of file "
                    f"({len(lines)}/{lay.n_lines} lines) dropped")
                return
            bodies = [ln.rstrip(b"\r\n") for ln in lines]
            ok = all(len(b) == full for b in bodies[:-1]) and len(bodies[-1]) == lay.last_len
            if not ok:
                bad_i = next((i for i, b in enumerate(bodies[:-1]) if len(b) != full),
                             lay.n_lines - 1)
                log(f"{path.name}: frame {frame} malformed (line {bad_i} of the frame has "
                    f"{len(bodies[bad_i])} chars, expected {full}); the frame layout is "
                    f"lost from here, so the rest of this file is skipped")
                return
            values, n_over = parse_fields(b"".join(bodies), lay.n_values)
            coords = values.reshape(n_atoms, 3)

            # ---- optional box line -------------------------------------
            box = None
            pos = f.tell()
            ln = f.readline()
            body = ln.rstrip(b"\r\n")
            if len(body) in (3 * FIELD, 6 * FIELD) and _is_numeric_line(ln) and len(body) != full:
                n = len(body) // FIELD
                vals, _ = parse_fields(body, n)
                box = np.array(list(vals[:3]) + ([90.0, 90.0, 90.0] if n == 3 else list(vals[3:6])))
            else:
                f.seek(pos)
            yield frame, coords, box, n_over
            frame += 1


def read_prmtop_groups(top):
    """Atom groups from the topology: dict name -> index array, and the Universe."""
    import MDAnalysis as mda
    u = mda.Universe(str(top), format="PRMTOP")
    return u, atom_groups(u)


def atom_groups(u):
    sel = {
        "protein": "protein",
        "K": "resname " + " ".join(POTASSIUM),
        "Cl": "resname " + " ".join(CHLORIDE),
        "water": "resname " + " ".join(WATER),
    }
    groups = {k: u.select_atoms(s).indices for k, s in sel.items()}
    used = np.zeros(u.atoms.n_atoms, bool)
    for idx in groups.values():
        used[idx] = True
    groups["other"] = np.where(~used)[0]
    return groups


def make_writer(u, out):
    """Return (write(coords, box, time), close())."""
    from MDAnalysis.coordinates.memory import MemoryReader
    from MDAnalysis.coordinates.TRJ import NCDFWriter

    n = u.atoms.n_atoms
    u.load_new(np.zeros((1, n, 3), dtype=np.float32), format=MemoryReader)
    w = NCDFWriter(str(out), n_atoms=n)

    def write(coords, box, time):
        ts = u.trajectory.ts
        ts.positions = coords.astype(np.float32)
        ts.dimensions = box if box is not None else None
        ts.time = time
        w.write(u.atoms)

    return write, w.close


def run(top, mdcrd_files, report=None, out=None, dt_ps=None, max_frames=None,
        universe=None, log=print):
    if universe is None:
        u, groups = read_prmtop_groups(top)
    else:
        u, groups = universe, atom_groups(universe)
    n_atoms = u.atoms.n_atoms
    names = ["protein", "K", "Cl", "water", "other"]
    log(f"Topology: {n_atoms} atoms - " +
        ", ".join(f"{k} {len(groups[k])}" for k in names))

    K_idx = groups["K"]
    K_resids = u.atoms[K_idx].resids if len(K_idx) else np.array([], int)
    K_first_lost = {}                                  # resid -> global frame
    first_nan = {k: None for k in names + ["any"]}
    max_nan = {k: 0 for k in names}
    no_box = []
    per_file = []
    notes = []

    def note(msg):
        notes.append(msg)
        log("  ! " + msg)

    writer = close = None
    if out:
        writer, close = make_writer(u, out)

    fh = open(report, "w", newline="") if report else None
    cw = None
    if fh:
        cw = csv.writer(fh)
        cw.writerow(["frame", "file", "frame_in_file", "n_overflow_fields"] +
                    [f"nan_{k}" for k in names] + ["box_x", "box_y", "box_z"])

    g = 0
    try:
        for path in mdcrd_files:
            path = Path(path)
            start = g
            log(f"Reading {path} ...")
            for fi, coords, box, n_over in iter_mdcrd(path, n_atoms, note):
                nan_atom = np.isnan(coords).any(axis=1)
                counts = {k: int(nan_atom[groups[k]].sum()) for k in names}
                for k in names:
                    if counts[k]:
                        max_nan[k] = max(max_nan[k], counts[k])
                        if first_nan[k] is None:
                            first_nan[k] = g
                if nan_atom.any() and first_nan["any"] is None:
                    first_nan["any"] = g
                if counts["K"]:
                    for r in K_resids[nan_atom[K_idx]]:
                        K_first_lost.setdefault(int(r), g)
                if box is None or not np.all(box[:3] > 0):
                    no_box.append(g)
                if cw:
                    b = box[:3] if box is not None else [np.nan] * 3
                    cw.writerow([g, path.name, fi, n_over] + [counts[k] for k in names] +
                                [f"{x:.3f}" for x in b])
                if writer:
                    writer(coords, box, g * dt_ps if dt_ps else float(g))
                g += 1
                if max_frames and g >= max_frames:
                    break
            per_file.append((path.name, start, g - 1, g - start))
            if max_frames and g >= max_frames:
                break
    finally:
        if fh:
            fh.close()
        if close:
            close()

    # ------------------------------------------------------------- summary
    log("\n" + "=" * 70)
    log("SALVAGE SUMMARY")
    log("=" * 70)
    for name, a, b, n in per_file:
        log(f"  {name:30s} frames {a:6d} - {b:6d}  ({n} frames)")
    log(f"  total frames read: {g}")
    log("")
    if first_nan["any"] is None:
        log("  No overflowed ('********') or blank coordinates found.")
        log("  -> Overflow is NOT the cause; look at the mdout energies for a real blow-up.")
    else:
        log(f"  First frame with any lost atom: {first_nan['any']}")
        for k in names:
            f0 = first_nan[k]
            log(f"    {k:8s} first lost at frame {f0 if f0 is not None else '-':>6}   "
                f"max lost in one frame: {max_nan[k]}")
    if no_box:
        log(f"  Frames without a valid box: {len(no_box)} (first {no_box[:10]})")
    if notes:
        log(f"  File problems: {len(notes)} (see messages above)")
    log("")
    if K_first_lost:
        log(f"  K+ ever lost: {len(K_first_lost)} of {len(K_idx)}")
        for r, f0 in sorted(K_first_lost.items(), key=lambda x: x[1])[:50]:
            log(f"    K+ resid {r:6d} first lost at frame {f0}")
        log(f"  -> Ion results are reliable only for frames < {first_nan['K']}.")
    elif first_nan["any"] is not None:
        log("  No K+ was ever lost.")
        if first_nan["protein"] is None:
            log("  No protein atom was ever lost: ion/permeation analysis is salvageable.")
    if first_nan["water"] is not None:
        log(f"  Water analyses are unreliable from frame {first_nan['water']} on.")
    if out:
        log(f"\n  Salvaged NetCDF written: {out} (lost atoms = NaN)")
    if report:
        log(f"  Per-frame report: {report}")

    return {"frames": g, "first_nan": first_nan, "max_nan": max_nan,
            "K_first_lost": K_first_lost, "no_box": no_box, "notes": notes,
            "per_file": per_file}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", required=True, help="Amber prmtop")
    p.add_argument("--mdcrd", required=True, nargs="+",
                   help="ASCII trajectory pieces, in simulation order")
    p.add_argument("--report", help="per-frame CSV of lost-atom counts")
    p.add_argument("--out", help="write a salvaged AMBER NetCDF here (lost atoms = NaN)")
    p.add_argument("--dt-ps", type=float, default=None,
                   help="time between frames in ps, for the NetCDF time axis")
    p.add_argument("--max-frames", type=int, default=None,
                   help="stop after this many frames (quick test)")
    a = p.parse_args(argv)
    for m in a.mdcrd:
        if not Path(m).is_file():
            sys.exit(f"not found: {m}")
        with open(m, "rb") as fh:
            magic = fh.read(4)
        if magic[:3] == b"CDF" or magic == b"\x89HDF":
            sys.exit(f"{m} is a binary NetCDF trajectory (Amber ioutfm=1), not ASCII mdcrd: "
                     f"it cannot have '********' overflow. Use check_nc_pieces.py instead.")
    run(a.top, a.mdcrd, report=a.report, out=a.out, dt_ps=a.dt_ps, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
