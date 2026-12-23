"""
stop_forces.py
==============
Electrostatic force that pushes a permeating K+ off its stop and out of the cavity.

For every stop of every analysed permeating K+ (visits.csv of the site-chain analysis: nearest
Glu/Asp/Asn within 3.5 A for >= 2 analysed frames), the Coulomb force on the ion along the pore axis
is computed from protein.nc and split by where it comes from:

    K_cavity      the other K+ in the cavity (channel 2: SF bottom to Asn ring, r 15 A; not in the SF)
    K_filter      K+ in the selectivity filter (channel 1)
    K_other       every other K+ within the cutoff (reported, NOT in K_all or either total)
    Glu_ring      side chains of the four Glu-ring residues (Glu141 GIRK1 / Glu152 GIRK2)
    DN_ring       side chains of the four lower-ring residues (Asp173 GIRK1 / Asn184 GIRK2)
    protein_rest  all other protein atoms (backbone of the ring residues included)
    water_cavity  water molecules whose oxygen is in the cavity (same test as K_cavity), each frame
    water_other   all other water within the cutoff (reported, NOT in either total)
    Cl            Cl- (reported, NOT in either total)
    other         lipids, PIP2 and anything else (reported, NOT in either total)
    total_core    cavity K+ + filter K+ + Glu ring + lower ring + cavity water: the sources of interest
    total_protein total_core + the rest of the protein

    F = sum_j 332.0637 * q_K * q_j * (r_K - r_j) / |r_K - r_j|^3      (full vector, kcal/mol/A)

The full vector is summed per source in every frame; from it, in that frame, the axial component
(F . axis), the magnitude |F| and the part perpendicular to the axis are taken, then averaged over
the frames of the moment. Columns per source S (each group above, plus
K_all = cavity K+ + filter K+, rings = Glu + lower ring, total_core, total_protein):
    S        mean axial component (+ = out)
    S_mag    mean magnitude |F| (mean of per-frame magnitudes, not the magnitude of the mean)
    S_perp   mean magnitude of the component perpendicular to the pore axis
    S_x, S_y, S_z   mean lab-frame components

with prmtop partial charges, minimum-image vectors and a residue-based cutoff (a residue or water
molecule is included whole if any of its atoms is within --cutoff of the ion, so neutral molecules
are never cut in half). The axis runs from the bottom of the SF to the Asn ring, so POSITIVE = PUSHED
OUT OF THE CAVITY (towards the helix-bundle crossing), negative = held back towards the SF.
1 kcal/mol/A = 69.5 pN. This is the electrostatic force only (no van der Waals, no long-range PME
part); the cutoff check columns total_protein_c12 ... _c25 show how much total_protein depends on it.

MOMENTS (one row each)
    depart   the end of each stop: the last --window_ns before the ion left the residue
    mid      the middle of each stop, same window length (reference: the ion while it is held)
    exit     the last --window_ns before the ion left the cavity (end_2)
    escape   EVERY frame from the end of the ion's last stop to leaving the cavity; for an ion that
             never stopped (direct crossing, direct = 1), every frame from leaving the SF to leaving
             the cavity. One row per ion, the mean over those frames.
    move     EVERY frame from the end of a stop that is NOT the ion's last to the first frame of its next
             stop: a departure that is caught again, the counterpart of escape (a departure that gets
             out). One row per such departure, the mean over those frames.
    arrive   the last --window_ns before the first frame of the next stop, for the same departures: the
             counterpart of exit (the last --window_ns before leaving the cavity).
    launch   the FIRST --window_ns after the ion leaves EVERY stop (from the first used frame after the
             stop), cut short at the end of the trip (the first frame of the next stop, or end_2 after the
             last stop). Every launch starts at a residue, so launches that go on to leave the cavity
             (is_last = 1) and launches caught by the next residue (is_last = 0) can be compared from the
             same residue at the same load, before the trip's destination moves the ion.
PER-FRAME TRACE (stop_forces_frames_RUN<n>.csv.gz, next to the moments table): one row per analysed
ion per used frame, from leaving the SF (end_1) to leaving the cavity (end_2), with state (stop / trip),
visit, site, next_site, to_exit, load, n_sf, the axial force of every source and its x, y, z
components, and the water columns of that frame. Positions in every frame:
    axial_pos, radial_pos   the ion along the pore axis (A from the middle of the cavity, + = towards the HBC)
                            and its distance from the axis; ion_x, ion_y, ion_z lab coordinates (A)
    in_cavity, in_sf        whether the ion is inside the cavity cylinder / the SF this frame
    n_above, n_below        other cavity K+ above it (SF side) / below it (HBC side)
    nearest_k, nearest_cav_k   distance to the nearest other K+ (cavity or SF) / nearest other cavity K+
    cavity_k, filter_k      every other K+ in the cavity / in the SF as "resid:axial:radial:distance:x:y:z"
                            (A; distance = to this ion; x, y, z lab coordinates), ordered from the SF side down Any window (another length, another start, every frame
of every trip) can then be rebuilt from it without recomputing the forces.
POSITION: axial_pos is the ion's position along the pore axis at the moment's reference frame,
axial_pos_mean its mean over the frames of the moment and axial_pos_end at the last frame (A from the
middle of the cavity, + = towards the HBC; same 0 as the site-chain positions with the sign reversed).
WATER STRUCTURE (same frames): wcav_n cavity waters; wcav_dip their mean dipole direction along the
pore axis (cosine; +1 = the H atoms point out towards the HBC, -1 = towards the SF); wnear_above_n /
wnear_below_n cavity waters with O within 6 A of the ion, above it (SF side) / below it (HBC side), and
wnear_above_dip / wnear_below_dip their mean dipole direction; wshell_n waters with O within 3.5 A of
the ion (first hydration shell). A water hydrating the ion turns its O towards it: one above the ion then
has dip ~ -1, one below ~ +1.

Forces are averaged over the frames of the site-chain analysis inside the window (GIRK1/2: every 5th
frame of protein.nc, 0.375 ns apart; GIRK2: every frame, 0.4 ns), so the two channels are compared at
the same time resolution (--every_frame / step=1: every trajectory frame instead). `load` is the number of other K+ in the cavity at the moment itself (the last frame of
the window; the middle frame for `mid`; the first frame for `escape`, `move` and `launch`), `load_mean` its mean over the
frames, and `sf_count` (escape rows) the load when the ion left the SF, as in Table S11. Stops of GIRK1/2 come from the stride-5 analysis, so
stride-5 frame s is trajectory frame 5*s.

Only the ions of the site-chain analysis are used (events.csv / visits.csv of <residue>: ions that
entered the cavity after equilibration), the same as in Figs. 6-7 and Tables S6-S11.

USAGE: from main.py (python3 main.py --channel_type G12 --run_number 3 --stop_forces_only), or
standalone, one run at a time, on the machine with the trajectories:
    python3 analysis/stop_forces.py --system G12 --run 3 \
        --site_chain_dir /path/girk_analyser_results/G12/aggregated_site_chain/t3.5_d10_stride5
    python3 analysis/stop_forces.py --system G2 --run 0 \
        --site_chain_dir /path/girk_analyser_results/G2/aggregated_site_chain/t3.5_d2
Default --top/--traj are the paths main.py uses (jaguar/GIRK12_WT/RUN<n> or GIRK2_WT/RUN<n>,
com_4fs.prmtop + protein.nc). Output: <results>/<system>/RUN<n>/stop_forces/stop_forces_RUN<n>.csv and
stop_forces_frames_RUN<n>.csv.gz.
Pool the runs with aggregate_stop_forces.py.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COULOMB = 332.0637                 # kcal*A/(mol*e^2)
ION_SEL = "resname K+ K"
WATER_SEL = "resname WAT HOH TIP3 SOL"
CL_SEL = "resname Cl- CL CLA Cl"
BACKBONE = "name N CA C O H HA OXT H1 H2 H3"
WATER_O = "name O OW OH2"
GROUPS = ["K_cavity", "K_filter", "K_other", "Glu_ring", "DN_ring", "protein_rest", "water_cavity",
          "water_other", "Cl", "other"]
CUTOFF_CHECK = (12.0, 16.0, 20.0, 25.0)
NEAR, SHELL = 6.0, 3.5        # water near the ion (A, O-K+), first hydration shell (A, O-K+)
WATER_COLS = ["wcav_n", "wcav_dip", "wnear_above_n", "wnear_below_n", "wnear_above_dip", "wnear_below_dip",
              "wshell_n"]
CORE = ["K_cavity", "K_filter", "Glu_ring", "DN_ring", "water_cavity"]      # K_other: reported only
PROTEIN = CORE + ["protein_rest"]
IN_PROTEIN_TOTAL = np.array([g in PROTEIN for g in GROUPS])
# reported sources: every group, plus combinations (summed as vectors in each frame)
COMBOS = {"K_all": ["K_cavity", "K_filter"], "rings": ["Glu_ring", "DN_ring"],
          "total_core": CORE, "total_protein": PROTEIN}
OUT = GROUPS + list(COMBOS)
MIX = np.array([[float(g == o) for g in GROUPS] if o in GROUPS else [float(g in COMBOS[o]) for g in GROUPS]
                for o in OUT])                       # (n_out, n_groups)

ROOT = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina"
SYSTEMS = {   # residue numbers (topology resids) as in main.py
    "G12": dict(sf_up=[106, 431, 755, 1080], sf_low=[101, 426, 750, 1075],
                glu=[99, 424, 748, 1073], asn=[131, 456, 780, 1105],
                dt=0.075, stride=5, traj_dir=f"{ROOT}/jaguar/GIRK12_WT/RUN{{run}}"),
    "G2": dict(sf_up=[105, 433, 761, 1089], sf_low=[100, 428, 756, 1084],
               glu=[98, 426, 754, 1082], asn=[130, 458, 786, 1114],
               dt=0.4, stride=1, traj_dir=f"{ROOT}/jaguar/GIRK2_WT/RUN{{run}}"),
}


# ----------------------------------------------------------------------------------------------
# geometry (same definitions as analysis/channels.py, used by the site-chain analysis)
# ----------------------------------------------------------------------------------------------
def _ca(u, resids):
    """The CA atom of each residue, as Channel._ca_atoms."""
    return u.atoms[[u.select_atoms(f"resid {r} and name CA")[0].index for r in resids]]


class Cylinder:
    """Channel(u, upper, lower, num, radius) of analysis/channels.py, vectorised."""

    def __init__(self, u, upper, lower, num, radius):
        self.up, self.low = _ca(u, upper), _ca(u, lower)
        self.num, self.radius = num, radius

    def update(self):
        a, b = self.up.center_of_mass().copy(), self.low.center_of_mass().copy()
        if self.num == 2:
            a[2] -= 3
            b[2] -= 3
        elif self.num == 1:
            b[2] -= 3
        v = b - a
        self.length = np.linalg.norm(v)
        self.axis = v / self.length                   # upper -> lower: out of the SF, towards the HBC
        self.center = (a + b) / 2

    def inside(self, pos):
        rel = pos - self.center
        ax = rel @ self.axis
        rad = np.linalg.norm(rel - ax[:, None] * self.axis, axis=1)
        return (rad <= self.radius) & (np.abs(ax) <= self.length / 2)


def minimum_image(d, box):
    if box is None or not np.all(np.asarray(box[:3]) > 0):
        return d                                       # no box in the trajectory: plain vectors
    try:
        from MDAnalysis.lib.distances import minimize_vectors
        return minimize_vectors(d.astype(np.float32), box.astype(np.float32)).astype(np.float64)
    except Exception:                                  # orthorhombic fallback
        L = np.asarray(box[:3], dtype=np.float64)
        return d - L * np.round(d / L)


def force_vectors(i, pos, q, box, axis, res_start, res_of_atom, group, n_groups, cutoffs):
    """Full Coulomb force vector on atom i from every residue within each cutoff.

    Returns the per-group force vectors (n_groups, 3) at the main cutoff (cutoffs[0]) and, at each
    cutoff, the axial component of the total over the groups of total_protein.
    Residue-based: a residue counts whole if any of its atoms is within the cutoff.
    """
    d = minimum_image(pos - pos[i], box)              # from the ion to each atom
    r = np.sqrt((d * d).sum(axis=1))
    r[i] = np.inf
    r_res = np.minimum.reduceat(r, res_start)          # closest atom of each residue
    r_res_atom = r_res[res_of_atom]
    fv = np.zeros((len(r), 3))
    ok = np.isfinite(r) & (r_res_atom <= max(cutoffs))
    # force on i from j: k q_i q_j (r_i - r_j)/r^3 = -k q_i q_j d/r^3
    fv[ok] = (-COULOMB * q[i] * q[ok] / r[ok] ** 3)[:, None] * d[ok]
    main = r_res_atom <= cutoffs[0]
    vecs = np.stack([np.bincount(group, weights=np.where(main, fv[:, c], 0.0), minlength=n_groups)
                     for c in range(3)], axis=1)
    fa = fv @ axis
    keep = IN_PROTEIN_TOTAL[group]
    totals = [float(fa[keep & (r_res_atom <= c)].sum()) for c in cutoffs]
    return vecs, totals


# ----------------------------------------------------------------------------------------------
def moments_for_run(events, visits, run, stride, dt, window_ns, step=None):
    """List of moments: dict with frames (trajectory), ref frame and labels.

    step: trajectory frames between the frames used. Default = stride, i.e. only the frames of the
    site-chain analysis (G12: every 5th frame, 0.375 ns; G2: every frame, 0.4 ns), so both channels
    are averaged at the same time resolution. step=1 uses every trajectory frame.
    """
    step = int(step or stride)
    w = max(0, int(round(window_ns / (dt * step)))) * step     # window length in trajectory frames
    ev = events[events.run == run]
    vi = visits[visits.run == run]
    last = vi.groupby("event").visit.max()
    start_of = {(int(v.event), int(v.visit)): int(v.start) for v in vi.itertuples()}
    end2_of = {int(e.event): int(e.end_2) for e in ev.itertuples()}
    out = []
    for v in vi.itertuples():
        f0, f1 = int(v.start) * stride, int(v.end) * stride
        mid = int(round((v.start + v.end) / 2)) * stride
        base = dict(event=int(v.event), ion_id=int(v.ion_id), visit=int(v.visit), site=v.site,
                    ring=v.ring, next_site=v.next_site, is_last=int(v.visit == last[v.event]),
                    stop_ns=(v.end - v.start + 1) * stride * dt)
        out.append(dict(base, moment="depart", ref=f1, frames=list(range(max(f0, f1 - w), f1 + 1, step))))
        a = max(f0, mid - (w // step // 2) * step)
        out.append(dict(base, moment="mid", ref=mid, frames=list(range(a, min(f1, a + w) + 1, step))))
        # move: a departure that does NOT leave the cavity; from the first used frame after this stop to
        # the first frame of the next stop (as escape runs to end_2), every used frame in between
        nxt = start_of.get((int(v.event), int(v.visit) + 1))
        # launch: the first window after leaving this stop, up to the end of the trip (next stop or end_2)
        trip_end = nxt * stride if nxt is not None else (end2_of[int(v.event)] * stride
                                                          if int(v.event) in end2_of else None)
        if trip_end is not None and trip_end > f1:
            a = min(f1 + step, trip_end)
            out.append(dict(base, moment="launch", ref=a, frames=list(range(a, min(a + w, trip_end) + 1, step))))
        if nxt is not None:
            b = nxt * stride
            a = min(f1 + step, b)
            out.append(dict(base, moment="move", ref=a, frames=list(range(a, b + 1, step))))
            # arrive: the last window before the first frame of the next stop (the counterpart of exit,
            # the last window before end_2); may reach back into this stop when the move is short
            out.append(dict(base, moment="arrive", ref=b, frames=list(range(max(0, b - w), b + 1, step))))
    for e in ev.itertuples():
        f = int(e.end_2) * stride
        out.append(dict(event=int(e.event), ion_id=int(e.ion_id), visit=-1, site="", ring="",
                        next_site="", is_last=0, stop_ns=np.nan, moment="exit", ref=f,
                        frames=list(range(max(0, f - w), f + 1, step))))
        # escape: from the end of the last stop (or from leaving the SF, if the ion never stopped)
        # to leaving the cavity; every used frame in between
        direct = e.event not in last.index
        if direct:
            a = int(e.end_1) * stride
        else:
            stop = vi[(vi.event == e.event) & (vi.visit == last[e.event])].iloc[0]
            a = int(stop.end) * stride + step                # the first used frame after the stop
        a = min(a, f)
        out.append(dict(event=int(e.event), ion_id=int(e.ion_id), visit=-1, site="", ring="",
                        next_site="Exit", is_last=0, stop_ns=np.nan, moment="escape", ref=a,
                        frames=list(range(a, f + 1, step)), direct=int(direct),
                        sf_count=getattr(e, "sf_count", np.nan)))
    return out


TRACE_LABELS = ["state", "visit", "site", "next_site", "to_exit"]


def per_frame_traces(events, visits, run, stride, step, n_traj):
    """Every used frame of every analysed ion from end_1 to end_2, labelled by what the ion is doing:
    state      "stop" (inside a stop of visits.csv) or "trip" (between stops, before the first, after the last)
    visit      the stop the ion is in (stop) or last left (trip); -1 before its first stop
    site       that stop's residue (e.g. E152.2a); "SF" before the first stop
    next_site  the residue of the next stop, or "Exit" if none follows
    to_exit    1 if no further stop follows (the ion's next move is out of the cavity)"""
    step = int(step or stride)
    ev = events[events.run == run]
    vi = visits[visits.run == run].sort_values(["event", "visit"])
    out = []
    for e in ev.itertuples():
        st = vi[vi.event == e.event]
        starts, ends = st.start.to_numpy() * stride, st.end.to_numpy() * stride
        sites, nums = st.site.astype(str).to_numpy(), st.visit.to_numpy()
        frames = [f for f in range(int(e.end_1) * stride, int(e.end_2) * stride + 1, step) if 0 <= f < n_traj]
        lab = {c: [] for c in TRACE_LABELS}
        for f in frames:
            k = int(np.searchsorted(starts, f, side="right")) - 1     # last stop that started at or before f
            inside = k >= 0 and f <= ends[k]
            nxt = k + 1
            lab["state"].append("stop" if inside else "trip")
            lab["visit"].append(int(nums[k]) if k >= 0 else -1)
            lab["site"].append(sites[k] if k >= 0 else "SF")
            lab["next_site"].append(sites[nxt] if nxt < len(sites) else "Exit")
            lab["to_exit"].append(int(nxt >= len(sites)))
        out.append(dict(event=int(e.event), ion_id=int(e.ion_id), frames=frames, **lab))
    return out


def run_stop_forces(u, cfg, events, visits, run, window_ns=0.75, cutoff=20.0, progress=True, step=None,
                    per_frame=True):
    """One row per moment; `u` is an MDAnalysis Universe of protein.nc with prmtop charges.
    Returns (moments table, per-frame table); the per-frame table is empty if per_frame is False."""
    ions = u.select_atoms(ION_SEL)
    ion_index = {int(a.resid): int(a.index) for a in ions}
    q = u.atoms.charges.astype(np.float64)
    # static groups
    gidx = {g: k for k, g in enumerate(GROUPS)}
    group = np.full(len(u.atoms), gidx["other"], dtype=np.int64)
    prot = u.select_atoms("protein")
    group[prot.indices] = gidx["protein_rest"]
    ring_sc = lambda rs: u.select_atoms(f"protein and resid {' '.join(map(str, rs))} and not ({BACKBONE})")
    group[ring_sc(cfg["glu"]).indices] = gidx["Glu_ring"]
    group[ring_sc(cfg["asn"]).indices] = gidx["DN_ring"]
    wat = u.select_atoms(WATER_SEL)
    group[wat.indices] = gidx["water_other"]
    wat_o = wat.select_atoms(WATER_O)
    group[u.select_atoms(CL_SEL).indices] = gidx["Cl"]
    group[ions.indices] = gidx["K_other"]
    res_start = np.array([r.atoms.indices[0] for r in u.residues])
    if np.any(np.diff(res_start) <= 0) or res_start[0] != 0:
        raise SystemExit("atoms are not ordered by residue; residue-based cutoff needs contiguous residues")
    res_of_atom = u.atoms.resindices
    print(f"  atoms {len(u.atoms)}, total charge {q.sum():+.3f} e, K+ {len(ions)}, "
          f"water atoms {len(wat)} ({len(wat_o)} molecules), protein atoms {len(prot)}, "
          f"Glu-ring sc {(group == gidx['Glu_ring']).sum()}, lower-ring sc {(group == gidx['DN_ring']).sum()}, "
          f"other atoms {(group == gidx['other']).sum()}")
    if len(wat) == 0:
        print("  WARNING: no water found in this trajectory: the water terms will be zero")
    elif len(wat_o) != wat.n_residues:
        raise SystemExit(f"found {len(wat_o)} water oxygens for {wat.n_residues} water molecules; "
                         f"check WATER_O ({WATER_O})")
    wat_res = wat.resindices
    # water dipoles: mu = sum_j q_j (r_j - r_O) over each molecule (O -> H direction)
    w_local = np.full(u.atoms.n_residues, -1, dtype=np.int64)
    w_local[wat_o.resindices] = np.arange(len(wat_o))
    w_of_atom = w_local[wat_res]                       # molecule index of every water atom
    q_wat = q[wat.indices]

    ch1 = Cylinder(u, cfg["sf_up"], cfg["sf_low"], 1, 2.5)
    ch2 = Cylinder(u, cfg["sf_low"], cfg["asn"], 2, 15.0)
    step = int(step or cfg["stride"])
    print(f"  frames used: every {step} trajectory frame(s), {cfg['dt'] * step:g} ns apart")
    moments = moments_for_run(events, visits, run, cfg["stride"], cfg["dt"], window_ns, step)
    n_traj = len(u.trajectory)
    by_frame = {}
    for k, m in enumerate(moments):
        m["frames"] = [f for f in m["frames"] if 0 <= f < n_traj]
        for f in m["frames"]:
            by_frame.setdefault(f, []).append(k)
    cutoffs = (cutoff,) + tuple(c for c in CUTOFF_CHECK if c != cutoff)
    acc = [dict(vec=np.zeros((len(OUT), 3)), ax=np.zeros(len(OUT)), mag=np.zeros(len(OUT)),
                perp=np.zeros(len(OUT)), tot=np.zeros(len(cutoffs)), n=0, load=0,
                w=dict.fromkeys(("cav", "cav_cos", "ab", "be", "ab_cos", "be_cos", "shell"), 0.0))
           for _ in moments]
    load, zpos, zsum, zend = {}, {}, {}, {}
    # per-frame trace of every analysed ion: every used frame from leaving the SF (end_1) to leaving the
    # cavity (end_2), so any window can be rebuilt later without rerunning (stop_forces_frames_RUN<n>.csv.gz)
    traces = per_frame_traces(events, visits, run, cfg["stride"], step, n_traj) if per_frame else []
    trace_by_frame = {}
    for t, tr in enumerate(traces):
        for j, f in enumerate(tr["frames"]):
            trace_by_frame.setdefault(f, []).append((t, j))
    frame_rows = []
    frames = sorted(set(by_frame) | set(trace_by_frame))
    it = frames
    if progress:
        try:
            from tqdm import tqdm
            it = tqdm(frames, desc=f"RUN{run} forces", unit="frame")
        except ImportError:
            pass
    if frames and u.trajectory[frames[0]].dimensions is None:
        print("  note: the trajectory has no box: plain distances, no periodic images (fine for a K+ in the "
              "cavity, at the middle of the system)")
    for f in it:
        ts = u.trajectory[f]
        ch1.update(); ch2.update()
        pos = u.atoms.positions.astype(np.float64)
        ipos = pos[ions.indices]
        in_sf = ch1.inside(ipos)
        in_cav = ch2.inside(ipos) & ~in_sf
        g = group.copy()
        g[ions.indices[in_cav]] = gidx["K_cavity"]
        g[ions.indices[in_sf]] = gidx["K_filter"]
        if len(wat_o):                                  # whole water molecule by its oxygen
            opos = pos[wat_o.indices]
            cav_res = np.zeros(u.atoms.n_residues, dtype=bool)
            cav_res[wat_o.resindices[ch2.inside(opos) & ~ch1.inside(opos)]] = True
            g[wat.indices[cav_res[wat_res]]] = gidx["water_cavity"]
            in_cav_w = cav_res[wat_o.resindices]                    # per molecule
            rel = pos[wat.indices] - opos[w_of_atom]
            mu = np.stack([np.bincount(w_of_atom, weights=q_wat * rel[:, c], minlength=len(wat_o))
                           for c in range(3)], axis=1)
            nmu = np.linalg.norm(mu, axis=1)
            cos_ax = np.divide(mu @ ch2.axis, nmu, out=np.zeros(len(nmu)), where=nmu > 0)  # + = H's point out
        cache = {}
        # every K+ position along the pore axis and from it (A from the middle of the cavity, + = towards the HBC)
        k_rel = ipos - ch2.center
        k_ax = k_rel @ ch2.axis
        k_rad = np.linalg.norm(k_rel - k_ax[:, None] * ch2.axis, axis=1)
        k_ids = ions.resids

        def on_ion(ion_id):
            """Everything about one ion in this frame, computed once however many moments use it."""
            if ion_id in cache:
                return cache[ion_id]
            i = ion_index[ion_id]
            vecs, tots = force_vectors(i, pos, q, ts.dimensions, ch2.axis, res_start, res_of_atom,
                                       g, len(GROUPS), cutoffs)
            v = MIX @ vecs                              # (n_out, 3) in this frame
            fa = v @ ch2.axis
            fm = np.linalg.norm(v, axis=1)
            r = dict(v=v, fa=fa, fm=fm, perp=np.sqrt(np.maximum(fm ** 2 - fa ** 2, 0.0)), tots=tots,
                     n_other=int((in_cav & (ions.indices != i)).sum()), n_sf=int(in_sf.sum()),
                     z=float((pos[i] - ch2.center) @ ch2.axis), w=None)
            if trace_by_frame.get(f):                   # positions of the ion and of every other K+ (trace only)
                j = int(np.flatnonzero(ions.indices == i)[0])
                dist = minimum_image(ipos - pos[i], ts.dimensions)
                dist = np.sqrt((dist * dist).sum(axis=1))
                others = np.arange(len(ions)) != j
                cav_o, sf_o = in_cav & others, in_sf & others
                fmt = lambda sel: ";".join((f"{int(k_ids[x])}:{k_ax[x]:.1f}:{k_rad[x]:.1f}:{dist[x]:.1f}:"
                                            f"{ipos[x, 0]:.1f}:{ipos[x, 1]:.1f}:{ipos[x, 2]:.1f}")
                                           for x in np.flatnonzero(sel)[np.argsort(k_ax[sel])])
                near = dist[cav_o | sf_o]
                r.update(pos=dict(
                    ion_x=round(float(pos[i, 0]), 2), ion_y=round(float(pos[i, 1]), 2), ion_z=round(float(pos[i, 2]), 2),
                    radial_pos=round(float(k_rad[j]), 2), in_cavity=int(in_cav[j]), in_sf=int(in_sf[j]),
                    n_above=int((cav_o & (k_ax < k_ax[j])).sum()), n_below=int((cav_o & (k_ax >= k_ax[j])).sum()),
                    nearest_k=round(float(near.min()), 2) if len(near) else np.nan,
                    nearest_cav_k=round(float(dist[cav_o].min()), 2) if cav_o.any() else np.nan,
                    cavity_k=fmt(cav_o), filter_k=fmt(sf_o)))
            if len(wat_o):
                dO = opos - pos[i]
                rO = np.sqrt((dO * dO).sum(axis=1))
                zO = dO @ ch2.axis                             # < 0: water above the ion (towards the SF)
                ab = in_cav_w & (rO <= NEAR) & (zO < 0)
                be = in_cav_w & (rO <= NEAR) & (zO >= 0)
                r["w"] = dict(cav=in_cav_w.sum(), cav_cos=cos_ax[in_cav_w].sum(), ab=ab.sum(),
                              ab_cos=cos_ax[ab].sum(), be=be.sum(), be_cos=cos_ax[be].sum(),
                              shell=(rO <= SHELL).sum())
            cache[ion_id] = r
            return r

        for k in by_frame.get(f, []):
            m = moments[k]
            r = on_ion(m["ion_id"])
            acc[k]["vec"] += r["v"]
            acc[k]["ax"] += r["fa"]
            acc[k]["mag"] += r["fm"]
            acc[k]["perp"] += r["perp"]
            acc[k]["tot"] += r["tots"]
            acc[k]["n"] += 1
            if r["w"] is not None:
                for key, val in r["w"].items():
                    acc[k]["w"][key] += val
            acc[k]["load"] += r["n_other"]
            zsum[k] = zsum.get(k, 0.0) + r["z"]
            zend[k] = r["z"]                                # frames run in order: the last one stays
            if f == m["ref"]:
                load[k] = r["n_other"]
                zpos[k] = r["z"]
        for t, j in trace_by_frame.get(f, []):
            tr = traces[t]
            r = on_ion(tr["ion_id"])
            row = dict(run=run, event=tr["event"], ion_id=tr["ion_id"], frame=f, frame_step=step,
                       **{c: tr[c][j] for c in TRACE_LABELS},
                       load=r["n_other"], n_sf=r["n_sf"], axial_pos=round(r["z"], 3), **r.get("pos", {}))
            for o, name in enumerate(OUT):
                row[name] = round(float(r["fa"][o]), 3)
            for o, name in enumerate(OUT):
                for c, xyz in enumerate("xyz"):
                    row[f"{name}_{xyz}"] = round(float(r["v"][o, c]), 3)
            w = r["w"]
            if w is not None:
                ratio = lambda x, y: round(float(x / y), 3) if y > 0 else np.nan
                row.update(wcav_n=int(w["cav"]), wcav_dip=ratio(w["cav_cos"], w["cav"]),
                           wnear_above_n=int(w["ab"]), wnear_below_n=int(w["be"]),
                           wnear_above_dip=ratio(w["ab_cos"], w["ab"]), wnear_below_dip=ratio(w["be_cos"], w["be"]),
                           wshell_n=int(w["shell"]))
            frame_rows.append(row)
    rows = []
    for k, m in enumerate(moments):
        a = acc[k]
        if a["n"] == 0:
            continue
        row = {key: m[key] for key in ("event", "ion_id", "visit", "site", "ring", "next_site",
                                       "is_last", "stop_ns", "moment")}
        row.update(run=run, ref_frame=m["ref"], n_frames=a["n"], frame_step=step, k_other_in_totals=0,
                   duration_ns=round(a["n"] * cfg["dt"] * step, 4),
                   load=load.get(k, np.nan), load_mean=round(a["load"] / a["n"], 3),
                   axial_pos=zpos.get(k, np.nan),
                   axial_pos_mean=round(zsum[k] / a["n"], 3) if k in zsum else np.nan,
                   axial_pos_end=round(zend[k], 3) if k in zend else np.nan, direct=m.get("direct", np.nan),
                   sf_count=m.get("sf_count", np.nan))
        n = a["n"]
        for o, name in enumerate(OUT):
            row[name] = round(float(a["ax"][o] / n), 4)                  # axial, + = out
        for o, name in enumerate(OUT):
            row[f"{name}_mag"] = round(float(a["mag"][o] / n), 4)        # mean |F|
            row[f"{name}_perp"] = round(float(a["perp"][o] / n), 4)      # mean |F perpendicular to axis|
            for c, xyz in enumerate("xyz"):
                row[f"{name}_{xyz}"] = round(float(a["vec"][o, c] / n), 4)   # mean lab-frame component
        for c, t in zip(cutoffs, a["tot"] / a["n"]):
            row[f"total_protein_c{c:g}"] = round(float(t), 4)
        w = a["w"]
        ratio = lambda x, y: round(float(x / y), 4) if y > 0 else np.nan
        row.update(wcav_n=round(w["cav"] / n, 3), wcav_dip=ratio(w["cav_cos"], w["cav"]),
                   wnear_above_n=round(w["ab"] / n, 3), wnear_below_n=round(w["be"] / n, 3),
                   wnear_above_dip=ratio(w["ab_cos"], w["ab"]), wnear_below_dip=ratio(w["be_cos"], w["be"]),
                   wshell_n=round(w["shell"] / n, 3))
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(frame_rows)


def run_stop_forces_for_run(u, cfg, site_chain_dir, run, out_dir, residue="residue_a5b3",
                            window_ns=0.75, cutoff=20.0, step=None):
    """Entry point used by main.py and by this script's command line.

    u              Universe of protein.nc with prmtop charges (main.py's `u`)
    cfg            dict(sf_up, sf_low, glu, asn, dt, stride): upper1, lower1, glu_residues,
                   asn_residues, frame_duration of main.py, and the stride of the site-chain analysis
    site_chain_dir aggregated_site_chain/<settings> folder holding <residue>/events.csv, visits.csv
    out_dir        where stop_forces_RUN<run>.csv is written
    """
    res = Path(site_chain_dir) / residue
    events = pd.read_csv(res / "events.csv")
    visits = pd.read_csv(res / "visits.csv").merge(events[["run", "event"]], on=["run", "event"])
    run = int(run)
    if not (events.run == run).any():
        print(f"stop_forces: run {run} has no analysed ions in {res / 'events.csv'}; nothing to do")
        return None
    df, fr = run_stop_forces(u, cfg, events, visits, run, window_ns, cutoff, step=step)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"stop_forces_RUN{run}.csv"
    df.to_csv(f, index=False)
    if len(fr):
        ff = out / f"stop_forces_frames_RUN{run}.csv.gz"
        fr.to_csv(ff, index=False, compression="gzip")
        print(f"saved {ff}: {len(fr)} ion-frames ({int((fr.state == 'trip').sum())} between stops)")
    dep = df[df.moment == "depart"]
    print(f"saved {f}: {len(dep)} stops, {int((df.moment == 'exit').sum())} cavity exits, "
          f"{int((df.moment == 'escape').sum())} escapes, {int((df.moment == 'move').sum())} moves between stops, "
          f"{int((df.moment == 'launch').sum())} launches")
    if len(dep):
        print("  mean force at departure (kcal/mol/A): axial (+ = out), magnitude")
        for g in OUT:
            print(f"    {g:13s} {dep[g].mean():+8.3f} {dep[g + '_mag'].mean():8.3f}")
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--site_chain_dir", required=True,
                   help="aggregated_site_chain/<settings> folder (G12: the _stride5 one)")
    p.add_argument("--residue", default="residue_a5b3")
    p.add_argument("--top", default=None, help="default: <traj_dir>/com_4fs.prmtop as in main.py")
    p.add_argument("--traj", default=None, help="default: <traj_dir>/protein.nc as in main.py")
    p.add_argument("--window_ns", type=float, default=0.75, help="averaging window (default 0.75 ns)")
    p.add_argument("--cutoff", type=float, default=20.0, help="residue-based cutoff in A (default 20)")
    p.add_argument("--every_frame", action="store_true",
                   help="use every trajectory frame instead of only the site-chain frames (G12 stride 5)")
    p.add_argument("--out_dir", default=None,
                   help=f"default: {ROOT}/girk_analyser_results/<system>/RUN<run>/stop_forces")
    a = p.parse_args()
    import MDAnalysis as mda

    cfg = SYSTEMS[a.system]
    d = cfg["traj_dir"].format(run=a.run)
    top, traj = a.top or f"{d}/com_4fs.prmtop", a.traj or f"{d}/protein.nc"
    print(f"{a.system} RUN{a.run}: {top}\n  {traj}")
    u = mda.Universe(top, traj)
    folder = "stop_forces_every_frame" if a.every_frame else "stop_forces"
    out = Path(a.out_dir or f"{ROOT}/girk_analyser_results/{a.system}/RUN{a.run}/{folder}")
    run_stop_forces_for_run(u, cfg, a.site_chain_dir, a.run, out, a.residue, a.window_ns, a.cutoff,
                            step=1 if a.every_frame else None)

if __name__ == "__main__":
    main()
