#!/usr/bin/env python3
"""
aggregate_exit_story.py
=======================
Every table behind the "how a K+ gets out of the cavity" story, for one channel, from results that
already exist (no trajectories needed):

    --site_chain_dir   aggregated_site_chain/<settings>   (frames_all.csv, residue_a5b3/visits.csv, events.csv)
    --stop_forces_dir  stop_forces_pooled_<channel>       (stop_forces_all.csv, stop_forces_frames_all.csv.gz)

All CIs are 95% bootstrap intervals over whole runs (--n_boot resamples, seed 0). "load" = the number of
OTHER K+ in the cavity. Positions: axial = A from the middle of the cavity, + = down towards the HBC;
radial = A from the pore axis. Forces: kcal/mol/A along the pore axis, + = out (down).
"Lower ring" = Asn184 (GIRK2) or Asn184 + Asp173 (GIRK1/2); "Glu" = Glu152 (GIRK2) or Glu152 + Glu141.

TABLES (in --out_dir)
    S01_last_stop.csv               last residue before exit, % of all ions and of ions that stopped
    S02_stops_by_residue.csv        per residue: stops, % ending in exit, median position
    S03_stops_by_ring_and_load.csv  upper vs lower ring x load: stops, % ending in exit, cavity-K+ push at departure
    S03b_stops_by_residue_and_load.csv  stops by load and residue: count, share of all stops at that load, % ending in
                                    exit, cavity and filter K+ push
    S04_touch_after_last_stop.csv   after the last stop: % of ions touching each residue (< 3.5 A, >= 1 frame),
                                    longest consecutive run of lower-ring contact frames
    S05_trips_from_glu.csv          trips leaving a Glu stop, by load: % reaching the lower ring, stay at Glu,
                                    where the trips that reach it end (stop at lower ring / back to Glu / exit)
    S05d_trips_from_glu_by_load_outcome.csv  all trips leaving a Glu stop, by load when leaving: reach the lower ring,
                                    or not; those that do not reach it split into exit (and how many of those last
                                    only 0-1 site-chain frames, too fast to see a contact) and no exit (next stop at Glu);
                                    and the simpler split by what comes next: next stop at the lower ring / at Glu / exit;
                                    GIRK1/2 also per lower-ring residue (next_stop_D173, next_stop_N184)
    S06_exit_by_ions_above.csv      at the first lower-ring contact of those trips: exit % by load x K+ above
    S07_crossing_out_vs_caught.csv  same trips, first lower-ring contact frame: exit minus caught, same load and
                                    same load + depth; and push per extra K+, exit per push, exit per extra K+
    S08_launch_first_frame.csv      first frame after leaving ANY stop: exit minus caught, same residue and load
    S09_centre_by_axis_distance.csv between-stop frames by distance from the axis (raw means)
    S10_centre_slopes.csv           change per 1 A further from the axis, same depth and load
    S11_load_effect_candidates.csv  how much of "more K+ -> more exits" each candidate carries (push variants,
                                    repulsion energy, occupied residues, recent arrival from the SF, axis distance)
    S12_entries_around_exits.csv    SF -> cavity entries around each exit, x the average rate
    S13_entries_by_cavity_k.csv     entry and exit rates per 100 ns by cavity K+ count
    S14_forces_glu_vs_lower_ring.csv  trips from a Glu stop that reach the lower ring (the S05b trips): forces
                                    on the ion at the last frame of the Glu stop, at its first lower-ring
                                    contact, and the difference within the same trip, by load at the contact
                                    (as in S05b) and for all / exit / not-exit trips. Glu_ring, DN_ring,
                                    K_cavity, K_filter, K_all (= cavity + filter), sum_rings_K (= Glu_ring +
                                    DN_ring + K_cavity + K_filter), net_all (= every source: K+ of all kinds, both
                                    rings, rest of the protein, all water, Cl-, lipids/PIP2), axial_pos, radial_pos,
                                    n_above; mean, lo, hi
                                    trips = all / exit / not exit / next stop lower ring / next stop Glu (the last
                                    three split the S05b trips by what comes next)
    S15_trips_from_lower_ring.csv   trips leaving a lower-ring stop (Asn184, or Asp173 / Asn184), per residue and for
                                    the whole ring, by load at the last frame of the stop: trips, where they end
                                    (exit / lower-ring stop / Glu stop / other) and % exit with its CI
    S15b_forces_lower_ring_stop_vs_after.csv  the same trips: forces at the last frame of the stop, at the first
                                    frame after it, and the difference (same trip), by residue, load and
                                    all / exit / not-exit trips; same columns as S14 (incl. net_all)
    S16_axis_at_ring_plane.csv      trips leaving a Glu stop: distance from the pore axis (radial_pos, A) at the first
                                    per-frame row at or below the lower-ring plane (median axial_pos of lower-ring stops),
                                    by outcome (reach/no reach x exit/no exit) and load: % crossing the plane, mean radial_pos
    S16b_exit_by_axis_at_ring_plane.csv  trips that cross that plane: exit % by radial_pos bin (0-2, 2-4, 4-6, >6 A),
                                    by load and for all loads, with how many of the exits never touched the lower ring
    S18_forces_trips_from_glu_by_next_stop.csv  EVERY trip leaving a Glu stop (also those that never touch the lower
                                    ring), by load when leaving and by what comes next (next stop lower ring / next stop
                                    Glu / exit / all): forces at the last frame of the Glu stop, at the first frame after
                                    leaving it, and averaged over the trip's in-cavity frames; same columns as S14
    S19_force_vectors_trips_from_glu.csv  the S18 trips and moments, with the WHOLE force, not only its part along
                                    the axis. The pore axis and centre are rebuilt in every frame from the x, y, z
                                    components (axis) and the positions of the ion and the other K+ (centre). For each
                                    source: _ax = part along the axis (+ = out, towards the HBC), _rad = part along the
                                    line from the axis to the ion (+ = pushes the ion towards the wall, - = towards the
                                    axis), _mag = size of the whole force. Sources: Glu_ring, DN_ring, K_cavity,
                                    K_filter, residues (= Glu_ring + DN_ring, the attraction), K_ions (= K_cavity +
                                    K_filter, the repulsion), net_all (every atom). pct_K_wins = % of frames where the
                                    K+ force is larger than the residue force; cos_res_K = cosine of the angle between
                                    them (-1 = opposite). GIRK1/2 (S18, S19): also trips = next stop D173 / next stop N184
    S20_moving_forces_same_depth.csv  every moving (between-stop, in-cavity) frame of the trips leaving a Glu stop,
                                    by load when leaving, 1 A slice along the axis (axial_pos) and what comes next
                                    (next stop Glu / next stop lower ring / exit): frames, trips and the mean of each
                                    S19 column (whole force of each source: _ax, _rad, _mag; residues, K_ions, net_all;
                                    pct_K_wins; radial_pos, n_above)
    S20b_moving_forces_same_depth_diff.csv  the same frames: group A minus group B (exit - next stop Glu, exit - next
                                    stop lower ring, next stop lower ring - next stop Glu) for every column, matched on
                                    load only ("same load") and on load and 1 A slice ("same load and depth"); slices
                                    with >= 3 frames in both groups, weighted by group A's frames; run-bootstrap CI
    S17_lower_cavity_by_load.csv    the Glu-to-lower-ring part of the cavity split in two at the midpoint between the
                                    median axial_pos of Glu-ring stops and of lower-ring stops: % of in-cavity frames
                                    in the lower half, by load, for all frames, frames at a stop and frames between stops
                                    (moving); plus % of trips leaving a Glu stop that go below the midpoint
Tables written elsewhere that the story also uses:
    stop_forces_by_load.csv (escape / depart_last rows: cavity, filter and total K+ push by load),
    stop_forces_move_vs_escape.csv (share of trips reaching the exit-level push), stop_forces_launch_matched.csv

    python3 aggregate_exit_story.py --channel G2 \
        --site_chain_dir $R/G2/aggregated_site_chain/t3.5_d2 \
        --stop_forces_dir $R/G2/stop_forces_pooled_G2 --out_dir $R/G2/exit_story_G2
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
K = 332.0637
CH = {
    "G2": dict(glu=["E152"], lower=["N184"], stride=1, dt_sc=0.4, dt=0.4, n_res=8),
    "G12": dict(glu=["E152", "E141"], lower=["N184", "D173"], stride=5, dt_sc=0.375, dt=0.075, n_res=8),
}
res_of = lambda s: str(s).split(".")[0]
# every source of the axial force in the per-frame file; their sum is the net force on the ion from all atoms
ALL_GROUPS = ["K_cavity", "K_filter", "K_other", "Glu_ring", "DN_ring", "protein_rest", "water_cavity", "water_other",
              "Cl", "other"]


# ------------------------------------------------------------------------------------------------
def boot(df, fn, n_boot, seed=0):
    """fn(df) -> dict of numbers; returns {key: (estimate, lo, hi)} from run resamples."""
    rng = np.random.default_rng(seed)
    est = fn(df)
    runs = df.run.unique()
    G = {r: df[df.run == r] for r in runs}
    bs = [fn(pd.concat([G[r] for r in rng.choice(runs, len(runs))])) for _ in range(n_boot)]
    out = {}
    for k, v in est.items():
        vals = np.array([b.get(k, np.nan) for b in bs], float)
        lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(vals).any() else (np.nan, np.nan)
        out[k] = (v, lo, hi)
    return out


def rows_from_boot(b, **extra):
    return [dict(extra, quantity=k, estimate=round(v, 4), lo=round(lo, 4), hi=round(hi, 4),
                 significant=int(lo > 0 or hi < 0)) for k, (v, lo, hi) in b.items()]


def cell_demean(x, cols, cell="cell"):
    g = x.groupby(cell)
    return {c: (x[c] - g[c].transform("mean")).to_numpy(float) for c in cols}


def ols(x, y_col, covs, cell="cell"):
    D = cell_demean(x, [y_col] + covs, cell)
    X = np.column_stack([D[c] for c in covs])
    ok = np.isfinite(X).all(1) & np.isfinite(D[y_col])
    return np.linalg.lstsq(X[ok], D[y_col][ok], rcond=None)[0]


def matched_diff(x, col, keys, min_n=3, out="out"):
    o, w = [], []
    for _, g in x.groupby(keys, observed=True):
        p, q = g[g[out] == 1][col].dropna(), g[g[out] == 0][col].dropna()
        if len(p) < min_n or len(q) < min_n:
            continue
        o.append(p.mean() - q.mean()); w.append(len(p))
    return float(np.average(o, weights=w)) if o else np.nan


# ------------------------------------------------------------------------------------------------
def load_inputs(a):
    c = CH[a.channel]
    sc, sf = a.site_chain_dir, a.stop_forces_dir
    fr = pd.read_csv(os.path.join(sc, "frames_all.csv"),
                     usecols=["run", "event", "frame", "contact", "occupied", "cavity_ions", "n_above", "n_below", "n_sf"])
    fr["load"] = fr.cavity_ions.fillna("").apply(lambda s: len([x for x in s.split(";") if x]))
    fr["res"] = fr.contact.fillna("").map(res_of)
    vi = pd.read_csv(os.path.join(sc, a.residue, "visits.csv")).sort_values(["run", "event", "start"])
    ev = pd.read_csv(os.path.join(sc, a.residue, "events.csv"))
    st = pd.read_csv(os.path.join(sf, "stop_forces_all.csv"))
    pf = pd.read_csv(os.path.join(sf, "stop_forces_frames_all.csv.gz"))
    print(f"{a.channel}: {len(ev)} ions, {len(vi)} stops, {len(fr)} site-chain frames, {len(pf)} per-frame force rows")
    return c, fr, vi, ev, st, pf


def last_stops(vi):
    return vi.loc[vi.groupby(["run", "event"]).visit.idxmax()]


def s01_last_stop(vi, ev, out):
    last = last_stops(vi)
    n_all, n_stop = len(ev), len(last)
    t = last.site.map(res_of).value_counts().rename_axis("residue").reset_index(name="ions")
    t = pd.concat([t, pd.DataFrame([dict(residue="no stop", ions=n_all - n_stop)])], ignore_index=True)
    t["pct_of_all_ions"] = (100 * t.ions / n_all).round(1)
    t["pct_of_ions_that_stopped"] = np.where(t.residue == "no stop", np.nan, (100 * t.ions / n_stop).round(1))
    t.to_csv(os.path.join(out, "S01_last_stop.csv"), index=False)


def s02_s03_stops(st, c, out):
    d = st[st.moment == "depart"].copy()
    d["residue"] = d.site.map(res_of)
    t = d.groupby("residue").agg(stops=("is_last", "size"), pct_ending_in_exit=("is_last", lambda s: 100 * s.mean()),
                                 median_axial_pos=("axial_pos", "median"),
                                 mean_cavity_K_push=("K_cavity", "mean")).round(2).reset_index()
    t.to_csv(os.path.join(out, "S02_stops_by_residue.csv"), index=False)
    d["ring"] = np.where(d.residue.isin(c["lower"]), "lower", "upper")
    t = d.groupby(["ring", "load"]).agg(stops=("is_last", "size"), pct_ending_in_exit=("is_last", lambda s: 100 * s.mean()),
                                         cavity_K_push=("K_cavity", "mean"), filter_K_push=("K_filter", "mean"),
                                         median_axial_pos=("axial_pos", "median")).round(2).reset_index()
    t.to_csv(os.path.join(out, "S03_stops_by_ring_and_load.csv"), index=False)
    t = d.groupby(["load", "residue"]).agg(stops=("is_last", "size"), pct_ending_in_exit=("is_last", lambda s: 100 * s.mean()),
                                           cavity_K_push=("K_cavity", "mean"), filter_K_push=("K_filter", "mean")).reset_index()
    t["pct_of_stops_at_this_load"] = 100 * t.stops / t.groupby("load").stops.transform("sum")
    t.round(2).to_csv(os.path.join(out, "S03b_stops_by_residue_and_load.csv"), index=False)


def s04_touch_after_last(fr, vi, c, out):
    last = last_stops(vi)[["run", "event", "site", "end"]]
    last["last_residue"] = last.site.map(res_of)
    g = fr.merge(last, on=["run", "event"])
    g = g[g.frame > g.end]
    rows = []
    for r, x in g.groupby("last_residue"):
        n = (last.last_residue == r).sum()
        per_ion = x.groupby(["run", "event"])
        row = dict(last_residue=r, ions=n)
        for res in sorted(set(c["lower"] + c["glu"])):
            touched = per_ion.res.apply(lambda s: (s == res).any()).sum()
            row[f"pct_touching_{res}"] = round(100 * touched / n, 1)
        lower_any = per_ion.res.apply(lambda s: s.isin(c["lower"]).any()).sum()
        row["pct_touching_lower_ring"] = round(100 * lower_any / n, 1)

        def longest(s):
            best = cur = 0
            for v in s.isin(c["lower"]).to_numpy():
                cur = cur + 1 if v else 0; best = max(best, cur)
            return best
        L = per_ion.res.apply(longest).reindex(pd.MultiIndex.from_frame(last[last.last_residue == r][["run", "event"]]),
                                               fill_value=0)
        for k, lab in [(0, "0"), (1, "1"), (2, "2+")]:
            row[f"ions_longest_lower_contact_{lab}_frames"] = int((L == k).sum() if k < 2 else (L >= 2).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S04_touch_after_last_stop.csv"), index=False)


def glu_trips(fr, vi, c):
    """One row per trip leaving a Glu stop: load at the stop end, stay, whether it reaches the lower ring,
    destination, and (if reached) the first lower-ring contact frame with its K+ above / below and occupied sites."""
    F = {k: g.sort_values("frame").set_index("frame", drop=False) for k, g in fr.groupby(["run", "event"])}
    rows = []
    for k, st in vi.groupby(["run", "event"]):
        st = st.reset_index(drop=True); x = F.get(k)
        if x is None:
            continue
        for n, v in st.iterrows():
            if res_of(v.site) not in c["glu"]:
                continue
            nxt = st.iloc[n + 1] if n + 1 < len(st) else None
            stop_at = nxt.start if nxt is not None else x.frame.max() + 1
            trip = x[(x.frame > v.end) & (x.frame < stop_at)]
            dest = "Exit" if nxt is None else res_of(nxt.site)
            hit = trip[trip.res.isin(c["lower"])]
            h = hit.iloc[0] if len(hit) else (x.loc[nxt.start] if (nxt is not None and dest in c["lower"]
                                                                   and nxt.start in x.index) else None)
            row = dict(run=k[0], event=k[1], glu_end=int(v.end), load_at_leave=int(x.loc[v.end, "load"]) if v.end in x.index else np.nan,
                       stay_ns=(v.end - v.start + 1) * c["dt_sc"], dest=dest, out=int(dest == "Exit"), reach=int(h is not None),
                       stop_at=int(stop_at), trip_frames=len(trip))
            if h is not None:
                occ = [o for o in str(h.occupied if isinstance(h.occupied, str) else "").split(";") if o]
                row.update(sc_frame=int(h.frame), load=int(h.load), n_above=h.n_above, n_sf=h.n_sf, n_occ=len(set(occ)),
                           dest_class=("exit" if dest == "Exit" else "lower-ring stop" if dest in c["lower"] else "back to Glu"
                                       if dest in c["glu"] else "other"))
            rows.append(row)
    return pd.DataFrame(rows)


def s05_s06_trips(T, out):
    t = T.dropna(subset=["load_at_leave"]).groupby("load_at_leave").agg(
        trips=("reach", "size"), pct_reaching_lower_ring=("reach", lambda s: 100 * s.mean()),
        mean_stay_at_glu_ns=("stay_ns", "mean")).round(2)
    A = T[T.reach == 1]
    by = A.groupby("load").agg(reaching=("out", "size"), pct_exit=("out", lambda s: 100 * s.mean())).round(2)
    dc = A.groupby(["load", "dest_class"]).size().unstack(fill_value=0)
    t.reset_index().to_csv(os.path.join(out, "S05_trips_from_glu.csv"), index=False)
    by.join(dc).reset_index().to_csv(os.path.join(out, "S05b_trips_reaching_lower_ring_by_load.csv"), index=False)
    tot = pd.DataFrame([dict(trips=len(T), reaching=int(T.reach.sum()), pct_reaching=round(100 * T.reach.mean(), 1),
                             **{f"reaching_then_{k}": int(v) for k, v in A.dest_class.value_counts().items()},
                             pct_exit_of_reaching=round(100 * A.out.mean(), 1))])
    tot.to_csv(os.path.join(out, "S05c_trips_from_glu_totals.csv"), index=False)
    q = A.groupby(["load", "n_above"]).out.agg(n="size", pct_exit=lambda s: 100 * s.mean()).round(1).reset_index()
    q.to_csv(os.path.join(out, "S06_exit_by_ions_above.csv"), index=False)


def s05d_trips_outcome(T, c, out):
    """Every trip leaving a Glu stop, by load when leaving: reach the lower ring or not, and what the others do."""
    T = T.dropna(subset=["load_at_leave"])
    rows = []
    for load, x in [(int(l), g) for l, g in T.groupby("load_at_leave")] + [("all loads", T)]:
        n = len(x); nr = x[x.reach == 0]
        ex, back = nr[nr.out == 1], nr[nr.out == 0]
        rows.append(dict(load=load, trips=n, reach=int(x.reach.sum()), pct_reach=round(100 * x.reach.mean(), 2),
                         no_reach_exit=len(ex), pct_no_reach_exit=round(100 * len(ex) / n, 2),
                         no_reach_exit_0to1_frames=int((ex.trip_frames <= 1).sum()),
                         no_reach_no_exit=len(back), pct_no_reach_no_exit=round(100 * len(back) / n, 2),
                         reach_exit=int(x[(x.reach == 1)].out.sum()),
                         next_stop_lower_ring=int(x.dest.isin(c["lower"]).sum()), next_stop_glu=int(x.dest.isin(c["glu"]).sum()),
                         exit=int(x.out.sum()), pct_next_stop_lower_ring=round(100 * x.dest.isin(c["lower"]).mean(), 2),
                         pct_next_stop_glu=round(100 * x.dest.isin(c["glu"]).mean(), 2), pct_exit=round(100 * x.out.mean(), 2),
                         **{k: v for res in (c["lower"] if len(c["lower"]) > 1 else []) for k, v in
                            [(f"next_stop_{res}", int((x.dest == res).sum())), (f"pct_next_stop_{res}", round(100 * (x.dest == res).mean(), 2))]}))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S05d_trips_from_glu_by_load_outcome.csv"), index=False)


def s05e_trips_by_residue(fr, vi, c, out):
    """Every trip leaving a stop, for each stop residue, by load at the last frame of the stop:
    where the next stop is (each residue, and the Glu ring / lower ring) or exit."""
    F = {k: g.set_index("frame") for k, g in fr.groupby(["run", "event"])}
    rec = []
    for k, st in vi.groupby(["run", "event"]):
        st = st.reset_index(drop=True); x = F.get(k)
        if x is None:
            continue
        for n, v in st.iterrows():
            if v.end not in x.index:
                continue
            nxt = st.iloc[n + 1] if n + 1 < len(st) else None
            rec.append(dict(run=k[0], residue=res_of(v.site), load=int(x.loc[v.end, "load"]),
                            dest="Exit" if nxt is None else res_of(nxt.site)))
    R = pd.DataFrame(rec)
    res_all = sorted(set(c["glu"]) | set(c["lower"]))
    rows = []
    for res in [r for r in res_all if r in set(R.residue)]:
        x0 = R[R.residue == res]
        for load, x in [(int(l), g) for l, g in x0.groupby("load")] + [("all loads", x0)]:
            row = dict(from_residue=res, load=load, trips=len(x), runs=x.run.nunique())
            for d in res_all:
                row[f"next_stop_{d}"] = int((x.dest == d).sum())
            if len(c["glu"]) > 1:
                row["next_stop_glu_ring"] = int(x.dest.isin(c["glu"]).sum())
            if len(c["lower"]) > 1:
                row["next_stop_lower_ring"] = int(x.dest.isin(c["lower"]).sum())
            row["next_stop_other"] = int((~x.dest.isin(res_all + ["Exit"])).sum())
            row["exit"] = int((x.dest == "Exit").sum())
            for k in [k for k in list(row) if k.startswith("next_stop_") or k == "exit"]:
                row[f"pct_{k}"] = round(100 * row[k] / len(x), 2)
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S05e_trips_from_each_residue_by_load.csv"), index=False)


def s16_axis(T, pf, c, n_boot, out):
    """Distance from the pore axis where a trip from Glu first reaches the lower-ring plane."""
    s = c["stride"]
    z = pf[(pf.state == "stop") & pf.site.map(res_of).isin(c["lower"])].axial_pos.median()
    P = {k: g.sort_values("frame") for k, g in pf[["run", "event", "frame", "axial_pos", "radial_pos"]].groupby(["run", "event"])}
    cr, rc = [], []
    for t in T.itertuples():
        g = P.get((t.run, t.event))
        w = g[(g.frame > t.glu_end * s) & (g.frame < t.stop_at * s) & (g.axial_pos >= z)] if g is not None else []
        cr.append(int(len(w) > 0)); rc.append(w.radial_pos.iloc[0] if len(w) else np.nan)
    T = T.dropna(subset=["load_at_leave"]).assign(crosses=pd.Series(cr, index=T.index), r_cross=pd.Series(rc, index=T.index))
    T["outcome"] = np.select([(T.reach == 1) & (T.out == 1), (T.reach == 1) & (T.out == 0), (T.reach == 0) & (T.out == 1)],
                             ["reach, exit", "reach, no exit", "no reach, exit"], "no reach, no exit")
    T["load_at_leave"] = T.load_at_leave.astype(int)
    rows = []
    for load, x in [(l, g) for l, g in T.groupby("load_at_leave")] + [("all loads", T)]:
        for oc, y in x.groupby("outcome"):
            fn = lambda d: {"pct_cross": 100 * d.crosses.mean(), "radial_pos": d.r_cross.mean()}
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            row = dict(load=load, outcome=oc, trips=len(y), runs=y.run.nunique(), crossing=int(y.crosses.sum()), ring_plane_z=round(z, 2))
            for k, (v, lo, hi) in b.items():
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 2), round(lo, 2), round(hi, 2)
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S16_axis_at_ring_plane.csv"), index=False)
    C = T[T.crosses == 1].copy()
    C["radial_bin"] = pd.cut(C.r_cross, [0, 2, 4, 6, 50], include_lowest=True, labels=["0-2", "2-4", "4-6", ">6"]).astype(str)
    rows = []
    for load, x in [(l, g) for l, g in C.groupby("load_at_leave")] + [("all loads", C)]:
        for rb, y in x.groupby("radial_bin"):
            fn = lambda d: {"pct_exit": 100 * d.out.mean()}
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            v, lo, hi = b["pct_exit"]
            rows.append(dict(load=load, radial_bin=rb, trips=len(y), runs=y.run.nunique(), exits=int(y.out.sum()),
                             exits_no_ring_contact=int(((y.out == 1) & (y.reach == 0)).sum()),
                             pct_exit=round(v, 2), pct_exit_lo=round(lo, 2), pct_exit_hi=round(hi, 2)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S16b_exit_by_axis_at_ring_plane.csv"), index=False)


def s17_lower_cavity(T, pf, c, n_boot, out):
    """Does the ion spend more time in the lower half of the Glu-to-lower-ring cavity with more K+ in the cavity?"""
    S = pf[pf.state == "stop"]; r = S.site.map(res_of)
    zg, zl = S[r.isin(c["glu"])].axial_pos.median(), S[r.isin(c["lower"])].axial_pos.median()
    zm = (zg + zl) / 2
    d = pf[pf.in_cavity == 1].copy()
    d["lower_half"] = (d.axial_pos > zm).astype(float)       # axial_pos grows going down, towards the exit
    rows = []
    for frames, x in [("all", d), ("at a stop", d[d.state == "stop"]), ("moving (between stops)", d[d.state == "trip"])]:
        for load, y in [(int(l), g) for l, g in x.groupby("load")] + [("all loads", x)]:
            fn = lambda z: {"pct_lower_half": 100 * z.lower_half.mean(), "mean_axial_pos": z.axial_pos.mean()}
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            row = dict(measure="frames", frames=frames, load=load, n=len(y), runs=y.run.nunique(), glu_z=round(zg, 2),
                       lower_z=round(zl, 2), midpoint_z=round(zm, 2))
            for k, (v, lo, hi) in b.items():
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 2), round(lo, 2), round(hi, 2)
            rows.append(row)
    s = c["stride"]
    P = {k: g for k, g in d[["run", "event", "frame", "axial_pos"]].groupby(["run", "event"])}
    went = []
    for t in T.itertuples():
        g = P.get((t.run, t.event))
        went.append(float(g is not None and ((g.frame > t.glu_end * s) & (g.frame < t.stop_at * s) & (g.axial_pos > zm)).any()))
    X = T.assign(lower_half=went).dropna(subset=["load_at_leave"])
    for load, y in [(int(l), g) for l, g in X.groupby("load_at_leave")] + [("all loads", X)]:
        fn = lambda z: {"pct_lower_half": 100 * z.lower_half.mean()}
        b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
        v, lo, hi = b["pct_lower_half"]
        rows.append(dict(measure="trips from a Glu stop", frames="trip", load=load, n=len(y), runs=y.run.nunique(),
                         glu_z=round(zg, 2), lower_z=round(zl, 2), midpoint_z=round(zm, 2),
                         pct_lower_half=round(v, 2), pct_lower_half_lo=round(lo, 2), pct_lower_half_hi=round(hi, 2)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S17_lower_cavity_by_load.csv"), index=False)


def s18_trips_by_next_stop(T, pf, c, n_boot, out):
    """Forces on every trip leaving a Glu stop, split by what comes next: lower-ring stop, Glu stop, exit."""
    s = c["stride"]
    base = ["Glu_ring", "DN_ring", "K_cavity", "K_filter", "K_all", "axial_pos", "radial_pos", "n_above"]
    P = pf[["run", "event", "frame", "in_cavity"] + base + [g for g in ALL_GROUPS if g not in base]].copy()
    P["sum_rings_K"] = P.Glu_ring + P.DN_ring + P.K_cavity + P.K_filter
    P["net_all"] = P[ALL_GROUPS].sum(axis=1)
    cols = base[:5] + ["sum_rings_K", "net_all"] + base[5:]
    G = {k: g.sort_values("frame") for k, g in P.groupby(["run", "event"])}
    X = T.dropna(subset=["load_at_leave"]).copy()
    X["next"] = np.where(X.out == 1, "exit", np.where(X.dest.isin(c["lower"]), "next stop lower ring",
                                                       np.where(X.dest.isin(c["glu"]), "next stop Glu", "other")))
    recs = []
    for t in X.itertuples():
        g = G.get((t.run, t.event))
        if g is None:
            continue
        r = dict(run=t.run, load=int(t.load_at_leave), next=t.next, dest=t.dest)
        at = g[g.frame == t.glu_end * s]
        aft = g[(g.frame > t.glu_end * s) & (g.frame < t.stop_at * s)]
        trip = aft[aft.in_cavity == 1]
        for tag, z in [("glu", at.head(1)), ("first", aft.head(1)), ("trip", trip)]:
            for k in cols:
                r[f"{k}@{tag}"] = z[k].mean() if len(z) else np.nan
        recs.append(r)
    d = pd.DataFrame(recs)
    where = [("glu", "at Glu (last frame of the stop)"), ("first", "first frame after leaving"),
             ("trip", "mean over the trip (in-cavity frames)")]
    fn = lambda z: {f"{k}@{t}": z[f"{k}@{t}"].mean() for k in cols for t, _ in where}
    rows = []
    for load, x in [(l, g) for l, g in d.groupby("load")] + [("all loads", d)]:
        for grp, y in ([("all", x)] + [(n, x[x.next == n]) for n in ["next stop lower ring", "next stop Glu", "exit"]] +
                       [(f"next stop {res}", x[x.dest == res]) for res in (c["lower"] if len(c["lower"]) > 1 else [])]):
            if not len(y):
                continue
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            for t, lab in where:
                row = dict(load=load, trips=grp, n=int(y[f"K_all@{t}"].notna().sum()), runs=y.run.nunique(), where=lab)
                for k in cols:
                    v, lo, hi = b[f"{k}@{t}"]
                    row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S18_forces_trips_from_glu_by_next_stop.csv"), index=False)


def force_vectors_frame(pf):
    """Per frame: the pore axis (from the x, y, z components and the axial values of every source), the pore centre
    (from the axial and radial positions of the ion and the other K+), and for each source the part of its force
    along the axis, along the axis -> ion line (+ = towards the wall) and its size."""
    from scipy.optimize import least_squares
    def pts(sv):
        o = []
        for e in str(sv).split(";"):
            f = e.split(":")
            if len(f) == 7:
                o.append((float(f[1]), float(f[2]), float(f[4]), float(f[5]), float(f[6])))
        return o
    comp = {"residues": ["Glu_ring", "DN_ring"], "K_ions": ["K_cavity", "K_filter"], "net_all": ALL_GROUPS}
    src = ["Glu_ring", "DN_ring", "K_cavity", "K_filter"] + list(comp)
    V = {g: pf[[f"{g}_x", f"{g}_y", f"{g}_z"]].to_numpy(float) for g in ALL_GROUPS}
    for k, gs in comp.items():
        V[k] = sum(V[g] for g in gs)
    Fv = np.stack([V[g] for g in ALL_GROUPS], 1)                     # rows x sources x 3
    Fa = pf[ALL_GROUPS].to_numpy(float)
    ion = pf[["ion_x", "ion_y", "ion_z"]].to_numpy(float)
    out = {f"{g}_{t}": np.full(len(pf), np.nan) for g in src for t in ("ax", "rad", "mag")}
    out["cos_res_K"] = np.full(len(pf), np.nan); out["K_wins"] = np.full(len(pf), np.nan)
    ax_p, rad_p = pf.axial_pos.to_numpy(float), pf.radial_pos.to_numpy(float)
    ck, fk = pf.cavity_k.to_numpy(), pf.filter_k.to_numpy()
    for i in range(len(pf)):
        a = np.linalg.lstsq(Fv[i], Fa[i], rcond=None)[0]
        if not np.isfinite(a).all() or np.linalg.norm(a) == 0:
            continue
        a /= np.linalg.norm(a)
        P = np.array([(ax_p[i], rad_p[i], *ion[i])] + pts(ck[i]) + pts(fk[i]))
        X, za, zr = P[:, 2:5], P[:, 0], P[:, 1]
        def f(cc):
            d = X - cc; da = d @ a
            return np.r_[da - za, np.linalg.norm(d - np.outer(da, a), axis=1) - zr]
        cc = least_squares(f, (X - np.outer(za, a)).mean(0)).x if len(P) >= 3 else None
        u = None
        if cc is not None:
            d = ion[i] - cc; perp = d - (d @ a) * a
            if np.linalg.norm(perp) > 0.3:                          # too close to the axis: no wall direction
                u = perp / np.linalg.norm(perp)
        for g in src:
            v = V[g][i]
            out[f"{g}_ax"][i] = v @ a; out[f"{g}_mag"][i] = np.linalg.norm(v)
            if u is not None:
                out[f"{g}_rad"][i] = v @ u
        r, k = V["residues"][i], V["K_ions"][i]
        nr, nk = np.linalg.norm(r), np.linalg.norm(k)
        out["K_wins"][i] = float(nk > nr)
        if nr > 0 and nk > 0:
            out["cos_res_K"][i] = (r @ k) / (nr * nk)
    return pd.DataFrame(out, index=pf.index)


def s19_force_vectors(T, pf, c, n_boot, out, W=None):
    """S18 with the whole force of each source: along the axis, towards the wall, and its size."""
    s = c["stride"]
    X = T.dropna(subset=["load_at_leave"]).copy()
    X["next"] = np.where(X.out == 1, "exit", np.where(X.dest.isin(c["lower"]), "next stop lower ring",
                                                       np.where(X.dest.isin(c["glu"]), "next stop Glu", "other")))
    P = pf[["run", "event", "frame", "in_cavity", "axial_pos", "radial_pos", "n_above"]].copy()
    W = force_vectors_frame(pf) if W is None else W
    P = pd.concat([P, W], axis=1)
    cols = list(W.columns) + ["axial_pos", "radial_pos", "n_above"]
    G = {k: g.sort_values("frame") for k, g in P.groupby(["run", "event"])}
    recs = []
    for t in X.itertuples():
        g = G.get((t.run, t.event))
        if g is None:
            continue
        r = dict(run=t.run, load=int(t.load_at_leave), next=t.next, dest=t.dest)
        at = g[g.frame == t.glu_end * s]
        aft = g[(g.frame > t.glu_end * s) & (g.frame < t.stop_at * s)]
        for tag, z in [("glu", at.head(1)), ("first", aft.head(1)), ("trip", aft[aft.in_cavity == 1])]:
            for k in cols:
                r[f"{k}@{tag}"] = z[k].mean() if len(z) else np.nan
        recs.append(r)
    d = pd.DataFrame(recs)
    where = [("glu", "at Glu (last frame of the stop)"), ("first", "first frame after leaving"),
             ("trip", "mean over the trip (in-cavity frames)")]
    fn = lambda z: {f"{k}@{t}": z[f"{k}@{t}"].mean() for k in cols for t, _ in where}
    rows = []
    for load, x in [(l, g) for l, g in d.groupby("load")] + [("all loads", d)]:
        for grp, y in ([("all", x)] + [(n, x[x.next == n]) for n in ["next stop Glu", "next stop lower ring", "exit"]] +
                       [(f"next stop {res}", x[x.dest == res]) for res in (c["lower"] if len(c["lower"]) > 1 else [])]):
            if not len(y):
                continue
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            for t, lab in where:
                row = dict(load=load, trips=grp, n=int(y[f"K_ions_mag@{t}"].notna().sum()), runs=y.run.nunique(), where=lab)
                for k in cols:
                    v, lo, hi = b[f"{k}@{t}"]
                    name = "pct_K_wins" if k == "K_wins" else k
                    sc = 100 if k == "K_wins" else 1
                    row[name], row[f"{name}_lo"], row[f"{name}_hi"] = round(sc * v, 3), round(sc * lo, 3), round(sc * hi, 3)
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S19_force_vectors_trips_from_glu.csv"), index=False)


def s19c_force_vectors_lower(fr, vi, pf, c, n_boot, out, W=None):
    """S19 for trips leaving a lower-ring stop (each residue): whole force of each source along the axis, towards
    the wall and its size, at the stop, on the first frame after leaving and over the trip, by load and next stop."""
    s = c["stride"]
    F = {k: g.set_index("frame") for k, g in fr.groupby(["run", "event"])}
    trips = []
    for k, st in vi.groupby(["run", "event"]):
        st = st.reset_index(drop=True); x = F.get(k)
        if x is None:
            continue
        for n, v in st.iterrows():
            res = res_of(v.site)
            if res not in c["lower"] or v.end not in x.index:
                continue
            nxt = st.iloc[n + 1] if n + 1 < len(st) else None
            dest = "Exit" if nxt is None else res_of(nxt.site)
            trips.append(dict(run=k[0], event=k[1], residue=res, stop_end=int(v.end), load=int(x.loc[v.end, "load"]),
                              stop_at=int(nxt.start if nxt is not None else x.index.max() + 1), dest=dest,
                              next="exit" if dest == "Exit" else "next stop Glu" if dest in c["glu"] else
                              f"next stop {dest}" if dest in c["lower"] else "other"))
    X = pd.DataFrame(trips)
    W = force_vectors_frame(pf) if W is None else W
    P = pd.concat([pf[["run", "event", "frame", "in_cavity", "axial_pos", "radial_pos", "n_above"]], W], axis=1)
    cols = list(W.columns) + ["axial_pos", "radial_pos", "n_above"]
    G = {k: g.sort_values("frame") for k, g in P.groupby(["run", "event"])}
    recs = []
    for t in X.itertuples():
        g = G.get((t.run, t.event))
        if g is None:
            continue
        r = dict(run=t.run, residue=t.residue, load=t.load, next=t.next)
        at = g[g.frame == t.stop_end * s]
        aft = g[(g.frame > t.stop_end * s) & (g.frame < t.stop_at * s)]
        for tag, z in [("stop", at.head(1)), ("first", aft.head(1)), ("trip", aft[aft.in_cavity == 1])]:
            for k in cols:
                r[f"{k}@{tag}"] = z[k].mean() if len(z) else np.nan
        recs.append(r)
    d = pd.DataFrame(recs)
    where = [("stop", "at the stop (last frame)"), ("first", "first frame after leaving"),
             ("trip", "mean over the trip (in-cavity frames)")]
    fn = lambda z: {f"{k}@{t}": z[f"{k}@{t}"].mean() for k in cols for t, _ in where}
    nexts = ["next stop Glu"] + [f"next stop {r}" for r in c["lower"]] + ["exit"]
    rows = []
    for res in [r for r in c["lower"] if r in set(d.residue)]:
        x0 = d[d.residue == res]
        for load, x in [(int(l), g) for l, g in x0.groupby("load")] + [("all loads", x0)]:
            for grp, y in [("all", x)] + [(n, x[x.next == n]) for n in nexts]:
                if not len(y):
                    continue
                b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
                for t, lab in where:
                    row = dict(from_residue=res, load=load, trips=grp, n=int(y[f"K_ions_mag@{t}"].notna().sum()),
                               runs=y.run.nunique(), where=lab)
                    for k in cols:
                        v, lo, hi = b[f"{k}@{t}"]
                        name = "pct_K_wins" if k == "K_wins" else k
                        sc = 100 if k == "K_wins" else 1
                        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = round(sc * v, 3), round(sc * lo, 3), round(sc * hi, 3)
                    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S19c_force_vectors_trips_from_lower_ring.csv"), index=False)


def s20_same_depth(T, pf, c, n_boot, out, W=None):
    """Moving-frame forces of trips from Glu, compared between outcomes at the same load and the same depth."""
    s = c["stride"]
    W = force_vectors_frame(pf) if W is None else W
    P = pd.concat([pf[["run", "event", "frame", "in_cavity", "axial_pos", "radial_pos", "n_above"]], W], axis=1)
    cols = [k for k in W.columns if k != "cos_res_K"] + ["radial_pos", "n_above", "axial_pos"]
    G = {k: g for k, g in P.groupby(["run", "event"])}
    X = T.dropna(subset=["load_at_leave"])
    parts = []
    for t in X.itertuples():
        g = G.get((t.run, t.event))
        if g is None:
            continue
        z = g[(g.frame > t.glu_end * s) & (g.frame < t.stop_at * s) & (g.in_cavity == 1)]
        if len(z):
            nxt = "exit" if t.out == 1 else ("next stop lower ring" if t.dest in c["lower"] else
                                             "next stop Glu" if t.dest in c["glu"] else "other")
            parts.append(z.assign(load=int(t.load_at_leave), next=nxt, trip=f"{t.run}:{t.event}:{t.glu_end}"))
    d = pd.concat(parts)
    d = d[d.next != "other"]
    d["K_wins"] = 100 * d.K_wins
    d["zbin"] = pd.cut(d.axial_pos, np.arange(-8, 8.01, 1)).astype(str)
    # table 1: means per load x slice x outcome
    rows = []
    for load, x in [(l, g) for l, g in d.groupby("load")] + [("all loads", d)]:
        for (zb, nx), y in x.groupby(["zbin", "next"]):
            r = dict(load=load, depth_slice=zb, trips=nx, frames=len(y), n_trips=y.trip.nunique(), runs=y.run.nunique())
            r.update({("pct_K_wins" if k == "K_wins" else k): round(y[k].mean(), 3) for k in cols})
            rows.append(r)
    t1 = pd.DataFrame(rows)
    t1["_z"] = t1.depth_slice.str.extract(r"\((-?[\d.]+)").astype(float)
    t1.sort_values(["load", "_z", "trips"], key=lambda v: v.astype(str) if v.name == "load" else v).drop(columns="_z").to_csv(
        os.path.join(out, "S20_moving_forces_same_depth.csv"), index=False)
    # table 2: matched differences
    comps = [("exit", "next stop Glu"), ("exit", "next stop lower ring"), ("next stop lower ring", "next stop Glu")]
    loads = sorted(d.load.unique())

    def fn(z):
        r = {}
        for keys, tag in [(["load"], "same load"), (["load", "zbin"], "same load and depth")]:
            m = z.groupby(keys + ["next"])[cols].mean()
            n = z.groupby(keys + ["next"]).size()
            for a, b in comps:
                try:
                    ma, mb = m.xs(a, level="next"), m.xs(b, level="next")
                    na, nb = n.xs(a, level="next"), n.xs(b, level="next")
                except KeyError:
                    continue
                idx = ma.index.intersection(mb.index)
                idx = idx[(na.reindex(idx) >= 3).to_numpy() & (nb.reindex(idx) >= 3).to_numpy()]
                if not len(idx):
                    continue
                diff, w = ma.loc[idx] - mb.loc[idx], na.loc[idx].astype(float)
                lv = idx.get_level_values("load") if isinstance(idx, pd.MultiIndex) else idx
                for load in loads + ["all loads"]:
                    sel = np.ones(len(idx), bool) if load == "all loads" else (np.asarray(lv) == load)
                    if not sel.any():
                        continue
                    for k in cols:
                        dv = diff[k].to_numpy()[sel]; ww = w.to_numpy()[sel]; ok = np.isfinite(dv)
                        if ok.any():
                            r[(load, f"{a} minus {b}", tag, k)] = float(np.average(dv[ok], weights=ww[ok]))
        return r
    b = boot(d, fn, n_boot)
    rows = {}
    for (load, comp, tag, k), (v, lo, hi) in b.items():
        key = (load, comp, tag)
        rr = rows.setdefault(key, dict(load=load, comparison=comp, matched_on=tag))
        name = "pct_K_wins" if k == "K_wins" else k
        rr[name], rr[f"{name}_lo"], rr[f"{name}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
    cnt = d.groupby(["load", "next"]).agg(frames=("trip", "size"), n_trips=("trip", "nunique"))
    out_rows = []
    for (load, comp, tag), rr in rows.items():
        a, bb = comp.split(" minus ")
        for g, lab in [(a, "A"), (bb, "B")]:
            if load == "all loads":
                rr[f"frames_{lab}"] = int(cnt.xs(g, level="next").frames.sum()); rr[f"trips_{lab}"] = int(cnt.xs(g, level="next").n_trips.sum())
            else:
                rr[f"frames_{lab}"] = int(cnt.frames.get((load, g), 0)); rr[f"trips_{lab}"] = int(cnt.n_trips.get((load, g), 0))
        out_rows.append(rr)
    t2 = pd.DataFrame(out_rows)
    front = ["load", "comparison", "matched_on", "frames_A", "trips_A", "frames_B", "trips_B"]
    t2 = t2[front + [c_ for c_ in t2.columns if c_ not in front]]
    t2["_l"] = t2.load.astype(str)
    t2.sort_values(["_l", "comparison", "matched_on"]).drop(columns="_l").to_csv(
        os.path.join(out, "S20b_moving_forces_same_depth_diff.csv"), index=False)


def crossing_table(T, pf, c, n_boot, out):
    A = T[T.reach == 1].copy()
    A["frame"] = A.sc_frame.astype(int) * c["stride"]
    cols = ["K_cavity", "K_filter", "K_all", "Glu_ring", "DN_ring", "water_cavity", "protein_rest", "total_core",
            "axial_pos", "radial_pos", "n_above", "n_below", "nearest_cav_k"]
    d = A.drop(columns=["n_above"]).merge(pf[["run", "event", "frame"] + cols], on=["run", "event", "frame"])
    d["pbin"] = pd.cut(d.axial_pos, [-10, -2, -1, 0, 1, 10]).astype(str)
    d["cell"] = d.pbin

    def fn(x):
        r = {}
        for col in cols:
            r[f"{col}: exit minus caught, same load"] = matched_diff(x, col, ["load"])
            r[f"{col}: exit minus caught, same load and depth"] = matched_diff(x, col, ["load", "pbin"])
        b = ols(x.assign(o=1.0), "K_cavity", ["load"])[0]
        r["cavity-K+ push per extra K+, same depth"] = b
        bl, bk = ols(x.assign(outf=x.out.astype(float)), "outf", ["load", "K_cavity"])
        r["exit pp per +1 cavity-K+ push, same depth and load"] = 100 * bk
        r["exit pp per extra K+, same depth and push"] = 100 * bl
        r["exit pp per 1 A further from the axis, same depth and load"] = 100 * ols(
            x.assign(outf=x.out.astype(float)), "outf", ["load", "radial_pos"])[1]
        return r
    b = boot(d, fn, n_boot)
    pd.DataFrame(rows_from_boot(b, crossings=len(d), exits=int(d.out.sum()))).to_csv(
        os.path.join(out, "S07_crossing_out_vs_caught.csv"), index=False)
    return d


def s08_launch(st, pf, n_boot, out):
    L = st[st.moment == "launch"][["run", "event", "visit", "site", "is_last", "ref_frame", "load"]]
    cols = ["K_cavity", "K_filter", "K_all", "Glu_ring", "DN_ring", "water_cavity", "protein_rest", "total_core",
            "axial_pos", "radial_pos", "n_above", "nearest_cav_k"]
    d = L.merge(pf[["run", "event", "frame"] + cols], left_on=["run", "event", "ref_frame"], right_on=["run", "event", "frame"])
    d["res"] = d.site.map(res_of); d["out"] = d.is_last
    rows = []
    for res in sorted(d.res.unique()) + ["all"]:
        x = d if res == "all" else d[d.res == res]
        fn = lambda y: {c: matched_diff(y, c, ["res", "load"], min_n=5) for c in cols}
        rows += rows_from_boot(boot(x, fn, n_boot), residue=res, exits=int(x.out.sum()), caught=int((x.out == 0).sum()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S08_launch_first_frame.csv"), index=False)


def trip_frames(pf, c):
    d = pf.copy()
    end = d.groupby(["run", "event"]).frame.transform("max")
    d["exit_soon"] = ((d.to_exit == 1) & (end - d.frame <= int(round(0.8 / c["dt"])))).astype(float)
    d = d[(d.state == "trip") & (d.in_cavity == 1)].copy()
    d["cell"] = (pd.cut(d.axial_pos, np.arange(-9, 9.1, 1)).astype(str) + "|" +
                 pd.cut(d.radial_pos, [0, 2, 4, 6, 8, 20], include_lowest=True).astype(str))
    return d


def s09_s10_centre(pf, c, n_boot, out):
    src = ["K_cavity", "K_filter", "rings", "water_cavity", "protein_rest", "total_core", "total_protein"]
    d = pf[(pf.state == "trip") & pf.axial_pos.between(-4, 4)].copy()
    end = pf.groupby(["run", "event"]).frame.transform("max").reindex(d.index)
    d["trip_ends_in_exit"] = d.to_exit.astype(float)
    for s in src:
        m = np.sqrt(d[s + "_x"] ** 2 + d[s + "_y"] ** 2 + d[s + "_z"] ** 2)
        d[s + "_side"] = np.sqrt(np.maximum(m ** 2 - d[s] ** 2, 0))
        d[s + "_frac_down"] = d[s] / m.replace(0, np.nan)
    d["rbin"] = pd.cut(d.radial_pos, [0, 2, 4, 6, 8, 15], include_lowest=True).astype(str)
    cols = src + [s + "_side" for s in src] + ["K_filter_frac_down", "K_cavity_frac_down", "trip_ends_in_exit"]
    t = d.groupby("rbin")[cols + ["axial_pos", "load"]].mean().round(3)
    t.insert(0, "frames", d.groupby("rbin").size())
    t.reset_index().rename(columns={"rbin": "distance_from_axis_A"}).to_csv(
        os.path.join(out, "S09_centre_by_axis_distance.csv"), index=False)
    d["zbin"] = pd.cut(d.axial_pos, np.arange(-4, 4.01, 1)).astype(str)
    d["cell"] = d.zbin + "|" + d.load.astype(str)

    def fn(x):
        D = cell_demean(x, ["radial_pos"] + cols)
        r = D["radial_pos"]
        res = {}
        for col in cols:
            ok = np.isfinite(D[col]) & np.isfinite(r)
            res[col] = float((r[ok] * D[col][ok]).sum() / (r[ok] ** 2).sum()) * (100 if col == "trip_ends_in_exit" else 1)
        return res
    pd.DataFrame(rows_from_boot(boot(d, fn, n_boot), frames=len(d))).rename(
        columns={"quantity": "change_per_1A_further_from_axis_same_depth_and_load"}).to_csv(
        os.path.join(out, "S10_centre_slopes.csv"), index=False)


def repulsion(d):
    def parse(s):
        if not isinstance(s, str) or not s:
            return np.zeros(0)
        return np.array([float(x.split(":")[3]) for x in s.split(";")])
    d["U_ion_cav"] = [K * np.sum(1 / parse(s)) if isinstance(s, str) and s else 0.0 for s in d.cavity_k]
    d["U_ion_sf"] = [K * np.sum(1 / parse(s)) if isinstance(s, str) and s else 0.0 for s in d.filter_k]
    d["U_ion"] = d.U_ion_cav + d.U_ion_sf
    return d


def recent_entry(pf, c):
    d = pf.sort_values(["run", "event", "frame"]).copy()
    ids = lambda s: set(x.split(":")[0] for x in s.split(";")) if isinstance(s, str) and s else set()
    cav, sf = d.cavity_k.map(ids), d.filter_k.map(ids)
    prev_sf = sf.groupby([d.run, d.event]).shift(1)
    new = pd.Series([len(a & b) if isinstance(b, set) else 0 for a, b in zip(cav, prev_sf)], index=d.index)
    step = int(d.frame.diff().mode()[0]) if len(d) > 1 else 1
    k = max(1, int(round(0.8 / (c["dt"] * step))))
    d["recent_entry"] = new.groupby([d.run, d.event]).transform(lambda s: s.rolling(k, min_periods=1).sum()).clip(upper=1)
    return d["recent_entry"]


def s11_candidates(pf, T, c, n_boot, out):
    pf = pf.copy()
    pf["recent_entry"] = recent_entry(pf, c)
    d = repulsion(trip_frames(pf, c))
    cands = ["K_cavity", "K_all", "total_core", "total_protein", "U_ion_cav", "U_ion_sf", "U_ion", "recent_entry",
             "radial_pos"]

    def fn(x):
        x = x.assign(cell=x.cell)
        r = {}
        a = ols(x, "exit_soon", ["load"])[0]
        r["exit pp within 0.8 ns per extra K+ (same depth and axis distance)"] = 100 * a
        for p in cands:
            bl, bp = ols(x, "exit_soon", ["load", p])
            D = cell_demean(x, ["load", p])
            r[f"{p}: change per extra K+"] = float((D["load"] @ D[p]) / (D["load"] @ D["load"]))
            r[f"{p}: exit pp per unit at the same load"] = 100 * bp
            r[f"{p}: share of the load effect carried (%)"] = 100 * (1 - bl / a)
        return r
    rows = rows_from_boot(boot(d, fn, n_boot), level="between-stop frames", n=len(d))
    # occupied residues, at the first lower-ring contact of trips from Glu
    A = T[T.reach == 1].copy()
    A["frame"] = A.sc_frame.astype(int) * c["stride"]
    A = A.merge(pf[["run", "event", "frame", "axial_pos"]], on=["run", "event", "frame"])
    A["cell"] = pd.cut(A.axial_pos, [-10, -2, -1, 0, 1, 10]).astype(str)
    A["outf"] = A.out.astype(float)

    def fo(x):
        a = ols(x, "outf", ["load"])[0]; bl, bo = ols(x, "outf", ["load", "n_occ"])
        return {"exit pp per extra K+ (same depth)": 100 * a, "occupied residues: exit pp per occupied residue": 100 * bo,
                "occupied residues: share of the load effect carried (%)": 100 * (1 - bl / a)}
    rows += rows_from_boot(boot(A, fo, n_boot), level="lower-ring crossings after a Glu stop", n=len(A))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S11_load_effect_candidates.csv"), index=False)


def s12_s13_entries(fr, ev, c, out):
    dt = c["dt_sc"]
    W = int(round(6 / dt)); offs = np.arange(-W, W + 1); cnt = np.zeros(len(offs)); nex = 0; ne = nf = 0
    for r, g in ev.groupby("run"):
        e1, e2, ids = g.end_1.to_numpy(), g.end_2.to_numpy(), g.event.to_numpy()
        ne += len(e1); nf += e2.max() - e1.min() + 1
        for i, t in enumerate(e2):
            dl = e1[ids != ids[i]] - t; dl = dl[np.abs(dl) <= W]
            np.add.at(cnt, dl + W, 1); nex += 1
    rel = cnt / nex / (ne / nf)
    rows = []
    for a_, b_ in [(-6, -4), (-4, -2), (-2, -1), (-1, -0.01), (-0.01, 0.01), (0.01, 1), (1, 2), (2, 4), (4, 6)]:
        m = (offs * dt >= a_) & (offs * dt < b_)
        rows.append(dict(from_ns=a_, to_ns=b_, entries_x_average=round(rel[m].mean(), 2)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S12_entries_around_exits.csv"), index=False)
    fr2 = fr.merge(ev[["run", "event", "ion_id"]], on=["run", "event"])
    g = {}
    for r, f, i, cav in zip(fr2.run, fr2.frame, fr2.ion_id, fr2.cavity_ions.fillna("")):
        s = g.setdefault((r, f), set()); s.add(int(i)); s.update(int(x.split(":")[0]) for x in cav.split(";") if x)
    S = pd.DataFrame([(r, f, len(v)) for (r, f), v in g.items()], columns=["run", "frame", "cavity_K"])
    ent, ext = set(zip(ev.run, ev.end_1)), set(zip(ev.run, ev.end_2))
    S["entry_next"] = [int((r, f + 1) in ent) for r, f in zip(S.run, S.frame)]
    S["exit_here"] = [int((r, f) in ext) for r, f in zip(S.run, S.frame)]
    t = S.groupby("cavity_K").agg(frames=("entry_next", "size"), entries_per_100ns=("entry_next", "mean"),
                                  exits_per_100ns=("exit_here", "mean"))
    t[["entries_per_100ns", "exits_per_100ns"]] *= 100 / dt
    t.round(2).reset_index().to_csv(os.path.join(out, "S13_entries_by_cavity_k.csv"), index=False)


def s14_glu_vs_lower(T, pf, c, n_boot, out):
    """Forces at the last frame of the Glu stop vs at the first lower-ring contact, same trips, by load."""
    A = T[T.reach == 1].copy()
    A["f_glu"] = A.glu_end.astype(int) * c["stride"]
    A["f_low"] = A.sc_frame.astype(int) * c["stride"]
    base = ["Glu_ring", "DN_ring", "K_cavity", "K_filter", "K_all", "axial_pos", "radial_pos", "n_above"]
    P = pf[["run", "event", "frame"] + base + [g for g in ALL_GROUPS if g not in base]].copy()
    P["sum_rings_K"] = P.Glu_ring + P.DN_ring + P.K_cavity + P.K_filter
    P["net_all"] = P[ALL_GROUPS].sum(axis=1)
    cols = base[:5] + ["sum_rings_K", "net_all"] + base[5:]
    d = A[["run", "event", "f_glu", "f_low", "load", "out", "dest_class"]]
    for tag, f in [("glu", "f_glu"), ("low", "f_low")]:
        d = d.merge(P.rename(columns={"frame": f, **{k: f"{k}@{tag}" for k in cols}}), on=["run", "event", f])
    for k in cols:
        d[f"{k}@diff"] = d[f"{k}@low"] - d[f"{k}@glu"]
    where = [("glu", "at Glu (last frame of the stop)"), ("low", "at first lower-ring contact"),
             ("diff", "lower ring minus Glu (same trip)")]
    fn = lambda z: {f"{k}@{t}": z[f"{k}@{t}"].mean() for k in cols for t, _ in where}
    rows = []
    for load, x in [(int(l), g) for l, g in d.groupby("load")] + [("all loads", d)]:
        for grp, y in [("all", x), ("exit", x[x.out == 1]), ("not exit", x[x.out == 0]),
                       ("next stop lower ring", x[x.dest_class == "lower-ring stop"]),
                       ("next stop Glu", x[x.dest_class == "back to Glu"])]:
            if not len(y):
                continue
            b = boot(y, fn, n_boot) if y.run.nunique() > 1 else {k: (v, np.nan, np.nan) for k, v in fn(y).items()}
            for t, lab in where:
                row = dict(load=load, trips=grp, n=len(y), runs=y.run.nunique(), where=lab)
                for k in cols:
                    v, lo, hi = b[f"{k}@{t}"]
                    row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S14_forces_glu_vs_lower_ring.csv"), index=False)


def lower_trips(fr, vi, c):
    """One row per trip leaving a lower-ring stop: residue, load at the last frame of the stop, destination."""
    F = {k: g.set_index("frame") for k, g in fr.groupby(["run", "event"])}
    rows = []
    for k, st in vi.groupby(["run", "event"]):
        st = st.reset_index(drop=True); x = F.get(k)
        if x is None:
            continue
        for n, v in st.iterrows():
            res = res_of(v.site)
            if res not in c["lower"]:
                continue
            nxt = st.iloc[n + 1] if n + 1 < len(st) else None
            dest = "Exit" if nxt is None else res_of(nxt.site)
            cls = ("exit" if dest == "Exit" else "lower-ring stop" if dest in c["lower"] else
                   "Glu stop" if dest in c["glu"] else "other")
            rows.append(dict(run=k[0], event=k[1], residue=res, stop_end=int(v.end),
                             load=int(x.loc[v.end, "load"]) if v.end in x.index else np.nan,
                             dest=dest, dest_class=cls, out=int(cls == "exit")))
    return pd.DataFrame(rows).dropna(subset=["load"]).astype({"load": int})


def boot_means(y, keys, n_boot, seed=0):
    """Mean of each column in keys with a 95% CI from whole-run resamples (run sums x multinomial weights)."""
    g = y.groupby("run")[keys]
    S, N = g.sum().to_numpy(float), g.count().to_numpy(float)
    est = S.sum(0) / N.sum(0)
    if len(S) < 2:
        return {k: (e, np.nan, np.nan) for k, e in zip(keys, est)}
    W = np.random.default_rng(seed).multinomial(len(S), np.ones(len(S)) / len(S), size=n_boot).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = (W @ S) / (W @ N)
    lo, hi = np.nanpercentile(B, [2.5, 97.5], axis=0)
    return {k: (e, l, h) for k, e, l, h in zip(keys, est, lo, hi)}


def s15_lower_ring(fr, vi, pf, c, n_boot, out):
    L = lower_trips(fr, vi, c)
    groups = [(r, L[L.residue == r]) for r in sorted(L.residue.unique())]
    if len(groups) > 1:
        groups.append(("lower ring", L))
    rows = []
    for res, x in groups:
        for load, y in [(int(l), g) for l, g in x.groupby("load")] + [("all loads", x)]:
            b = boot_means(y.assign(exit_pct=100.0 * y.out), ["exit_pct"], n_boot)["exit_pct"]
            dc = y.dest_class.value_counts()
            rows.append(dict(residue=res, load=load, trips=len(y), runs=y.run.nunique(),
                             **{k: int(dc.get(k, 0)) for k in ["exit", "lower-ring stop", "Glu stop", "other"]},
                             pct_exit=round(b[0], 2), pct_exit_lo=round(b[1], 2), pct_exit_hi=round(b[2], 2)))
    pd.DataFrame(rows).to_csv(os.path.join(out, "S15_trips_from_lower_ring.csv"), index=False)

    base = ["Glu_ring", "DN_ring", "K_cavity", "K_filter", "K_all", "axial_pos", "radial_pos", "n_above"]
    P = pf[["run", "event", "frame"] + base + [g for g in ALL_GROUPS if g not in base]].copy()
    P["sum_rings_K"] = P.Glu_ring + P.DN_ring + P.K_cavity + P.K_filter
    P["net_all"] = P[ALL_GROUPS].sum(axis=1)
    cols = base[:5] + ["sum_rings_K", "net_all"] + base[5:]
    d = L.assign(f_stop=L.stop_end * c["stride"], f_after=(L.stop_end + 1) * c["stride"])
    for tag, f in [("stop", "f_stop"), ("after", "f_after")]:
        d = d.merge(P.rename(columns={"frame": f, **{k: f"{k}@{tag}" for k in cols}}), on=["run", "event", f])
    for k in cols:
        d[f"{k}@diff"] = d[f"{k}@after"] - d[f"{k}@stop"]
    where = [("stop", "at the stop (last frame)"), ("after", "first frame after leaving"),
             ("diff", "after minus stop (same trip)")]
    keys = [f"{k}@{t}" for k in cols for t, _ in where]
    groups = [(r, d[d.residue == r]) for r in sorted(d.residue.unique())]
    if len(groups) > 1:
        groups.append(("lower ring", d))
    rows = []
    for res, x in groups:
        for load, y0 in [(int(l), g) for l, g in x.groupby("load")] + [("all loads", x)]:
            for grp, y in [("all", y0), ("exit", y0[y0.out == 1]), ("not exit", y0[y0.out == 0])]:
                if not len(y):
                    continue
                b = boot_means(y, keys, n_boot)
                for t, lab in where:
                    row = dict(residue=res, load=load, trips=grp, n=len(y), runs=y.run.nunique(), where=lab)
                    for k in cols:
                        v, lo, hi = b[f"{k}@{t}"]
                        row[k], row[f"{k}_lo"], row[f"{k}_hi"] = round(v, 3), round(lo, 3), round(hi, 3)
                    rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "S15b_forces_lower_ring_stop_vs_after.csv"), index=False)


# ------------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channel", required=True, choices=sorted(CH))
    p.add_argument("--site_chain_dir", required=True)
    p.add_argument("--stop_forces_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--residue", default="residue_a5b3")
    p.add_argument("--n_boot", type=int, default=500)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    c, fr, vi, ev, st, pf = load_inputs(a)
    steps = [("S01", lambda: s01_last_stop(vi, ev, a.out_dir)),
             ("S02-S03", lambda: s02_s03_stops(st, c, a.out_dir)),
             ("S04", lambda: s04_touch_after_last(fr, vi, c, a.out_dir))]
    for name, f in steps:
        print(f"  {name} ..."); f()
    print("  trips from Glu ..."); T = glu_trips(fr, vi, c)
    s05_s06_trips(T, a.out_dir)
    s05d_trips_outcome(T, c, a.out_dir)
    print("  S05e trips from each stop residue ..."); s05e_trips_by_residue(fr, vi, c, a.out_dir)
    print("  S07 crossing ..."); crossing_table(T, pf, c, a.n_boot, a.out_dir)
    print("  S08 launch ..."); s08_launch(st, pf, a.n_boot, a.out_dir)
    print("  S09-S10 centre ..."); s09_s10_centre(pf, c, a.n_boot, a.out_dir)
    print("  S11 load-effect candidates ..."); s11_candidates(pf, T, c, a.n_boot, a.out_dir)
    print("  S12-S13 entries ..."); s12_s13_entries(fr, ev, c, a.out_dir)
    print("  S14 forces at Glu vs at the lower ring ..."); s14_glu_vs_lower(T, pf, c, a.n_boot, a.out_dir)
    print("  S15 trips from the lower ring ..."); s15_lower_ring(fr, vi, pf, c, a.n_boot, a.out_dir)
    print("  S16 distance from the axis at the lower-ring plane ..."); s16_axis(T, pf, c, a.n_boot, a.out_dir)
    print("  S17 lower half of the cavity by load ..."); s17_lower_cavity(T, pf, c, a.n_boot, a.out_dir)
    print("  S18 forces on trips from Glu by next stop ..."); s18_trips_by_next_stop(T, pf, c, a.n_boot, a.out_dir)
    print("  S19 whole force vectors on trips from Glu ..."); W = force_vectors_frame(pf)
    s19_force_vectors(T, pf, c, a.n_boot, a.out_dir, W)
    print("  S19c whole force vectors on trips from the lower ring ..."); s19c_force_vectors_lower(fr, vi, pf, c, a.n_boot, a.out_dir, W)
    print("  S20 moving-frame forces at the same depth ..."); s20_same_depth(T, pf, c, a.n_boot, a.out_dir, W)
    print(f"done: tables in {a.out_dir}")


if __name__ == "__main__":
    main()
