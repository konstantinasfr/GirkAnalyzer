"""
stop_forces_hbond.py
====================
Does the side chain - side chain H-bond between Asn184 and Glu152 (GIRK2 subunits) change the forces on
a permeating K+, and do ions leave more easily when it is formed?

Joins the stop_forces rows (analysis/stop_forces.py) with the H-bond per frame of
analysis/hbond_by_cavity_ions.py, already computed for every run and every frame:
    <results>/<channel>/RUN<n>/hbond_by_cavity_ions/ASN184_<s>_GLU152_<s>/per_frame.csv   (column sc_sc)

For every force row (a stop's departure or middle, the cavity exit, the escape) the H-bond is read over
the same frames as the force:
    hb_n      mean number of Asn184-Glu152 side chain - side chain bonds formed (all subunits)
    hb_any    fraction of the frames with at least one formed
    hb_site   fraction of the frames with the bond formed in the subunit of the ion's stop (stops at
              E152.<s> or N184.<s>); for exit / escape rows the subunit of the ion's last stop

Tests (pooled over runs; slopes with 95% CI from 1000 bootstrap resamples of whole runs, seed 0):
    T1  exit: cavity water force and K+ + rings + water vs hb_n, with the number of other K+ and the
        ion position as covariates (the bond and the K+ count go together, so the K+ count is controlled)
    T2  escape: the same, and escape time vs hb_n
    T3  stops at E152 / N184: water, rings and net force with the bond formed vs not (hb_site), and the
        slope controlled for the K+ count and position
    T4  stops at E152 / N184: does a stop with the bond formed end sooner (stop_ns), and is it more often
        the ion's last stop before it leaves the cavity (is_last)?
    T5  if the water-structure columns exist (newer stop_forces runs): cavity water count and dipole
        direction vs hb_n
Outputs in <out_dir>: stop_forces_hbond_rows.csv (every row with the H-bond columns) and
stop_forces_hbond_summary.txt (everything printed).
"""
import glob
import io
import os
import re
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

PAIR_GLOB = "ASN184_*_GLU152_*"
B, SEED = 1000, 0


def _frames(row):
    """The trajectory frames the force of this row was averaged over (as in stop_forces.moments_for_run)."""
    n, step, ref = int(row.n_frames), int(row.frame_step), int(row.ref_frame)
    if row.moment in ("depart", "exit", "arrive"):
        return np.arange(ref - (n - 1) * step, ref + 1, step)
    if row.moment in ("escape", "move", "launch"):
        return np.arange(ref, ref + (n - 1) * step + 1, step)
    a = ref - ((n - 1) // 2) * step                      # mid: centred on ref
    return np.arange(a, a + (n - 1) * step + 1, step)


def _subunit(site):
    m = re.match(r"^[EN](152|184)\.(\w+)$", str(site))
    return m.group(2) if m else None


def load_hbonds(base, run):
    """dict subunit -> boolean array over trajectory frames (side chain - side chain bond formed)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(base, f"RUN{run}", "hbond_by_cavity_ions", PAIR_GLOB))):
        sub = os.path.basename(d).split("_")[1]
        f = os.path.join(d, "per_frame.csv")
        if not os.path.exists(f):
            continue
        t = pd.read_csv(f, usecols=["frame", "sc_sc"])
        arr = np.zeros(int(t.frame.max()) + 1, dtype=bool)
        arr[t.frame.to_numpy()] = t.sc_sc.astype(bool).to_numpy()
        out[sub] = arr
    return out


def attach_hbonds(df, bases):
    """Add hb_n, hb_any, hb_site to the force rows (df: stop_forces rows with a 'channel' column)."""
    df = df.copy()
    last_sub = (df[df.moment_class == "depart_last"].assign(_s=lambda d: d.site.map(_subunit))
                .set_index(["channel", "run", "event"])._s)
    hb_n, hb_any, hb_site = (np.full(len(df), np.nan) for _ in range(3))
    missing = []
    for (ch, run), idx in df.groupby(["channel", "run"]).groups.items():
        hb = load_hbonds(bases[ch], run)
        if not hb:
            missing.append(f"{ch} RUN{run}")
            continue
        for k in idx:
            r = df.loc[k]
            fr = _frames(r)
            states = np.array([[a[f] if f < len(a) else False for f in fr] for a in hb.values()])
            j = df.index.get_loc(k)
            hb_n[j] = states.sum(0).mean()
            hb_any[j] = states.any(0).mean()
            sub = _subunit(r.site) if r.moment in ("depart", "mid") else last_sub.get((ch, run, r.event))
            if sub in hb:
                hb_site[j] = np.mean([hb[sub][f] if f < len(hb[sub]) else False for f in fr])
    df["hb_n"], df["hb_any"], df["hb_site"] = hb_n, hb_any, hb_site
    if missing:
        print(f"no Asn184-Glu152 per_frame.csv for: {', '.join(missing)}")
    return df


def fit(s, y, X, rng):
    s = s.dropna(subset=[y] + X)
    if len(s) < 10 or s.run.nunique() < 3:
        return f"(too few rows: {len(s)})"
    runs = s.run.unique()
    idx = {r: np.where(s.run.values == r)[0] for r in runs}
    Xm = np.column_stack([np.ones(len(s))] + [s[x].to_numpy(float) for x in X])
    Y = s[y].to_numpy(float)

    def f(ii):
        return np.linalg.lstsq(Xm[ii], Y[ii], rcond=None)[0][1:]

    est = f(np.arange(len(s)))
    bs = np.array([f(np.concatenate([idx[r] for r in rng.choice(runs, len(runs))])) for _ in range(B)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return "  ".join(f"{x} {e:+.2f} [{l:+.2f},{h:+.2f}]" for x, e, l, h in zip(X, est, lo, hi)) + \
        f"   (n={len(s)}, runs={len(runs)})"


def report(df):
    rng = np.random.default_rng(SEED)
    F = ["K_all", "rings", "water_cavity", "protein_rest", "total_core"]
    W = [c for c in ("wcav_n", "wcav_dip", "wnear_above_n", "wnear_above_dip", "wnear_below_n",
                     "wnear_below_dip", "wshell_n") if c in df]
    for ch in df.channel.unique():
        c = df[df.channel == ch]
        print(f"\n{'#' * 30} {ch} {'#' * 30}")
        print(f"rows with H-bond data: {int(c.hb_n.notna().sum())} of {len(c)}")
        for mom in ("exit", "escape"):
            s = c[c.moment == mom].copy()
            s["hb_on"] = s.hb_any > 0.5
            print(f"\n== T{1 if mom == 'exit' else 2}  {mom}: mean force with / without an Asn184-Glu152 bond "
                  f"(at least one subunit, most of the window)")
            print(s.groupby("hb_on")[F + ["load"]].mean().round(2).assign(n=s.groupby("hb_on").size()).to_string())
            for y in ("water_cavity", "total_core", "K_all", "rings"):
                print(f"   {y:13s} ~ hb_n + load + position: {fit(s, y, ['hb_n', 'load', 'axial_pos'], rng)}")
            if mom == "escape":
                print(f"   escape time (ns) ~ hb_n + load:       {fit(s, 'duration_ns', ['hb_n', 'load'], rng)}")
            for w in W:
                print(f"   {w:15s} ~ hb_n + load + position: {fit(s, w, ['hb_n', 'load', 'axial_pos'], rng)}")
        st = c[c.moment.isin(["depart", "mid"]) & c.site.astype(str).str.match(r"^[EN](152|184)\.")].copy()
        st["kind"] = np.where(st.site.str.startswith("E"), "Glu152", "Asn184")
        st["hb_on"] = st.hb_site > 0.5
        print("\n== T3  stops at Glu152 / Asn184 (mid-stop): forces with / without the bond in that subunit")
        m = st[st.moment == "mid"]
        print(m.groupby(["kind", "hb_on"])[F].mean().round(2).assign(n=m.groupby(["kind", "hb_on"]).size()).to_string())
        for kind in ("Glu152", "Asn184"):
            mk = m[m.kind == kind]
            for y in ("water_cavity", "rings", "total_core"):
                print(f"   {kind} {y:13s} ~ hb_site + load + position: "
                      f"{fit(mk, y, ['hb_site', 'load', 'axial_pos'], rng)}")
        print("\n== T4  do stops with the bond end sooner, and are they more often the last stop?")
        d = st[st.moment == "depart"]
        print(d.groupby(["kind", "hb_on"]).agg(stop_ns=("stop_ns", "mean"), last_stop=("is_last", "mean"),
                                               n=("is_last", "size")).round(3).to_string())
        for kind in ("Glu152", "Asn184"):
            dk = d[d.kind == kind]
            print(f"   {kind} stop_ns ~ hb_site + load: {fit(dk, 'stop_ns', ['hb_site', 'load'], rng)}")
            print(f"   {kind} is_last ~ hb_site + load: {fit(dk, 'is_last', ['hb_site', 'load'], rng)}")


def run_hbond_tests(df, bases, out_dir):
    """df: pooled stop_forces rows (aggregate_stop_forces.load_channel); bases: channel label -> results folder."""
    df = df[df.moment_class != "escape"]                 # the pooled duplicate of the escape rows
    df = attach_hbonds(df, bases)
    df.to_csv(os.path.join(out_dir, "stop_forces_hbond_rows.csv"), index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(__doc__)
        report(df)
    text = buf.getvalue()
    print(text)
    with open(os.path.join(out_dir, "stop_forces_hbond_summary.txt"), "w") as fh:
        fh.write(text)
    print(f"saved {out_dir}/stop_forces_hbond_rows.csv and stop_forces_hbond_summary.txt")
