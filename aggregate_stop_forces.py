"""
aggregate_stop_forces.py
========================
Pools RUN*/stop_forces/stop_forces_RUN*.csv (analysis/stop_forces.py) and asks how the electrostatic
force along the pore axis on a permeating K+ depends on the number of other K+ in the cavity.

Moments (from the stops in visits.csv):
    depart_last    the end of the ion's LAST stop (it next leaves the cavity)
    depart_other   the end of every other stop (it next moves to another residue)
    mid            the middle of every stop (the ion while it is held)
    exit           the last window before the ion leaves the cavity (end_2)
    escape         ONE mean per permeating ion over every frame from the end of its last stop to end_2
                   (escape_after_stop), or, for ions that never stopped, from end_1 to end_2
                   (escape_direct); "escape" pools both.
    launch         the first window after leaving EVERY stop (to the next stop or end_2 at most) Grouped by the number of other K+ in the
                   cavity averaged over those frames (load_mean, rounded), so the pooled value at
                   each load is a mean of per-ion means.
Force sources: K+ (cavity, filter, other), Glu ring, Asp/Asn ring, cavity water, rest of the protein.
    total_core     cavity + filter K+ + Glu ring + Asp/Asn ring + cavity water (K_other reported only)
    total_protein  total_core + rest of the protein
(other water, Cl- and lipids are in the per-run tables but in neither total). kcal/mol/A, POSITIVE = pushed out of the cavity (1 kcal/mol/A = 69.5 pN).

Outputs (in --out_dir):
    stop_forces_all.csv        every row of every run, with the channel
    stop_forces_by_load.csv    per channel, moment and load: rows, runs, mean of every source, and a
                               95% CI of the mean (20,000 bootstrap resamples of whole runs, seed 0)
    stop_forces_by_load.png    departure from the last stop: K+, rings, cavity water, rest of protein, both totals
    stop_forces_depart_vs_mid.png   total_core and K+ push at departure vs mid-stop, all stops
    stop_forces_escape_by_load.png  the same sources as by_load.png, per-ion escape means (pooled)
    stop_forces_move_vs_escape.csv  departures caught again (move) vs departures from the last stop that
                               get out (escape_after_stop), per channel and load: means, escape - move
                               with a run-bootstrap 95% CI, share of moves reaching the escape median
    stop_forces_arrive_vs_exit.csv  the same for the last --window_ns before reaching the next residue
                               (arrive) vs the last --window_ns before leaving the cavity (exit)
    stop_forces_launch_by_site.csv, stop_forces_launch_matched.csv
                               the first --window_ns after leaving a stop (launch): launches that get out
                               (from the last stop) minus launches caught by the next residue, from the same
                               residue at the same load, per cell and matched over cells (run-bootstrap CI)
    stop_forces_frames_all.csv.gz   every per-frame trace (stop_forces_frames_RUN*.csv.gz) pooled, with the channel
    stop_forces_magnitude_by_load.png, stop_forces_escape_magnitude_by_load.png
                               the same with the force magnitude |F| instead of the axial component
Every source has its axial component (column S, + = out of the cavity) and its magnitude (S_mag,
the mean of per-frame |F|); stop_forces_by_load.csv has the mean and 95% CI of both.

GIRK1/2 is read from RUN*/stop_forces (every 5th frame, matching GIRK2) unless --g12_every_frame
(RUN*/stop_forces_every_frame); GIRK2 always from RUN*/stop_forces.

    python3 aggregate_stop_forces.py --g12 /path/girk_analyser_results/G12 \
        --g2 /path/girk_analyser_results/G2 --out_dir /path/girk_analyser_results/stop_forces_pooled
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SOURCES = ["K_cavity", "K_filter", "K_other", "Glu_ring", "DN_ring", "protein_rest", "water_cavity",
           "water_other", "Cl", "other"]
CHANNELS = {"GIRK1/2": "#1F6FD1", "GIRK2": "#D9601F"}
N_BOOT, SEED, MIN_N = 20000, 0, 10


def load_channel(base, label, folder="stop_forces"):
    files = sorted(glob.glob(os.path.join(base, "RUN*", folder, "stop_forces_RUN*.csv")))
    if not files:
        raise SystemExit(f"no stop_forces_RUN*.csv under {base}/RUN*/{folder}/")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["channel"] = label
    df["moment_class"] = np.where(df.moment == "depart", np.where(df.is_last == 1, "depart_last", "depart_other"),
                                  df.moment)
    esc = df.moment == "escape"
    if esc.any():
        df.loc[esc, "moment_class"] = np.where(df.loc[esc, "direct"] == 1, "escape_direct", "escape_after_stop")
        # the load an escaping ion felt: other K+ in the cavity averaged over its escape frames
        df.loc[esc, "load"] = df.loc[esc, "load_mean"].round()
        pooled = df[esc].copy()
        pooled["moment_class"] = "escape"
        df = pd.concat([df, pooled], ignore_index=True)
    mv = df.moment == "move"
    if mv.any():                                       # like escape: the load averaged over the move's frames
        df.loc[mv, "load"] = df.loc[mv, "load_mean"].round()
    if "K_all" not in df:                              # older files without the combined columns
        df["K_all"] = df[["K_cavity", "K_filter"]].sum(axis=1)
        df["rings"] = df[["Glu_ring", "DN_ring"]].sum(axis=1)
    elif "k_other_in_totals" not in df:
        # files written before K_other was taken out of K_all / total_core / total_protein: the axial and
        # x, y, z means are sums over groups, so K_other is subtracted exactly; magnitudes and perpendicular
        # parts are not sums, so they are blanked (rerun --stop_forces_only to get them back)
        for comp in ["", "_x", "_y", "_z"]:
            if "K_other" + comp not in df:
                continue
            for c in ["K_all", "total_core", "total_protein"]:
                if c + comp in df:
                    df[c + comp] = df[c + comp] - df["K_other" + comp]
        for c in [x for x in df.columns if x.startswith("total_protein_c")]:
            df[c] = df[c] - df["K_other"]
        for c in ["K_all", "total_core", "total_protein"]:
            for m in ("_mag", "_perp"):
                if c + m in df:
                    df[c + m] = np.nan
        print(f"{label}: older stop_forces files - K_other subtracted from K_all / total_core / total_protein "
              f"(axial, x, y, z); their _mag and _perp blanked until --stop_forces_only is rerun")
    df["k_other_in_totals"] = 0
    print(f"{label}: {len(files)} runs, {int((df.moment == 'depart').sum())} stops, "
          f"{int((df.moment == 'exit').sum())} exits, "
          f"{int((df.moment_class == 'escape_after_stop').sum())} escapes after a stop, "
          f"{int((df.moment_class == 'escape_direct').sum())} direct escapes")
    return df


def boot_ci(sub, col, rng):
    """95% CI of the pooled mean of `col`, resampling whole runs."""
    g = sub.groupby("run")[col].agg(["sum", "count"])
    if len(g) < 2:
        return np.nan, np.nan
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s, c = g["sum"].to_numpy()[idx].sum(1), g["count"].to_numpy()[idx].sum(1)
    m = s / c
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def by_load(df):
    rng = np.random.default_rng(SEED)
    cols = SOURCES + ["K_all", "rings", "total_core", "total_protein"]
    cols += [f"{c}_mag" for c in cols if f"{c}_mag" in df]
    cols += [c for c in ("wcav_n", "wcav_dip", "wnear_above_n", "wnear_below_n", "wnear_above_dip",
                         "wnear_below_dip", "wshell_n") if c in df]
    rows = []
    for (ch, mc, k), sub in df.dropna(subset=["load"]).groupby(["channel", "moment_class", "load"]):
        r = dict(channel=ch, moment=mc, load=int(k), n=len(sub), runs=sub.run.nunique())
        for c in cols:
            r[c] = round(sub[c].mean(), 3)
        for c in [b + m for b in ("total_core", "total_protein", "K_all", "rings", "water_cavity", "protein_rest")
                  for m in ("", "_mag") if b + m in df]:
            lo, hi = boot_ci(sub, c, rng)
            r[f"{c}_lo"], r[f"{c}_hi"] = round(lo, 3), round(hi, 3)
        rows.append(r)
    return pd.DataFrame(rows)


MOVE_COLS = ["K_cavity", "K_filter", "K_all", "Glu_ring", "DN_ring", "rings", "water_cavity", "protein_rest",
             "total_core", "total_protein", "K_cavity_mag", "K_cavity_perp", "wnear_above_n", "wnear_below_n"]


def caught_vs_out(df, out_dir, caught="move", out="escape_after_stop", fname="stop_forces_move_vs_escape.csv",
                  title="the whole trip from a stop: caught by the next residue (move) vs out of the cavity "
                        "(escape after the last stop)", n_boot=1000, seed=0):
    """Departures that are caught again vs departures from the last stop that get out, per channel and
    load (other K+ in the cavity). Writes <fname>: means of both, out - caught with a run-bootstrap 95% CI,
    and the share of caught rows whose total_core / K_cavity reaches the median of the out rows at that
    load (_reaching_out_median_pct) and over all loads together (_reaching_pooled_out_median_pct)."""
    rng = np.random.default_rng(seed)
    d0 = df
    if out == "exit":                                   # only ions that stopped, as for escape_after_stop
        stopped = df[df.moment_class == "escape_after_stop"][["channel", "run", "event"]]
        ex = df[df.moment_class == "exit"].merge(stopped, on=["channel", "run", "event"])
        d0 = pd.concat([df[df.moment_class != "exit"], ex], ignore_index=True)
    rows = []
    for ch in CHANNELS:
        d = d0[(d0.channel == ch) & d0.moment_class.isin([caught, out])].dropna(subset=["load"])
        if not (d.moment_class == caught).any():
            continue
        pooled = {c: d[d.moment_class == out][c].median() for c in ("total_core", "K_cavity") if c in d}
        for k, g in d.groupby("load"):
            cg, og = g[g.moment_class == caught], g[g.moment_class == out]
            if len(cg) < MIN_N or len(og) < MIN_N:
                continue
            r = dict(channel=ch, load=int(k), n_caught=len(cg), n_out=len(og), runs=g.run.nunique(),
                     p_out=round(100 * len(og) / len(g), 1))
            runs = g.run.unique()
            G = {x: g[g.run == x] for x in runs}
            boots = [pd.concat([G[x] for x in rng.choice(runs, len(runs))]) for _ in range(n_boot)]
            for c in [c for c in MOVE_COLS if c in g and g[c].notna().any()]:
                r[f"{c}_caught"], r[f"{c}_out"] = cg[c].mean(), og[c].mean()
                diff = [b[b.moment_class == out][c].mean() - b[b.moment_class == caught][c].mean() for b in boots]
                r[f"{c}_diff"] = r[f"{c}_out"] - r[f"{c}_caught"]
                r[f"{c}_diff_lo"], r[f"{c}_diff_hi"] = np.nanpercentile(diff, [2.5, 97.5])
            for c, med in pooled.items():
                r[f"{c}_reaching_out_median_pct"] = round(100 * (cg[c] >= og[c].median()).mean(), 1)
                r[f"{c}_reaching_pooled_out_median_pct"] = round(100 * (cg[c] >= med).mean(), 1)
            rows.append(r)
    if not rows:
        return
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, fname), index=False)
    print(f"\n{fname}: {title}; mean axial force (kcal/mol/A, + = out), out - caught with run-bootstrap 95% CI:")
    for r in rows:
        print(f"  {r['channel']} load {r['load']}: {r['n_caught']} caught, {r['n_out']} out ({r['p_out']}% get out)")
        for c in ("K_cavity", "K_filter", "rings", "water_cavity", "protein_rest", "total_core"):
            if f"{c}_caught" in r:
                print(f"     {c:13s} caught {r[c + '_caught']:+6.2f}  out {r[c + '_out']:+6.2f}  "
                      f"diff {r[c + '_diff']:+.2f} [{r[c + '_diff_lo']:+.2f},{r[c + '_diff_hi']:+.2f}]")
        print(f"     caught rows reaching the median of the out rows (this load / all loads): K_cavity "
              f"{r.get('K_cavity_reaching_out_median_pct')}% / {r.get('K_cavity_reaching_pooled_out_median_pct')}%")


LAUNCH_COLS = ["K_cavity", "K_filter", "K_all", "Glu_ring", "DN_ring", "rings", "water_cavity", "protein_rest",
               "total_core", "total_protein", "axial_pos", "axial_pos_mean", "axial_pos_end", "duration_ns",
               "wnear_above_n", "wnear_below_n"]


def launch_by_site(df, out_dir, n_boot=1000, seed=0, min_n=5):
    """The first window after leaving a stop (launch): launches that go on to leave the cavity (from the
    ion's last stop) vs launches caught by the next residue, from the SAME residue at the SAME load.

    Cells = channel x residue left (Glu152, Asp173, ...) x load (other K+ in the cavity at the first frame
    after the stop). A cell needs >= min_n launches of each kind. Writes
      stop_forces_launch_by_site.csv  per cell: n_out, n_caught, p_out, mean of every column for both, out - caught
      stop_forces_launch_matched.csv  per channel (residue = "all") and per channel x residue: out - caught
                                      averaged over the cells, weighted by n_out, with a 95% CI from 1000
                                      bootstrap resamples of whole runs (seed 0)
    axial_pos_mean / axial_pos_end check that both kinds start from the same place."""
    d = df[df.moment == "launch"].dropna(subset=["load"]).copy()
    if d.empty:
        return
    d["res"] = d.site.astype(str).str.split(".").str[0]
    d["out"] = (d.is_last == 1).astype(int)
    d["load"] = d.load.astype(int)
    cols = [c for c in LAUNCH_COLS if c in d and d[c].notna().any()]
    rng = np.random.default_rng(seed)
    cells, matched = [], []
    for ch in CHANNELS:
        dc = d[d.channel == ch]
        if dc.empty:
            continue
        ok = []
        for (res, k), g in dc.groupby(["res", "load"]):
            o, c = g[g.out == 1], g[g.out == 0]
            r = dict(channel=ch, residue=res, load=k, n_out=len(o), n_caught=len(c), runs=g.run.nunique(),
                     p_out=round(100 * len(o) / len(g), 1))
            for x in cols:
                r[f"{x}_out"], r[f"{x}_caught"] = o[x].mean(), c[x].mean()
                r[f"{x}_diff"] = r[f"{x}_out"] - r[f"{x}_caught"]
            cells.append(r)
            if len(o) >= min_n and len(c) >= min_n:
                ok.append((res, k))
        if not ok:
            continue
        dk = dc[[(a, b) in set(ok) for a, b in zip(dc.res, dc.load)]]
        runs = np.sort(dk.run.unique())
        ridx = {r: i for i, r in enumerate(runs)}
        W = rng.multinomial(len(runs), np.ones(len(runs)) / len(runs), size=n_boot).astype(float)  # run weights
        W = np.vstack([np.ones(len(runs)), W])                                                    # row 0 = data
        for res in sorted({a for a, _ in ok}) + ["all"]:
            keys = [(a, b) for a, b in ok if res == "all" or a == res]
            r = dict(channel=ch, residue=res, cells=len(keys),
                     n_out=int(sum(((dk.res == a) & (dk.load == b) & (dk.out == 1)).sum() for a, b in keys)),
                     n_caught=int(sum(((dk.res == a) & (dk.load == b) & (dk.out == 0)).sum() for a, b in keys)))
            for x in cols:
                num = np.zeros(n_boot + 1)
                wsum = np.zeros(n_boot + 1)
                for a, b in keys:
                    m = []
                    for flag in (1, 0):
                        g = dk[(dk.res == a) & (dk.load == b) & (dk.out == flag)].dropna(subset=[x])
                        S = np.zeros(len(runs)); N = np.zeros(len(runs))
                        np.add.at(S, g.run.map(ridx).to_numpy(), g[x].to_numpy())
                        np.add.at(N, g.run.map(ridx).to_numpy(), 1)
                        m.append((W @ S, W @ N))
                    (so, no), (sc, nc) = m
                    with np.errstate(invalid="ignore", divide="ignore"):
                        diff = so / no - sc / nc
                    good = np.isfinite(diff)
                    num[good] += no[good] * diff[good]
                    wsum[good] += no[good]
                with np.errstate(invalid="ignore", divide="ignore"):
                    est = num / wsum
                r[f"{x}_diff"] = est[0]
                r[f"{x}_diff_lo"], r[f"{x}_diff_hi"] = np.nanpercentile(est[1:], [2.5, 97.5])
            matched.append(r)
    pd.DataFrame(cells).to_csv(os.path.join(out_dir, "stop_forces_launch_by_site.csv"), index=False)
    if not matched:
        return
    pd.DataFrame(matched).to_csv(os.path.join(out_dir, "stop_forces_launch_matched.csv"), index=False)
    print("\nstop_forces_launch_matched.csv: first window after leaving a stop, launches that get out minus "
          "launches caught by the next residue, same residue and load (kcal/mol/A, + = out; positions in A):")
    for r in matched:
        print(f"  {r['channel']} {r['residue']}: {r['n_out']} out, {r['n_caught']} caught, {r['cells']} cells")
        for x in ("K_cavity", "K_filter", "rings", "water_cavity", "protein_rest", "total_core", "axial_pos",
                  "axial_pos_mean"):
            if f"{x}_diff" in r:
                print(f"     {x:15s} {r[x + '_diff']:+.2f} [{r[x + '_diff_lo']:+.2f},{r[x + '_diff_hi']:+.2f}]")


def pool_frames(a, out_dir):
    """Pool the per-frame traces (RUN*/<folder>/stop_forces_frames_RUN*.csv.gz) into
    stop_forces_frames_all.csv.gz, with the channel, so any window can be rebuilt without a rerun."""
    parts = []
    for lab, base, folder in (("GIRK1/2", a.g12, "stop_forces_every_frame" if a.g12_every_frame else "stop_forces"),
                              ("GIRK2", a.g2, "stop_forces")):
        if not base:
            continue
        files = sorted(glob.glob(os.path.join(base, "RUN*", folder, "stop_forces_frames_RUN*.csv.gz")))
        if files:
            parts.append(pd.concat([pd.read_csv(f) for f in files], ignore_index=True).assign(channel=lab))
            print(f"{lab}: per-frame traces from {len(files)} runs, {sum(len(p) for p in parts[-1:])} ion-frames")
    if parts:
        f = os.path.join(out_dir, "stop_forces_frames_all.csv.gz")
        pd.concat(parts, ignore_index=True).to_csv(f, index=False, compression="gzip")
        print(f"saved {f}")


def plot_by_load(t, out, moment="depart_last", ylabel="Axial force at departure\n(kcal/mol/Å, + = out)",
                 xlabel="Other K⁺ in the cavity", suffix=""):
    """suffix "" = axial component, "_mag" = magnitude."""
    parts = [("K_all", "cavity + filter K⁺", "#7B3294", "-"), ("rings", "Glu + Asp/Asn rings", "#C51B7D", "-"),
             ("water_cavity", "cavity water", "#4393C3", "-"), ("protein_rest", "rest of protein", "#999999", "-"),
             ("total_core", "K⁺ + rings + cavity water", "#000000", "-"),
             ("total_protein", "… + rest of protein", "#000000", "--")]
    chans = [ch for ch in CHANNELS if (t.channel == ch).any()]
    fig, axes = plt.subplots(1, len(chans), figsize=(1.0 + 3.8 * len(chans), 3.0), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, ch in zip(axes, chans):
        s = t[(t.channel == ch) & (t.moment == moment) & (t.n >= MIN_N)].sort_values("load")
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        for col, lab, c, ls in parts:
            col += suffix
            if col not in s:
                continue
            lw = 2.0 if col.startswith("total") else 1.2
            ax.plot(s.load, s[col], marker="o", ls=ls, color=c, lw=lw, ms=3.5, label=lab)
            if f"{col}_lo" in s:
                ax.fill_between(s.load, s[f"{col}_lo"], s[f"{col}_hi"], color=c, alpha=0.15, lw=0)
        for x, n in zip(s.load, s.n):
            ax.text(x, ax.get_ylim()[0], f"n={n}", ha="center", va="bottom", fontsize=6, color="#777777")
        ax.set_title(ch, color=CHANNELS[ch], fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_xticks(s.load)
    axes[0].set_ylabel(ylabel)
    axes[-1].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"saved {out}")


def plot_depart_vs_mid(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, col, title in zip(axes, ("total_core", "K_all"), ("K⁺ + rings + cavity water", "From cavity + filter K⁺")):
        ax.axhline(0, color="#bbbbbb", lw=0.8)
        for ch, c in CHANNELS.items():
            for mom, ls in (("depart", "-"), ("mid", "--")):
                s = df[(df.channel == ch) & (df.moment == mom)].groupby("load")[col].agg(["mean", "count"])
                s = s[s["count"] >= MIN_N]
                ax.plot(s.index, s["mean"], ls, marker="o", ms=3, color=c, lw=1.4,
                        label=f"{ch}, {'end of stop' if mom == 'depart' else 'mid-stop'}")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Other K⁺ in the cavity")
    axes[0].set_ylabel("Axial force (kcal/mol/Å, + = out)")
    axes[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--g12", default=None, help="results folder with RUN*/stop_forces (GIRK1/2)")
    p.add_argument("--g2", default=None, help="results folder with RUN*/stop_forces (GIRK2)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--g12_every_frame", action="store_true",
                   help="GIRK1/2 from RUN*/stop_forces_every_frame (every 0.075 ns frame) instead of "
                        "RUN*/stop_forces (every 5th frame, 0.375 ns, matching GIRK2's 0.4 ns)")
    p.add_argument("--hbond", action="store_true",
                   help="also test the Asn184-Glu152 side chain - side chain H-bond against the forces, from "
                        "RUN*/hbond_by_cavity_ions/ASN184_*_GLU152_*/per_frame.csv (analysis/stop_forces_hbond.py)")
    a = p.parse_args()
    if not (a.g12 or a.g2):
        p.error("give --g12, --g2 or both")
    os.makedirs(a.out_dir, exist_ok=True)
    parts = []
    if a.g12:
        parts.append(load_channel(a.g12, "GIRK1/2", "stop_forces_every_frame" if a.g12_every_frame else "stop_forces"))
    if a.g2:
        parts.append(load_channel(a.g2, "GIRK2"))
    df = pd.concat(parts, ignore_index=True)
    df[df.moment_class != "escape"].to_csv(os.path.join(a.out_dir, "stop_forces_all.csv"), index=False)
    t = by_load(df)
    t.to_csv(os.path.join(a.out_dir, "stop_forces_by_load.csv"), index=False)
    print("\nDeparture from the last stop, mean axial force (kcal/mol/A, + = out):")
    show = t[t.moment == "depart_last"][["channel", "load", "n", "runs", "K_all", "rings", "water_cavity",
                                         "protein_rest", "total_core", "total_core_lo", "total_core_hi",
                                         "total_protein"]]
    print(show.to_string(index=False))
    for c in ("total_protein_c12", "total_protein_c16", "total_protein_c20", "total_protein_c25"):
        if c in df:
            print(f"  cutoff check, mean {c}: " + ", ".join(
                f"{ch} {df[(df.channel == ch) & (df.moment == 'depart')][c].mean():+.2f}" for ch in CHANNELS if (df.channel == ch).any()))
    plot_by_load(t, os.path.join(a.out_dir, "stop_forces_by_load.png"))
    plot_depart_vs_mid(df, os.path.join(a.out_dir, "stop_forces_depart_vs_mid.png"))
    if "total_core_mag" in t:
        plot_by_load(t, os.path.join(a.out_dir, "stop_forces_magnitude_by_load.png"), suffix="_mag",
                     ylabel="Force magnitude at departure\n(kcal/mol/Å)")
    if (t.moment == "escape").any():
        print("\nEscape (end of last stop, or filter exit, to leaving the cavity), mean of per-ion means:")
        show = t[t.moment.str.startswith("escape")][["channel", "moment", "load", "n", "runs", "K_all", "rings",
                                                     "water_cavity", "protein_rest", "total_core", "total_core_lo",
                                                     "total_core_hi", "total_protein"]]
        print(show.to_string(index=False))
        e = df[df.moment_class == "escape"]
        print("  escape duration (ns), median: " + ", ".join(
            f"{ch} {e[e.channel == ch].duration_ns.median():.2f}" for ch in CHANNELS if (df.channel == ch).any()))
        plot_by_load(t, os.path.join(a.out_dir, "stop_forces_escape_by_load.png"), moment="escape",
                     ylabel="Mean axial force during escape\n(kcal/mol/Å, + = out)",
                     xlabel="Other K⁺ in the cavity (mean over escape)")
        if "total_core_mag" in t:
            plot_by_load(t, os.path.join(a.out_dir, "stop_forces_escape_magnitude_by_load.png"), moment="escape",
                         suffix="_mag", ylabel="Mean force magnitude during escape\n(kcal/mol/Å)",
                         xlabel="Other K⁺ in the cavity (mean over escape)")

    if (df.moment == "move").any():
        caught_vs_out(df, a.out_dir)
    if (df.moment == "arrive").any():
        caught_vs_out(df, a.out_dir, caught="arrive", out="exit", fname="stop_forces_arrive_vs_exit.csv",
                      title="the last window before reaching the next residue (arrive) vs the last window "
                            "before leaving the cavity (exit, ions that stopped)")

    if (df.moment == "launch").any():
        launch_by_site(df, a.out_dir)
    pool_frames(a, a.out_dir)

    if a.hbond:
        from analysis.stop_forces_hbond import run_hbond_tests
        bases = {lab: b for lab, b in (("GIRK1/2", a.g12), ("GIRK2", a.g2)) if b}
        run_hbond_tests(df, bases, a.out_dir)

if __name__ == "__main__":
    main()
