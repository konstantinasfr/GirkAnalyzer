#!/usr/bin/env python3
"""
aggregate_hbond_time_course.py
==============================
When does an H-bond appear during the simulation? Reads the per-frame output of
main.py --hbond_cavity_pairs (RUN*/hbond_by_cavity_ions/<pair>/per_frame.csv) and follows
chosen Glu partners over simulation TIME (not over K+ count):

    * time course     % of frames with the bond in windows of --window_ns, all runs pooled,
                      one line per subunit (GIRK1 and each GIRK2 subunit separately)
    * first formation per run: the time at which the bond is first held for --hold_ns
                      (a short flicker does not count); runs that never form it are counted
    * frame 0         is the bond there in the first frame (the starting structure)?

Made for the cryo-EM comparison: Trp106-Glu152 and Asn184-Glu152 are absent from the
GIRK1/2 structure (Kawano et al. 2026) and build up while the simulation runs.

Each system is given as  LABEL=PATH[:NS_PER_FRAME]  (default 0.075 ns per frame).

PARTNERS  --partners: residue names+numbers of the Glu partner, the FIRST residue of the pair
folder name (TRP106_2a_GLU152_2a -> TRP106). GIRK1 residues are grouped with the GIRK2 position
11 higher (TRP95.G1 with TRP106, ASP173/ASN173.G1 with ASN184), as in
aggregate_hbond_by_cavity_ions.py. Default "TRP106,TRP95,ASN184,ASP173,ASN173".

OUTPUTS  <out_dir>/
    time_course.csv             system, pair, subunit, window start/end (ns), frames, % bonded,
                                runs with the bond in that window
    first_formation.csv         system, pair, run, bonded in frame 0, first-formation time (ns)
                                or empty if never formed, % of the run's frames bonded
    first_formation_summary.csv system, pair: runs, runs that formed it, median first time
    time_course.png / .pdf      rows = systems, columns = partners, one line per subunit
    first_formation.png / .pdf  one dot per run at its first-formation time

USAGE
    R=/media/.../girk_analyser_results
    python3 aggregate_hbond_time_course.py --system "G12 WT=$R/G12" --system "G2=$R/G2:0.2"
    python3 aggregate_hbond_time_course.py --system "G12 WT=$R/G12" \\
        --system "D173N=$R/G12_D173N_4fs" --system "E141Q=$R/G12_E141Q_4fs" --out_dir $R/hbond_time_mutants
    # options: --window_ns 20  --hold_ns 1  --bond sc_sc|sc_any|any  --partners TRP106,TRP95
"""

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GIRK1_OFFSET = 11
SUB_STYLE = {"G1": ("#C8651B", "-", 2.6), "2a": ("#1f4e8c", "-", 1.7), "2b": ("#4f86c6", "--", 1.7),
             "2c": ("#8fb6e3", "-", 2.0), "2d": ("#0b2a55", ":", 1.7)}
AA1 = {"TRP": "Trp", "ASN": "Asn", "ASP": "Asp", "GLN": "Gln", "SER": "Ser", "PHE": "Phe", "THR": "Thr",
       "TYR": "Tyr", "GLU": "Glu", "ALA": "Ala"}


def natural_key(name):
    d = "".join(c for c in name if c.isdigit())
    return int(d) if d else 0


def parse_system(spec):
    if "=" not in spec:
        raise SystemExit(f"--system {spec!r}: expected LABEL=PATH[:NS_PER_FRAME]")
    label, rest = spec.split("=", 1)
    head, sep, tail = rest.rpartition(":")
    try:
        return label.strip(), Path(head if sep else rest), float(tail) if sep else 0.075
    except ValueError:
        return label.strip(), Path(rest), 0.075


def split_pair(pair):
    """TRP106_2a_GLU152_2a -> ('TRP', 106, '2a', 'GLU', 152)"""
    m = re.match(r"([A-Z]{3})(\d+)_([^_]+)_([A-Z]{3})(\d+)_([^_]+)$", pair)
    if not m:
        return None
    return m.group(1), int(m.group(2)), m.group(3), m.group(4), int(m.group(5))


def first_formation(flags, ns_per_frame, hold_ns):
    """Time (ns) of the first frame that starts a stretch of >= hold frames all bonded; None if never."""
    hold = max(1, int(round(hold_ns / ns_per_frame)))
    if len(flags) < hold:
        return None
    run = np.convolve(flags.astype(int), np.ones(hold, dtype=int), mode="valid")
    idx = np.flatnonzero(run == hold)
    return float(idx[0] * ns_per_frame) if idx.size else None


def load_system(label, base, nspf, partners, bond, window_ns, hold_ns):
    tc_rows, ff_rows = [], []
    pairs = sorted({p.name for p in base.glob("RUN*/hbond_by_cavity_ions/*") if (p / "per_frame.csv").is_file()})
    chosen = []
    for p in pairs:
        s = split_pair(p)
        if s and f"{s[0]}{s[1]}" in partners:
            chosen.append((p, s))
    if not chosen:
        raise SystemExit(f"[{label}] no pair folder in {base}/RUN*/hbond_by_cavity_ions/ starts with "
                         f"{sorted(partners)} (found: {pairs[:8]}...)")
    print(f"\n[{label}] {base}  ({nspf} ns/frame)")
    for pair, (ra, na, sub, rb, nb) in chosen:
        runs = {}
        for rd in sorted(base.glob("RUN*"), key=lambda d: natural_key(d.name)):
            f = rd / "hbond_by_cavity_ions" / pair / "per_frame.csv"
            if f.is_file():
                df = pd.read_csv(f, usecols=["frame", bond]).sort_values("frame")
                runs[rd.name] = df
        if not runs:
            continue
        pos = na + GIRK1_OFFSET if sub.upper().startswith("G1") else na
        name = f"{AA1.get(ra, ra.title())}{na}–{AA1.get(rb, rb.title())}{nb}"
        # time course: window index from the frame number (frame 0 = start of the run)
        allw = []
        for r, df in runs.items():
            fl = df[bond].to_numpy().astype(bool)
            t = (df["frame"].to_numpy() - df["frame"].iloc[0]) * nspf
            allw.append(pd.DataFrame({"run": r, "w": (t // window_ns).astype(int), "b": fl}))
            ft = first_formation(fl, nspf, hold_ns)
            ff_rows.append(dict(system=label, pair=pair, name=name, position=pos, subunit=sub, run=r,
                                bonded_frame0=int(fl[0]), first_formation_ns=round(ft, 3) if ft is not None else "",
                                pct_run_bonded=round(100 * fl.mean(), 2), run_ns=round(len(fl) * nspf, 1)))
        a = pd.concat(allw, ignore_index=True)
        g = a.groupby("w").agg(n_frames=("b", "size"), pct=("b", "mean"))
        nr = a.groupby(["w", "run"])["b"].any().groupby("w").sum()
        nruns = a.groupby("w")["run"].nunique()
        for w, row in g.iterrows():
            tc_rows.append(dict(system=label, pair=pair, name=name, position=pos, subunit=sub,
                                t_start_ns=w * window_ns, t_end_ns=(w + 1) * window_ns, n_frames=int(row.n_frames),
                                n_runs=int(nruns[w]), pct_bonded=round(100 * row.pct, 2),
                                runs_with_bond=int(nr[w])))
        f0 = sum(int(df[bond].iloc[0]) for df in runs.values())
        print(f"  {pair:24s} {len(runs):>2} runs   bonded in frame 0: {f0}/{len(runs)}   "
              f"all frames: {100 * a['b'].mean():5.1f}%")
    return pd.DataFrame(tc_rows), pd.DataFrame(ff_rows)


def sub_order(s):
    return (0 if s.upper().startswith("G1") else 1, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", required=True, help="LABEL=PATH[:NS_PER_FRAME], repeat")
    ap.add_argument("--partners", default="TRP106,TRP95,ASN184,ASP173,ASN173")
    ap.add_argument("--bond", default="sc_sc", choices=["sc_sc", "sc_any", "any"])
    ap.add_argument("--window_ns", type=float, default=20.0, help="time window for the time course (default 20 ns)")
    ap.add_argument("--hold_ns", type=float, default=1.0,
                    help="first formation = first time the bond is held this long without a break (default 1 ns)")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    partners = {p.strip().upper() for p in args.partners.split(",") if p.strip()}
    systems = [parse_system(s) for s in args.system]
    tcs, ffs = [], []
    for label, base, nspf in systems:
        tc, ff = load_system(label, base, nspf, partners, args.bond, args.window_ns, args.hold_ns)
        tcs.append(tc); ffs.append(ff)
    tc, ff = pd.concat(tcs, ignore_index=True), pd.concat(ffs, ignore_index=True)

    out = Path(args.out_dir) if args.out_dir else \
        systems[0][1].resolve().parent / ("hbond_time_" + "_".join(l.replace(" ", "-") for l, _, _ in systems))
    out.mkdir(parents=True, exist_ok=True)
    tc.to_csv(out / "time_course.csv", index=False)
    ff.to_csv(out / "first_formation.csv", index=False)
    summ = []
    for (sy, pair), g in ff.groupby(["system", "pair"], sort=False):
        t = pd.to_numeric(g["first_formation_ns"], errors="coerce")
        summ.append(dict(system=sy, pair=pair, name=g["name"].iloc[0], subunit=g["subunit"].iloc[0], n_runs=len(g),
                         bonded_frame0=int(g["bonded_frame0"].sum()), runs_formed=int(t.notna().sum()),
                         median_first_ns=round(float(t.median()), 1) if t.notna().any() else "",
                         min_first_ns=round(float(t.min()), 1) if t.notna().any() else "",
                         max_first_ns=round(float(t.max()), 1) if t.notna().any() else ""))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "first_formation_summary.csv", index=False)
    print("\nfirst formation (held >= %g ns):" % args.hold_ns)
    print(summ.to_string(index=False))

    positions = sorted(tc["position"].unique())
    labels = [l for l, _, _ in systems]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 0.7})

    # ---------- time course ----------
    fig, axes = plt.subplots(len(labels), len(positions), figsize=(4.3 * len(positions), 3.2 * len(labels) + 0.4),
                             sharey=True, squeeze=False)
    for i, sy in enumerate(labels):
        for j, pos in enumerate(positions):
            ax = axes[i, j]
            d = tc[(tc.system == sy) & (tc.position == pos)]
            for sub in sorted(d.subunit.unique(), key=sub_order):
                e = d[d.subunit == sub].sort_values("t_start_ns")
                x = (e.t_start_ns + e.t_end_ns) / 2
                c, ls, lw = SUB_STYLE.get(sub, ("#555555", "-", 1.6))
                lab = f"{e.name.iloc[0]} · {'GIRK1' if sub.upper().startswith('G1') else sub}"
                ax.plot(x, e.pct_bonded, color=c, ls=ls, lw=lw, label=lab, zorder=4 if sub == "G1" else 3)
                ax.text(x.iloc[-1] + 6, e.pct_bonded.iloc[-1], f"{e.pct_bonded.iloc[-1]:.0f}", color=c,
                        fontsize=9.5, va="center", fontweight="bold")
            ax.set_ylim(-3, 103); ax.set_yticks([0, 25, 50, 75, 100])
            ax.yaxis.grid(True, color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(" / ".join(sorted(d.name.str.split("–").str[0].unique(), key=lambda n: -int(re.sub(r"\D", "", n)))),
                             fontsize=12, fontweight="bold")
            if i == len(labels) - 1:
                ax.set_xlabel("simulation time (ns)")
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        axes[i, 0].set_ylabel(f"{sy}\n% of frames bonded", fontweight="bold", color="#2F5D9E")
    fig.suptitle(f"H-bond over simulation time ({args.window_ns:g}-ns windows, all runs pooled; "
                 f"number = last window)", fontsize=10.5, color="#5B6170")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"time_course.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # ---------- first formation, one dot per run ----------
    fig, axes = plt.subplots(len(labels), len(positions), figsize=(4.3 * len(positions), 2.6 * len(labels) + 0.4),
                             sharex=True, squeeze=False)
    tmax = float(ff["run_ns"].max())
    for i, sy in enumerate(labels):
        for j, pos in enumerate(positions):
            ax = axes[i, j]
            d = ff[(ff.system == sy) & (ff.position == pos)]
            subs = sorted(d.subunit.unique(), key=sub_order)
            for k, sub in enumerate(subs):
                e = d[d.subunit == sub]
                t = pd.to_numeric(e.first_formation_ns, errors="coerce")
                c = SUB_STYLE.get(sub, ("#555555",))[0]
                jit = np.linspace(-0.18, 0.18, len(e)) if len(e) > 1 else [0]
                ax.scatter(t.dropna(), np.array(jit)[t.notna().to_numpy()] + k, s=22, color=c, zorder=3,
                           edgecolor="white", linewidth=0.5)
                never = int(t.isna().sum())
                ax.text(tmax * 1.02, k, f"{int(t.notna().sum())}/{len(e)}" + (f"  ({never} never)" if never else ""),
                        va="center", fontsize=9)
                if t.notna().any():
                    ax.plot([t.median()] * 2, [k - 0.3, k + 0.3], color="#1B2233", lw=2, zorder=4)
            ax.set_yticks(range(len(subs)))
            ax.set_yticklabels([f"{d[d.subunit == s].name.iloc[0].split('–')[0]} · " +
                                ("GIRK1" if s.upper().startswith("G1") else s) for s in subs], fontsize=9.5)
            ax.set_xlim(-5, tmax * 1.25); ax.invert_yaxis()
            ax.xaxis.grid(True, color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == len(labels) - 1:
                ax.set_xlabel(f"first time the H-bond is held ≥ {args.hold_ns:g} ns (ns)")
        for j in range(len(positions)):
            axes[i, j].set_title(sy, loc="left", fontweight="bold", color="#2F5D9E", fontsize=11, pad=10)
    fig.suptitle("One dot per run; bar = median; right: runs that form the bond", fontsize=10.5, color="#5B6170")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"first_formation.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
