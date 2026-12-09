"""
Numbers for Results paragraph 2: "K+ ions stop first, and spend their time, at GIRK1".

Reads only files written by aggregate_site_chain.py:
    <SYSTEM>/aggregated_site_chain/<RES>/residue_a5b3/events.csv   one row per permeating ion
    <SYSTEM>/aggregated_site_chain/<RES>/residue_a5b3/visits.csv   one row per stop (visit)
GIRK1/2: RES = t3.5_d10_stride5 (0.375 ns per frame)
GIRK2  : RES = t3.5_d2          (0.4 ns per frame)

Definitions (as in aggregate_site_chain.py):
  - ion       : a K+ that left the selectivity filter (end_1) after equilibration and
                later left the cavity (end_2); ions present at frame 0 or entering before
                the equilibration start are excluded.
  - stop/visit: the residue nearest to the ion within 3.5 A for >= 2 consecutive frames.
  - direct    : ion with n_visits == 0 (SF -> Exit).
  - first stop: the visit with visit == 0 of each ion.
  - time      : residue_frames * frame_ns, summed over all visits.

Statistics:
  - 95% CI of a share: bootstrap over runs (resample whole runs, 20,000 times, seed 0).
  - GIRK1 share vs 25%: exact one-sided binomial test.
  - GIRK2 subunits: chi-square test against equal use (df = 3).

Usage:
  python3 paragraph2_first_stops.py --results /path/to/girk_analyser_results
  (writes paragraph2_numbers.txt next to this script unless --out is given)
"""
import argparse
from math import comb, exp, lgamma, log
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEMS = {"GIRK1/2": ("G12", "t3.5_d10_stride5", 0.375),
           "GIRK2":   ("G2",  "t3.5_d2",          0.4)}
N_BOOT, SEED = 20000, 0


def subunit(site):            # "D173.G1" -> "G1", "E152.2a" -> "2a"
    return site.split(".")[1]


def residue(site):            # "D173.G1" -> "D173"
    return site.split(".")[0]


def binom_sf(k, n, p):        # P(X >= k), exact
    return sum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def chi2_sf_df3(x):           # survival function of chi-square, df = 3
    from math import erf, sqrt, pi
    return 1 - erf(sqrt(x / 2)) + sqrt(2 * x / pi) * exp(-x / 2)


def boot_share(df, mask_col, rng):
    """CI of sum(mask)/n, resampling whole runs."""
    g = df.groupby("run")[mask_col].agg(["sum", "size"])
    k, n = g["sum"].values, g["size"].values
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s = k[idx].sum(1) / n[idx].sum(1)
    return 100 * np.percentile(s, 2.5), 100 * np.percentile(s, 97.5)


def boot_time_share(v, mask_col, rng):
    g = v.assign(t_sel=v.t * v[mask_col]).groupby("run")[["t_sel", "t"]].sum()
    a, b = g.t_sel.values, g.t.values
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s = a[idx].sum(1) / b[idx].sum(1)
    return 100 * np.percentile(s, 2.5), 100 * np.percentile(s, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="folder that holds G12/ and G2/")
    ap.add_argument("--out", default=str(Path(__file__).with_name("paragraph2_numbers.txt")))
    a = ap.parse_args()
    out = []
    P = out.append
    for name, (sysd, res, dt) in SYSTEMS.items():
        rng = np.random.default_rng(SEED)
        d = Path(a.results) / sysd / "aggregated_site_chain" / res / "residue_a5b3"
        e = pd.read_csv(d / "events.csv")
        v = pd.read_csv(d / "visits.csv")
        v["t"] = v.residue_frames * dt
        v["sub"] = v.site.map(subunit)
        v["res"] = v.site.map(residue)
        first = v[v.visit == 0].copy()
        n_ion, n_first = len(e), len(first)
        n_direct = int((e.n_visits == 0).sum())
        e["direct"] = e.n_visits == 0

        P("=" * 78)
        P(f"{name}   files: {d}")
        P(f"frame = {dt} ns, stop = nearest residue within 3.5 A for >= 2 frames ({2*dt:g} ns)")
        P("=" * 78)
        P(f"runs with ions: {e.run.nunique()}   permeating ions: {n_ion}   stops (visits): {len(v)}")
        lo, hi = boot_share(e, "direct", rng)
        P(f"direct (no stop): {n_direct}/{n_ion} = {100*n_direct/n_ion:.1f}%  (95% CI {lo:.0f}-{hi:.0f}%)")
        P(f"ions with >= 1 stop: {n_first}")

        P("\nFIRST STOP by subunit (% of ions that stopped)")
        cnt = first["sub"].value_counts().sort_index()
        for s, c in cnt.items():
            first["m"] = first["sub"] == s
            lo, hi = boot_share(first, "m", rng)
            P(f"  {s:3s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%   (95% CI {lo:.0f}-{hi:.0f}%)")
        if "G1" in cnt:
            k = int(cnt["G1"])
            P(f"  GIRK1 vs 25% expected: exact binomial P(X >= {k} | n={n_first}, p=0.25) = {binom_sf(k, n_first, 0.25):.1e}")
        else:
            exp_ = n_first / len(cnt)
            chi = float(((cnt - exp_) ** 2 / exp_).sum())
            P(f"  equal use of the 4 subunits: chi2 = {chi:.2f}, df = 3, p = {chi2_sf_df3(chi):.2f}")

        P("\nFIRST STOP by residue (% of ions that stopped)")
        for s, c in first.site.value_counts().items():
            P(f"  {s:9s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%")
        P("  pooled by residue type:")
        for r, c in first.res.value_counts().items():
            P(f"  {r:9s} {c:4d}/{n_first} = {100*c/n_first:5.1f}%")

        P("\nTIME AT RESIDUES (share of all stop time, residue_frames x frame)")
        tot = v.t.sum()
        P(f"  total stop time: {tot:.1f} ns  ({tot/n_ion:.1f} ns per ion)")
        for s, g in v.groupby("site"):
            v["m"] = v.site == s
            lo, hi = boot_time_share(v, "m", rng)
            P(f"  {s:9s} visits {len(g):4d}  time {g.t.sum():7.1f} ns = {100*g.t.sum()/tot:5.1f}%  "
              f"(95% CI {lo:.0f}-{hi:.0f}%)  median stay {g.t.median():.2f} ns  ns/ion {g.t.sum()/n_ion:.2f}")
        P("  by subunit:")
        for s, g in v.groupby("sub"):
            v["m"] = v["sub"] == s
            lo, hi = boot_time_share(v, "m", rng)
            P(f"  {s:3s} time {g.t.sum():7.1f} ns = {100*g.t.sum()/tot:5.1f}%  (95% CI {lo:.0f}-{hi:.0f}%)")
        P("")
    txt = "\n".join(out)
    print(txt)
    Path(a.out).write_text(txt + "\n")
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
