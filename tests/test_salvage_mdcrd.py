"""salvage_mdcrd: overflowed '********' fields become NaN, everything else is
kept exactly; stray title lines and truncated frames are reported; the
NetCDF written keeps the box and the NaNs."""
import sys
from pathlib import Path

import numpy as np
import MDAnalysis as mda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import salvage_mdcrd as sm  # noqa: E402


def small_universe():
    # 2 protein residues (3 atoms each), 2 K+, 1 Cl-, 2 waters (3 atoms), 1 lipid atom
    resn = ["ALA", "GLY", "K+", "K+", "Cl-", "WAT", "WAT", "PC"]
    sizes = [3, 3, 1, 1, 1, 3, 3, 1]
    n = sum(sizes)
    u = mda.Universe.empty(n, n_residues=len(resn),
                           atom_resindex=np.repeat(np.arange(len(resn)), sizes), trajectory=False)
    u.add_TopologyAttr("resnames", resn)
    u.add_TopologyAttr("resids", np.arange(1, len(resn) + 1))
    names = ["N", "CA", "C"] * 2 + ["K+", "K+", "Cl-"] + ["O", "H1", "H2"] * 2 + ["P"]
    u.add_TopologyAttr("names", names)
    return u


def fmt_frame(coords, box=None):
    vals = coords.ravel()
    out = []
    for i in range(0, len(vals), 10):
        out.append("".join("********" if (v > 9999.999 or v < -999.999) else f"{v:8.3f}"
                           for v in vals[i:i + 10]))
    if box is not None:
        out.append("".join(f"{b:8.3f}" for b in box))
    return "\n".join(out) + "\n"


def test_overflow_and_layout(tmp_path):
    u = small_universe()
    n = u.atoms.n_atoms
    rng = np.random.default_rng(0)
    frames = [rng.uniform(-50, 50, (n, 3)) for _ in range(4)]
    frames[2][9, 0] = -1234.5         # water O (atom 9) overflows in frame 2
    frames[3][9, 0] = -1500.0
    frames[3][7, 2] = 10500.0         # K+ resid 4 (atom 7) overflows in frame 3
    box = [80.0, 81.0, 120.0]

    p1 = tmp_path / "a.mdcrd"
    p1.write_text("TITLE\n" + fmt_frame(frames[0], box) + fmt_frame(frames[1], box))
    p2 = tmp_path / "b.mdcrd"
    # stray title between frames (as from cat) + truncated last frame
    p2.write_text("TITLE\n" + fmt_frame(frames[2], box) + "Cpptraj Generated trajectory\n"
                  + fmt_frame(frames[3], box) + fmt_frame(frames[0], box).split("\n")[0] + "\n")

    out = tmp_path / "s.nc"
    rep = tmp_path / "r.csv"
    res = sm.run(None, [p1, p2], report=rep, out=out, dt_ps=75.0,
                 universe=u, log=lambda *a: None)

    assert res["frames"] == 4
    assert res["first_nan"]["water"] == 2
    assert res["first_nan"]["K"] == 3
    assert res["first_nan"]["protein"] is None
    assert res["K_first_lost"] == {4: 3}
    assert res["no_box"] == []
    assert any("non-numeric" in m for m in res["notes"])
    assert any("truncated" in m for m in res["notes"])

    v = mda.Universe(small_universe()._topology, str(out))
    assert v.trajectory.n_frames == 4
    for i, ts in enumerate(v.trajectory):
        np.testing.assert_allclose(ts.dimensions[:3], box)
        assert ts.time == 75.0 * i
        expect = np.round(frames[i], 3)
        nan = (expect > 9999.999) | (expect < -999.999)
        assert np.isnan(ts.positions[nan]).all()
        np.testing.assert_allclose(ts.positions[~nan], expect[~nan], atol=2e-3)

    lines = rep.read_text().splitlines()
    assert len(lines) == 5 and lines[0].startswith("frame,file")


def test_no_box_and_clean(tmp_path):
    u = small_universe()
    n = u.atoms.n_atoms
    c = np.arange(n * 3, dtype=float).reshape(n, 3)
    p = tmp_path / "c.mdcrd"
    p.write_text("TITLE\n" + fmt_frame(c) + fmt_frame(c + 1))
    res = sm.run(None, [p], universe=u, log=lambda *a: None)
    assert res["frames"] == 2
    assert res["first_nan"]["any"] is None
    assert res["no_box"] == [0, 1]
