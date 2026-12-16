# Manuscript figures

Scripts that draw the manuscript figures directly from the analysis outputs.
Every number on a plot is read from a CSV; nothing is typed in by hand.
Each script also prints the values it plots, so they can be checked against the tables.

Requirements: `numpy`, `pandas`, `matplotlib`.
Output: `<name>.png` (600 dpi) and `<name>.pdf` (editable text).

## Figure 6

| Script | Panel | Reads |
|---|---|---|
| `fig6_permeation_rate.py` | A, permeation rate | `permeation_summary/permeation_rates.csv`, `permeation_rate_ci.csv` (from `analyze_permeation_summary.py`) |
| `fig6_example_ion.py` | B, example ion frame by frame | `frames_all.csv`, `residue_a5b3/events.csv`, `residue_a5b3/visits.csv` (from `aggregate_site_chain.py`) |
| `fig6_stops_by_subunit.py` | C, first stop; D, time at stops | `residue_a5b3/tables/first_stop_by_subunit.csv`, `stop_time_by_subunit.csv` |
| `fig6.py` | all four panels together | all of the above |
| `style.py` | shared colours, fonts and save function | |

Run from the repository root (replace the paths with yours):

```bash
python manuscript_figures/fig6_permeation_rate.py --g12 /path/G12/permeation_summary --g2 /path/G2/permeation_summary --out Fig6A
```
```bash
python manuscript_figures/fig6_example_ion.py --stride_dir /path/results/G12/aggregated_site_chain/t3.5_d10_stride5 --run 8 --event 16 --frame_ns 0.375 --out Fig6B
```
```bash
python manuscript_figures/fig6_stops_by_subunit.py --g12 /path/results/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 --g2 /path/results/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out_dir .
```
```bash
python manuscript_figures/fig6.py --results /path/results --g12_perm /path/G12/permeation_summary --g2_perm /path/G2/permeation_summary --out Figure6
```

## Figure 7

| Script | Panel | Reads |
|---|---|---|
| `fig7_routes.py` | A, each residue's 2 most frequent next stops; moves into GIRK1 in colour (thickness and colour = %), others grey | `residue_a5b3/tables/departures_next_residue.csv` |
| `fig7_exchange.py` | B, when the previous occupant leaves relative to a new arrival (±1 ns = exchange) | `residue_a5b3/tables/handover_exchange_arrivals.csv` |
| `fig7_last_stop.py` | C, subunit of the last stop before leaving the cavity | `residue_a5b3/tables/last_subunit_before_exit.csv` |
| `fig7.py` | all three panels together | all of the above |

```bash
python3 manuscript_figures/fig7.py --results /path/results --out Figure7          # --bc_font 8.5 sets the text size in panels B and C
```
Single panels: `fig7_routes.py`, `fig7_exchange.py`, `fig7_last_stop.py` with `--g12 /path/results/G12/aggregated_site_chain/t3.5_d10_stride5/residue_a5b3 --g2 /path/results/G2/aggregated_site_chain/t3.5_d2/residue_a5b3 --out <name>`.
`--top_n` (A) changes how many next stops are drawn per residue.

Options (Figure 6)
- `--dots_beside` (A and the full figure): draw the per-run dots next to the bars instead of on them.
- `--metric` (A): `Full_Permeations_Total` (default), `Full_Permeations_Unique` or `HBC_Permeations`.
- `--run`, `--event` (B): any other ion from `events.csv`; use `--channel GIRK2 --frame_ns 0.4` for a GIRK2 ion.
- `python <script> --help` lists everything.
