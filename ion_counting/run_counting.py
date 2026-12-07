"""
run_counting.py - the ion counting part of GirkAnalyzer's main.py, on its own.

Everything in analysis/ is copied UNCHANGED from GirkAnalyzer/analysis/.
This file contains only the lines of main.py that call those modules, in the
same order:

  1. subunit check                 (analysis/validate_subunits.py)
  2. Channel 1-4                   (analysis/channels.py)
  3. ion counting + gate distances (analysis/ion_analysis.py, IonPermeationAnalysis)
     with the analyzer_state.pkl save / reload (analysis/analyzer_utils.py)
  4. untracked cavity ions         (analysis/untracked_cavity_ions.py)
  5. cavity occupancy              (analysis/cavity_occupancy_analysis.py)
  6. SF occupancy                  (analysis/sf_occupancy.py)

Only the residue config at the top is new (current residue numbering).

Usage:
    python3 run_counting.py --top com_4fs.prmtop --traj protein.nc --results_dir results/RUN1

Across runs (results_dir/<system>/RUN*/), with the copied scripts:
    python3 analyze_permeation_summary.py results/<system> --frame_duration 0.075
    python3 aggregate_cavity_occupancy.py results/<system> --threshold 3.0 --output_dir results/<system>/cavity_occupancy
    python3 aggregate_sf_occupancy.py results/<system> --frame_duration 0.075
"""
import MDAnalysis as mda
import argparse
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from analysis.channels import Channel
from analysis.ion_analysis import IonPermeationAnalysis


def main():
    parser = argparse.ArgumentParser(description="GirkAnalyzer ion counting, gate distances and occupancy.")
    parser.add_argument("--top", required=True, help="topology, e.g. com_4fs.prmtop")
    parser.add_argument("--traj", required=True, help="trajectory, e.g. protein.nc")
    parser.add_argument("--results_dir", required=True, help="output folder of this run, e.g. results/G12/RUN1")
    parser.add_argument("--channel_type", default="NEW",
                        help="system name; only used for labels and the subunit check "
                             "(names starting with G12 are checked as GIRK1/GIRK2 heteromers)")
    parser.add_argument("--run_number", default=1)
    parser.add_argument("--frame_duration", type=float, default=0.075,
                        help="ns per frame (main.py: G12 systems 0.075, G2 0.4)")
    parser.add_argument("--force_pkl_generation", action="store_true",
                        help="ignore analyzer_state.pkl and redo the trajectory pass (ion region tracking, "
                             "permeation events, gate diameters); the new state overwrites the pkl. Also "
                             "reruns the SF-dependent analyses even if their results exist")
    parser.add_argument("--subunit_check_only", action="store_true",
                        help="run the subunit check (writes subunit_check.txt) and exit")
    parser.add_argument("--skip_subunit_check", action="store_true",
                        help="run even if the subunit check fails (gate columns A_C/B_D may then "
                             "not be subunits A-C/B-D, and GIRK1 may not be in B_D)")
    args = parser.parse_args()

    run_number = args.run_number
    channel_type = args.channel_type
    frame_duration = args.frame_duration
    print(f"Running analysis for channel type: {channel_type}")

    # ======================================================================
    # RESIDUE CONFIG (current numbering)
    #   SF tube       100-106, 424-430, 748-754, 1072-1078  (T154 .. R160)
    #   HBC           138 462 786 1110
    #   Upper G-loop  265 589 913 1237
    #   Lower G-loop  259 583 907 1231
    #   Glu           98 422 746 1070
    #   Asn           130 454 778 1102
    # Diagonal pairs / subunit letters: chains 1-3 = A_C, chains 2-4 = B_D
    # (the subunit check below verifies they are real diagonals; if it fails,
    # reorder the pairs and subunit_groups).
    # ======================================================================
    upper1 = [105, 429, 753, 1077]   # Y after GYG (Y159)
    lower1 = [100, 424, 748, 1072]   # sf_residues (T154)

    upper2 = [100, 424, 748, 1072]   # sf_residues
    lower2 = [130, 454, 778, 1102]   # asn_residues

    upper3 = [130, 454, 778, 1102]   # asn_residues
    lower3 = [138, 462, 786, 1110]   # hbc_residues

    upper4 = [138, 462, 786, 1110]   # hbc_residues
    lower4 = [265, 589, 913, 1237]   # upper gloop

    hbc_residues = [138, 462, 786, 1110]
    hbc_diagonal_pairs = [(138, 786), (462, 1110)]

    upper_gl_residues = [265, 589, 913, 1237]
    upper_gl_diagonal_pairs = [(265, 913), (589, 1237)]

    lower_gl_residues = [259, 583, 907, 1231]
    lower_gl_diagonal_pairs = [(259, 907), (583, 1231)]

    sf_low_res_residues = [100, 424, 748, 1072]
    sf_low_res_diagonal_pairs = [(100, 748), (424, 1072)]

    glu_residues = [98, 422, 746, 1070]
    glu_residues_pairs = [(98, 746), (422, 1070)]

    asn_residues = [130, 454, 778, 1102]
    asn_residues_pairs = [(130, 778), (454, 1102)]

    subunit_groups = {
        'A': [98, 130],     # GLU and ASN/ASP of subunit A
        'B': [422, 454],
        'C': [746, 778],
        'D': [1070, 1102]
    }
    sf_residues = [100, 424, 748, 1072]

    top_file = Path(args.top)
    traj_file = Path(args.traj)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

#########################################################################################
# from here on: main.py

    from analysis.analyzer_utils import save_analyzer_state, load_analyzer_state, restore_analyzer_from_state
    u = mda.Universe(top_file, traj_file)

    # ========== SUBUNIT CHECK ==========
    # Before any distance is computed: are the A_C / B_D columns really subunits
    # A-C / B-D, are the pairs real diagonals, and is GIRK1 subunit D (in B_D)?
    # Report also saved to results_dir/subunit_check.txt.
    from analysis.validate_subunits import validate_subunits, SubunitCheckError
    _cfg = locals()
    _gates = {name: (_cfg.get(res), _cfg.get(pairs)) for name, res, pairs in [
        ("hbc",        "hbc_residues",        "hbc_diagonal_pairs"),
        ("sf_low_res", "sf_low_res_residues", "sf_low_res_diagonal_pairs"),
        ("upper_gl",   "upper_gl_residues",   "upper_gl_diagonal_pairs"),
        ("lower_gl",   "lower_gl_residues",   "lower_gl_diagonal_pairs"),
        ("glu",        "glu_residues",        "glu_residues_pairs"),
        ("asn",        "asn_residues",        "asn_residues_pairs"),
    ]}
    try:
        validate_subunits(u, channel_type, _gates,
                          subunit_groups=_cfg.get("subunit_groups"),
                          asn_residues=_cfg.get("asn_residues"),
                          glu_residues=_cfg.get("glu_residues"),
                          results_dir=results_dir,
                          pip_mapping=None)
    except SubunitCheckError:
        if not args.skip_subunit_check:
            raise SystemExit("Subunit check failed - see the report above "
                             "(rerun with --skip_subunit_check to ignore it).")
        print("--skip_subunit_check: continuing although the subunit check failed")
    if args.subunit_check_only:
        raise SystemExit("--subunit_check_only: done.")
    results_dir.mkdir(exist_ok=True)

    start_frame = 0
    end_frame = len(u.trajectory) - 1
    print(f"Using end_frame = {end_frame} (last frame of trajectory)")

    ch1 = Channel(u, upper1, lower1, num=1, radius=2.5)
    ch2 = Channel(u, upper2, lower2, num=2, radius=15.0)
    ch3 = Channel(u, upper3, lower3, num=3, radius=15.0)
    ch4 = Channel(u, upper4, lower4, num=4, radius=10.0)

 # ========== TRY TO LOAD SAVED STATE ==========
    # --force_pkl_generation: redo the trajectory pass even if analyzer_state.pkl exists
    # (needed after changing the channel / SF residues, which the saved tracking was built with)
    if args.force_pkl_generation:
        print("--force_pkl_generation: ignoring analyzer_state.pkl, it is overwritten after the trajectory pass")
        saved_state = None
    else:
        saved_state = load_analyzer_state(results_dir)

    if saved_state is not None:
        # Use saved state - SKIP trajectory analysis
        print("\n" + "="*80)
        print("USING SAVED ANALYZER STATE")
        print("="*80)

        analyzer = restore_analyzer_from_state(
            u, saved_state, results_dir, ch1, ch2, ch3, ch4,
            hbc_residues, hbc_diagonal_pairs,
            sf_low_res_residues, sf_low_res_diagonal_pairs,
            upper_gl_residues, upper_gl_diagonal_pairs,
            lower_gl_residues, lower_gl_diagonal_pairs
        )

    else:
        # No saved state - run full analysis
        print("\n" + "="*80)
        print("RUNNING FULL TRAJECTORY ANALYSIS")
        print("="*80)

        analyzer = IonPermeationAnalysis(
            u, ion_selection="resname K+ K",
            start_frame=start_frame, end_frame=end_frame,
            channel1=ch1, channel2=ch2, channel3=ch3, channel4=ch4,
            hbc_residues=hbc_residues, hbc_diagonal_pairs=hbc_diagonal_pairs,
            sf_low_res_residues=sf_low_res_residues,
            sf_low_res_diagonal_pairs=sf_low_res_diagonal_pairs,
            upper_gl_residues=upper_gl_residues,
            upper_gl_diagonal_pairs=upper_gl_diagonal_pairs,
            lower_gl_residues=lower_gl_residues,
            lower_gl_diagonal_pairs=lower_gl_diagonal_pairs,
            results_dir=results_dir,
            count_ions=True
        )

        analyzer.run_analysis()
        analyzer.print_results()

        # SAVE STATE for future runs
        save_analyzer_state(analyzer, results_dir)

    from analysis.untracked_cavity_ions import run_untracked_cavity_ions

    run_untracked_cavity_ions(
        u           = u,
        channel2    = ch2,
        results_dir = results_dir,
        start_frame = start_frame,
        end_frame   = end_frame,
        frame_duration = frame_duration,
    )

    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    from analysis.cavity_occupancy_analysis import run_cavity_occupancy_analysis
    run_cavity_occupancy_analysis(
        u, ch2, analyzer.permeation_events,
        asn_residues, glu_residues, subunit_groups,
        channel_type=args.channel_type,
        results_dir=results_dir,   # base RUN*/ dir — subfolder created automatically
        start_frame=start_frame, end_frame=end_frame, frame_duration=frame_duration,
        channel3=ch3, hbc_residues=hbc_residues,
        channel1=ch1, sf_residues=sf_residues,
        force_rerun=args.force_pkl_generation,
    )

    # SF OCCUPANCY: K+ in the SF (ch1, region 1) at every frame, from analyzer.ion_region_tracking
    # (no trajectory reading), and the frame each permeating ion leaves the SF (end_1).
    # -> sf_occupancy/ (per-frame CSV, summary JSON, time series). Aggregate over runs with
    # aggregate_sf_occupancy.py (mean occupancy vs permeations, occupancy distribution, 50 ns windows).
    from analysis.sf_occupancy import run_sf_occupancy_analysis
    run_sf_occupancy_analysis(
        ion_region_tracking=analyzer.ion_region_tracking,
        permeation_events=analyzer.permeation_events,
        start_frame=analyzer.start_frame,
        end_frame=analyzer.end_frame,
        run=run_number,
        results_dir=results_dir,
        frame_duration=frame_duration,
        force_rerun=args.force_pkl_generation
    )


if __name__ == "__main__":
    main()
