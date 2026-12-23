import MDAnalysis as mda
import numpy as np
from tqdm import tqdm
import argparse
import warnings
from MDAnalysis.core.groups import AtomGroup
warnings.filterwarnings("ignore")
from pathlib import Path
from analysis.channels import Channel
from analysis.ion_analysis import IonPermeationAnalysis
from analysis.distance_calc import calculate_distances
from analysis.organizing_frames import cluster_frames_by_closest_residue, tracking_ion_distances, plot_ion_distance_traces
from analysis.organizing_frames import close_contact_residues_analysis, get_clean_ion_coexistence_table, analyze_and_plot_average_ions_per_residue
from analysis.frames_frequencies_plots import plot_top_intervals_by_frames
from analysis.analyze_ch2_permeation import analyze_ch2_permation_residues, count_residue_combinations_with_duplicates, find_all_pre_permeation_patterns
from analysis.analyze_ch2_permeation import count_last_residues,plot_last_residue_bar_chart, save_residue_combination_summary_to_excel
from analysis.force_analysis import collect_sorted_cosines_until_permeation
from analysis.force_analysis import extract_permeation_frames, extract_last_frame_analysis, extract_permeation_forces
import json
import pandas as pd
import os
from analysis.permation_profile_creator import PermeationAnalyzer
from analysis.close_residues_analysis import plot_residue_counts, analyze_residue_combinations, find_closest_residues_percentage
from analysis.close_residues_analysis import count_frames_residue_closest, extract_min_mean_distance_pairs, count_frames_pair_closest, plot_start_frame_residue_distribution
from analysis.significant_forces import significant_forces
from analysis.find_clean_stuck_frames import find_clean_stuck_frames
from analysis.force_extractor import analyze_frame_for_ion
from analysis.electric_field_analysis import run_field_analysis, plot_field_magnitudes_from_json, significance_field_analysis, generate_electric_field_heatmap_along_axis
from analysis.best_alignment import run_best_combo_per_ion_from_json
from analysis.find_closest_unentered_ion_to_upper_gate import find_closest_unentered_ion_to_upper_gate
from analysis.ions_sf_analysis import analyze_resid_changes_and_plot, plot_field_histograms_from_json, run_all_field_permeation_analyses

from analysis.residue_proximity_analysis import ResidueProximityAnalysis
from analysis.sf_alignment_analysis import run_sf_alignment_analysis

def main():
    parser = argparse.ArgumentParser(description="Run dual-channel ion permeation analysis.")
    parser.add_argument("--do_permeation_analysis", default=False)
    parser.add_argument("--do_electric_field_analysis", default=True)
    # parser.add_argument("--top_file", default="/media/konsfr/KINGSTON/trajectory/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="/media/konsfr/KINGSTON/trajectory/protein.nc")

    # parser.add_argument("--top_file", default="../com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="../protein.nc")
    # parser.add_argument("--channel_type", default="G4")

    # parser.add_argument("--top_file", default="../../G4-homotetramer/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="../../G4-homotetramer/protein.nc")

    # parser.add_argument("--top_file", default="../Rep0/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="../Rep0/protein.nc")

    # parser.add_argument("--top_file", default="../GIRK12_WT/RUN2/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="../GIRK12_WT/RUN2/protein.nc")
    

    # parser.add_argument("--top_file", default="../GIRK12_WT/RUN1/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="../GIRK12_WT/RUN1/protein.nc")

    # parser.add_argument("--top_file", default="/media/konsfr/KINGSTON/trajectory/Rep0/com_4fs.prmtop")
    # parser.add_argument("--traj_file", default="/media/konsfr/KINGSTON/trajectory/Rep0/GIRK_4kfm_NoCHL_Rep0_500ns.nc")
    # parser.add_argument("--channel_type", default="G12")
    parser.add_argument("--channel_type", default="G12")
    parser.add_argument("--run_number", default=1)
    parser.add_argument("--salt_bridge_rerun", action="store_true",
                        help="recompute the pore-loop salt bridge even if its CSV exists")
    parser.add_argument("--salt_bridge_frames", type=int, default=None,
                        help="scan only the first N frames (quick check)")
    parser.add_argument("--salt_bridge_diagnostics_only", action="store_true",
                        help="print the salt bridge diagnostics and stop")
    parser.add_argument("--force_pkl_generation", action="store_true",
                        help="ignore analyzer_state.pkl and redo the trajectory pass (ion region tracking, "
                             "permeation events, gate diameters); the new state overwrites the pkl. Also "
                             "reruns the SF-dependent analyses even if their results exist")
    parser.add_argument("--neighbors_resids", default=None,
                        help="run the subunit check, then only residue_neighbors_analysis "
                             "(neighbours + H-bonds) for these resids, and exit. 'glu' = the four "
                             "pore-helix Glu of this config (glu_residues: GIRK1 E141 + GIRK2 E152); "
                             "or a list like '1073,98'")
    parser.add_argument("--pip_binding_only", action="store_true",
                        help="run the subunit check, then only the PIP2 binding-quality analysis "
                             "(results_dir/pip_binding_quality/), and exit")
    parser.add_argument("--pip_force_rerun", action="store_true",
                        help="with --pip_binding_only: recompute even if pip_summary.csv exists")
    parser.add_argument("--subunit_check_only", action="store_true",
                        help="run the subunit check (writes subunit_check.txt) and exit")
    parser.add_argument("--skip_subunit_check", action="store_true",
                        help="run even if the subunit check fails (gate columns A_C/B_D may then "
                             "not be subunits A-C/B-D, and GIRK1 may not be in B_D)")
    parser.add_argument("--hbond_cavity_pairs", default=None,
                        help='H-bond of residue pairs split by the number of K+ in the Glu-Asn cavity, '
                             'every frame (analysis/hbond_by_cavity_ions.py), then exit. Raw resid pairs '
                             '"144-148,472-476" or "glu" (each Glu of glu_residues with the residue 4 before it)')
    parser.add_argument("--esp_only", action="store_true",
                        help="Run only the classical cavity ESP (cavity_esp_classical) for this run and stop; for G12 "
                             "it also computes the potential without E141 and without D173. Skips the ion tracking "
                             "and every other analysis.")
    parser.add_argument("--stop_forces_only", action="store_true",
                        help="Run only the Coulomb forces on the permeating K+ at its stops, at cavity exit and "
                             "during escape (analysis/stop_forces.py) for this run and stop. Needs the pooled "
                             "site-chain results (aggregate_site_chain.py). Results in results_dir/stop_forces/.")
    parser.add_argument("--stop_forces_site_chain_dir", default=None,
                        help="aggregated_site_chain/<settings> folder with residue_a5b3/events.csv and visits.csv. "
                             "Default: <results>/<channel_type>/aggregated_site_chain/t3.5_d10_stride5 for G12, "
                             "t3.5_d2 otherwise")
    parser.add_argument("--stop_forces_stride", type=int, default=None,
                        help="stride of that site-chain analysis (default 5 for G12, 1 otherwise)")
    parser.add_argument("--stop_forces_no_every_frame", action="store_true",
                        help="with --stop_forces_only on a strided site-chain analysis (G12): compute only the "
                             "strided version (results_dir/stop_forces/), skip results_dir/stop_forces_every_frame/")
    parser.add_argument("--hbc_open_closed_only", action="store_true",
                        help="Run only the HBC open vs closed analysis (analysis/hbc_open_closed.py) for "
                             "this run and stop. Results in results_dir/hbc_open_closed/.")
    parser.add_argument("--hbc_windows", default=None,
                        help='with --hbc_open_closed_only: set the windows by hand instead of automatically, '
                             'e.g. "open:2780-3750;closed:0-2700,3800-6799" (frames not listed are excluded)')
    parser.add_argument("--hbc_column", default="mean", choices=["mean", "B_D", "A_C", "min"],
                        help="with --hbc_open_closed_only: which HBC distance decides open/closed. "
                             "mean = average of the two diagonals (default, Li et al. 2019), B_D / A_C = one "
                             "diagonal, min = the narrower diagonal in each frame")
    parser.add_argument("--hbc_open_above", type=float, default=5.69,
                        help="with --hbc_open_closed_only: smoothed distance (A) above which a closed "
                             "stretch becomes open (default 5.69, Li et al. 2019)")
    parser.add_argument("--hbc_close_below", type=float, default=5.69,
                        help="with --hbc_open_closed_only: smoothed distance (A) below which an open "
                             "stretch becomes closed (default 5.69)")
    parser.add_argument("--bd_jump_only", action="store_true",
                        help="Run only the B_D jump residue analysis (analysis/bd_jump_residues.py) for this "
                             "run and stop: find the jumps of the GIRK1 (B_D) HBC diagonal Calpha-Calpha "
                             "distance and compare every residue before vs after each jump. Results in "
                             "results_dir/bd_jump_residues/minjump_<X>/")
    parser.add_argument("--bd_min_jump", type=float, default=1.0,
                        help="with --bd_jump_only: smallest change of the B_D Calpha-Calpha level (A) that "
                             "counts as a jump (default 1.0); also names the output folder")
    parser.add_argument("--bd_window", default="300,500",
                        help="with --bd_jump_only: frames before / after each jump in the 'window' way; "
                             "several values separated by commas give one folder each (default 300,500)")
    parser.add_argument("--bd_segment_max", type=int, default=0,
                        help="with --bd_jump_only: in the 'segment' way use at most this many frames on "
                             "each side, the ones closest to the jump (default 0 = the whole flat stretch)")
    parser.add_argument("--gate_states_only", action="store_true",
                        help="split the A_C and B_D diagonals into states (flat stretches) and write, "
                             "per state, CA-CA distances, gate Phe ring interactions and TM2 bending "
                             "to <results>/gate_states/ (see analysis/gate_states.py), then stop")
    parser.add_argument("--gate_states_pool", nargs="?", const="__default__", default=None,
                        help="pool the gate_states/ results of all runs found under this folder "
                             "(default: the girk_analyser_results folder), cluster the frames by "
                             "(A_C, B_D) and describe each cluster (analysis/gate_states_pool.py); "
                             "results in <folder>/gate_states_pooled/. No trajectory is loaded")
    parser.add_argument("--gs_pool_k", type=int, default=None,
                        help="with --gate_states_pool: number of clusters (default: automatic)")
    parser.add_argument("--gs_min_jump", type=float, default=1.0,
                        help="with --gate_states_only: smallest change of a diagonal level (A) that "
                             "starts a new state (default 1.0)")
    parser.add_argument("--bd_modes", default="both", choices=["both", "window", "segment"],
                        help="with --bd_jump_only: how to choose the before / after frames (default both)")
    parser.add_argument("--skip_pip_check", action="store_true",
                        help="leave the PIP2 part out of the subunit check (subunit order and "
                             "GIRK1 placement are still checked). Use only for analyses that do "
                             "not use the PIP2s, e.g. --neighbors_resids")
    # parser.add_argument("--channel_type", default="G2_FD")
    args = parser.parse_args()
    if args.gate_states_pool:
        from analysis.gate_states_pool import run_gate_states_pool
        root = (args.gate_states_pool if args.gate_states_pool != "__default__" else
                "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results")
        run_gate_states_pool(root, k=args.gs_pool_k)
        raise SystemExit("--gate_states_pool: done.")
    generate_electric_field_heatmap =  False
    data_path = "/home/data/Konstantina/ion-permeation-analyzer-results/version1"
    # data_path = "/media/konsfr/KINGSTON/trajectory/final_results/"
    run_number = args.run_number

    
    channel_type = args.channel_type
    print(f"Running analysis for channel type: {channel_type}")
    if args.channel_type == "G4":
        upper1 = [106, 431, 756, 1081]
        lower1 = [100, 425, 750, 1075]  #sf_residues
  
        upper2 = [100, 425, 750, 1075]  #sf_residues
        lower2 = [130, 455, 780, 1105]  #asn_residues

        upper3 = [130, 455, 780, 1105]
        lower3 = [138, 463, 788, 1113]

        upper4 = [138, 463, 788, 1113]  #hbc_residues
        lower4 = [265, 590, 915 ,1240]

        upper5 = [265, 590, 915 ,1240]
        lower5 = [259, 584, 909, 1234]

        hbc_residues = [138, 463, 788, 1113]
        hbc_diagonal_pairs = [(138, 788), (463, 1113)]

        sf_low_res_residues = [100, 425, 750, 1075]
        sf_low_res_diagonal_pairs = [(100, 750), (425, 1075)]

        glu_residues = [98, 423, 748, 1073]
        asn_residues = [130, 455, 780, 1105]
        sf_residues = [100, 425, 750, 1075]

        start_frame = 0
        # start_frame = 5550
        # start_frame = 6500
        end_frame = 6799

    elif args.channel_type == "G2":
        # upper1 = [106, 434, 762, 1090]
        upper1 = [105, 433, 761, 1089]
        lower1 = [100, 428, 756, 1084]

        upper2 = [100, 428, 756, 1084]
        lower2 = [130, 458, 786, 1114] #asn_residues

        upper3 = [130, 458, 786, 1114] #asn_residues
        lower3 = [138, 466, 794, 1122] #hbc_residues

        upper4 = [138, 466, 794, 1122] #hbc_residues
        lower4 = [265, 593, 921, 1249]

        upper5 = [265, 593, 921, 1249] #upper gloop
        lower5 = [259, 587, 915, 1243] #lower gloop

        hbc_residues = [138, 466, 794, 1122]
        hbc_diagonal_pairs = [(138, 466 ), (1122, 794)]

        upper_gl_residues = [265, 593, 921, 1249  ]
        upper_gl_diagonal_pairs = [(265, 593 ), (921, 1249)]

        lower_gl_residues = [259, 587, 915, 1243 ]
        lower_gl_diagonal_pairs = [(259, 587 ), (915, 1243)]

        glu_residues = [98, 426, 754, 1082]
        glu_residues_pairs = [(98,426), (754,1082)]

        asn_residues = [130, 458, 786, 1114]
        asn_residues_pairs = [(130,458),(786,1114)]

        subunit_groups = {
            'A': [98, 130],  # GLU and ASN/ASP of subunit A
            'B': [754, 786],
            'C': [426, 458],
            'D': [1082, 1114]
        }
        sf_residues = [100, 428, 756, 1084]
        frame_duration = 0.4

        sf_low_res_residues = [100, 428, 756, 1084]
        sf_low_res_diagonal_pairs = [(100, 428 ), (1084,  756)]

        start_frame = 0
        # start_frame = 800
        # start_frame = 5550
        # start_frame = 6500
        # end_frame = 1250
        end_frame = 6799

        pip_mapping = {
            1313: "2b",
            1315: "2d",
            1314: "2c",
            1316: "2a"
        }

        pip_resids = [1313, 1314, 1315, 1316]
        mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G2/A_B_C_D/pip_residue_mapping.json"

        top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK2_WT/RUN{run_number}/com_4fs.prmtop")
        traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK2_WT/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)


    # elif args.channel_type == "G2_FD":
    #     upper1 = [106, 434, 762, 1090]
    #     lower1 = [100, 428, 756, 1084]

    #     upper2 = [100, 428, 756, 1084]
    #     lower2 = [130, 458, 786, 1114] #asn_residues

    #     upper3 = [130, 458, 786, 1114] #asn_residues
    #     lower3 = [138, 466, 794, 1122] #hbc_residues

    #     upper4 = [138, 466, 794, 1122] #hbc_residues
    #     lower4 = [265, 593, 921, 1249]

    #     upper5 = [265, 593, 921, 1249] #upper gloop
    #     lower5 = [259, 587, 915, 1243] #lower gloop

    #     hbc_residues = [138, 466, 794, 1122]
    #     hbc_diagonal_pairs = [(138, 1122), (466,  794)]

    #     glu_residues = [98, 426, 754, 1082]
    #     asn_residues = [130, 458, 786, 1114]
    #     sf_residues = [100, 428, 756, 1084]

    #     sf_low_res_residues = [100, 428, 756, 1084]
    #     sf_low_res_diagonal_pairs = [(100, 1084 ), (428, 756)]

    #     start_frame = 0
    #     # start_frame = 800
    #     # start_frame = 5550
    #     # start_frame = 6500
    #     # end_frame = 1250

    #     top_file = Path(f"/home/data/Konstantina/GIRK2/GIRK2_FD_RUN{run_number}/com_4fs.prmtop")
    #     traj_file = Path(f"/home/data/Konstantina/GIRK2/GIRK2_FD_RUN{run_number}/protein.nc")
    #     results_dir = Path(f"{data_path}/results_G2_FD_CHL_RUN{run_number}")
    #     end_frame = 6799

    # elif args.channel_type == "G12":
    #     # upper1 = [107, 431, 757, 1082]
    #     upper1 = [105, 429, 755, 1080]
    #     lower1 = [100, 424, 749, 1075]  #sf_residues
  
    #     upper2 = [100, 424, 749, 1075]  #sf_residues
    #     lower2 = [130,454,779,1105 ]  #asn_residues

    #     upper3 = [130,454,779,1105 ]
    #     lower3 = [138,462,787,1113]

    #     upper4 = [138,462,787,1113]  #hbc_residues
    #     lower4 = [265, 589, 914 ,1240]

    #     # upper5 = [265, 589, 914 ,1240]
    #     # lower5 = [259, 583, 908, 1234]

    #     hbc_residues = [138,462,787,1113]
    #     hbc_diagonal_pairs = [(138, 1113 ), (462, 787)]

    #     upper_gl_residues = [265, 589, 914, 1240 ]
    #     upper_gl_diagonal_pairs = [(265, 1240 ), (589, 914)]

    #     lower_gl_residues = [259, 583, 908, 1234 ]
    #     lower_gl_diagonal_pairs = [(259, 1234 ), (583, 908)]

    #     sf_low_res_residues = [101, 425, 750, 1076] 
    #     sf_low_res_diagonal_pairs = [(101, 1076 ), (425, 750)]

    #     glu_residues = [98,422,747,1073]
    #     glu_residues_pairs = [(98,1073), (422,747)]

    #     asn_residues = [130,454,779,1105 ]
    #     asn_residues = [(130,1105), (454,779)]
        
        
    #     subunit_groups = {
    #         'A': [422, 454],  # GLU and ASN/ASP of subunit A
    #         'B': [98, 130],
    #         'C': [747, 779],
    #         'D': [1073, 1105]
    #     }
    #     sf_residues = [100, 424, 749, 1075]  

    #     start_frame = 0
    #     # start_frame = 2500
    #     # end_frame = 1000
    #     # end_frame = 1250
    #     end_frame = 6799
    #     # end_frame = 4300

    #     top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/G12_S181P_S170P/RUN{run_number}/com.prmtop")
    #     traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/G12_S181P_S170P/RUN{run_number}/protein.nc")
    #     results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
    #     results_dir.mkdir(parents=True, exist_ok=True)

    elif args.channel_type == "G12" and int(run_number)<21:
        upper1 = [106, 431, 755, 1080]
        lower1 = [101, 426, 750, 1075]  #sf_residues
  
        upper2 = [101, 426, 750, 1075]  #sf_residues
        lower2 = [131,456,780,1105 ]  #asn_residues

        upper3 = [131,456,780,1105 ]
        lower3 = [139,464,788,1113]

        upper4 = [139,464,788,1113]  #hbc_residues
        lower4 = [266,591,915,1240]
        res_324 = [920, 1245, 596, 271]   
        res_315 =[262, 587, 911,1236] 
        res_233 =[180, 505, 829, 1154] 
        res_199 = [795, 1120, 471,146]

        # upper5 = [265, 589, 914 ,1240]
        # lower5 = [259, 583, 908, 1234]

        hbc_residues = [139,464,788,1113]
        hbc_diagonal_pairs = [(788, 1113),(139, 464 )]

        upper_gl_residues = [266,591,915,1240]
        upper_gl_diagonal_pairs = [(1240, 915), (266, 591 )]

        lower_gl_residues = [260,585, 909, 1234 ]
        lower_gl_diagonal_pairs = [(909, 1234), (260, 585 )]

        sf_low_res_residues = [101, 426, 750, 1075] 
        sf_low_res_diagonal_pairs = [(750, 1075), (101, 426 )]

        glu_residues = [99,424,748,1073]
        glu_residues_pairs =[(748,1073), (99,424)]

        asn_residues = [131,456,780,1105 ]
        asn_residues_pairs = [(780,1105), (131,456)]

        frame_duration = 0.075

        subunit_groups = {
            'A': [780, 748],  # GLU and ASN/ASP of subunit A
            'B': [456, 424],
            'C': [1073, 1105],
            'D': [99, 131]
        }
        sf_residues = [101, 426, 750, 1075]  

        mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12/A_B_C/pip_residue_mapping.json"
        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 3000
        pip_mapping = {
                    1301: "2b",
                    1302: "G1",
                    1303: "2c",
                    1304: "2a"
                }
        gly_residues = [127, 452, 776, 1101]

        pip_resids = [1301, 1302, 1303, 1304]

        top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_WT/RUN{run_number}/com_4fs.prmtop")
        traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_WT/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)

    elif args.channel_type == "G12_ML":
        # upper1 = [107, 431, 757, 1082]
        upper1 = [106, 431, 756, 1081]
        lower1 = [101, 426, 751, 1076]  #sf_residues
  
        upper2 = [101, 426, 751, 1076]  #sf_residues
        lower2 = [131,456,781,1106 ]  #asn_residues

        upper3 = [131,456,781,1106]
        lower3 = [139,464,789,1114]

        upper4 = [139,464,789,1114]  #hbc_residues
        lower4 = [266, 591, 916 ,1241]

        mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12_ML/A_B_C/pip_residue_mapping.json"
        # upper5 = [265, 589, 914 ,1240]
        # lower5 = [259, 583, 908, 1234]

        hbc_residues = [139,464,789,1114]
        hbc_diagonal_pairs = [(464, 789),(139, 1114 )]

        upper_gl_residues = [266,591,916,1241]
        upper_gl_diagonal_pairs = [(591, 916),(266, 1241 ) ]

        lower_gl_residues = [260,585, 910, 1235 ]
        lower_gl_diagonal_pairs = [(585, 910), (260, 1235 ) ]

        sf_low_res_residues = [101, 426, 751, 1076] 
        sf_low_res_diagonal_pairs = [(426, 751), (101, 1076 ) ]

        glu_residues = [99,424,749,1074]
        glu_residues_pairs =[(424,749), (99,1074)]

        asn_residues = [131,456,781,1106 ]
        asn_residues_pairs = [(456,781), (131,1106)]

        gly_residues = [127, 452, 777, 1102]

        subunit_groups = {
            'A': [781, 749],  # GLU and ASN/ASP of subunit A
            'B': [1106, 1074],
            'C': [424, 456],
            'D': [99, 131]
        }
        sf_residues = [101, 426, 751, 1076] 

        frame_duration = 0.075

        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 4300

        pip_resids = [1301, 1302, 1303, 1304]

        pip_mapping = {
            1301: "G1",
            1302: "2b",
            1303: "2a",
            1304: "2c"
        }

        top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_ML297/RUN{run_number}/com.prmtop")
        traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_ML297/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)

    elif args.channel_type == "G12_GAT":
        # upper1 = [107, 431, 757, 1082]
        # upper1 = [105, 429, 755, 1080]   755 is the R after GYGY in subunit C; the Y is 754
        upper1 = [105, 429, 754, 1080]  # Y after GYG in every subunit (checked on a frame PDB)
        lower1 = [100, 424, 749, 1075]  #sf_residues
  
        upper2 = [100, 424, 749, 1075]  #sf_residues
        lower2 = [130,454,779,1105 ]  #asn_residues

        upper3 = [130,454,779,1105 ]
        lower3 = [138,462,787,1113]

        upper4 = [138,462,787,1113]  #hbc_residues
        lower4 = [265, 589, 914 ,1240]

        # upper5 = [265, 589, 914 ,1240]
        # lower5 = [259, 583, 908, 1234]

        mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12_GAT/A_B_C/pip_residue_mapping.json"

        hbc_residues = [138,462,787,1113]
        hbc_diagonal_pairs = [(462, 787), (138, 1113 )]

        upper_gl_residues = [265, 589, 914, 1240 ]
        upper_gl_diagonal_pairs = [(589, 914), (265, 1240)]

        lower_gl_residues = [259, 583, 908, 1234 ]
        lower_gl_diagonal_pairs = [(583, 908), (259, 1234 )]

        # sf_low_res_residues = [101, 425, 750, 1076]   the I of TIGYG; G2 and G12 WT use the T
        # sf_low_res_diagonal_pairs = [(101, 1076 ), (425, 750)]
        sf_low_res_residues = [100, 424, 749, 1075]  # T of TIGYG in every subunit (checked on a frame PDB)
        sf_low_res_diagonal_pairs = [(424, 749), (100, 1075)]

        glu_residues = [98,422,747,1073]
        glu_residues_pairs = [(422,747), (98,1073)]

        asn_residues = [130,454,779,1105 ]
        asn_residues_pairs = [(454,779), (130,1105)]

        pip_resids = [1301, 1302, 1303, 1304]

        gly_residues = [126, 450, 775, 1101]

        frame_duration = 0.075

        subunit_groups = {
            'A': [422, 454],  # GLU and ASN/ASP of subunit A
            'B': [98, 130],
            'C': [747, 779],
            'D': [1073, 1105]
        }
        sf_residues = [100, 424, 749, 1075]  

        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 4300

        pip_mapping = {
            1301: "G1",
            1302: "2c",
            1303: "2a",
            1304: "2b"
        }

        top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_GAT1508/RUN{run_number}/com.prmtop")
        traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_GAT1508/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)

    elif args.channel_type == "G12" and int(run_number)>20:
        # upper1 = [107, 431, 757, 1082]
        # upper1 = [105, 429, 755, 1080]   755 is the R after GYGY in subunit C (as in GAT / D173N)
        upper1 = [105, 429, 754, 1080]  # Y after GYG; assumes the GAT / D173N numbering (no frame checked)
        lower1 = [100, 424, 749, 1075]  #sf_residues
  
        upper2 = [100, 424, 749, 1075]  #sf_residues
        lower2 = [130,454,779,1105 ]  #asn_residues

        upper3 = [130,454,779,1105 ]
        lower3 = [138,462,787,1113]

        upper4 = [138,462,787,1113]  #hbc_residues
        lower4 = [265, 589, 914 ,1240]

        # upper5 = [265, 589, 914 ,1240]
        # lower5 = [259, 583, 908, 1234]

        # mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12_GAT/A_B_C/pip_residue_mapping.json"

        hbc_residues = [138,462,787,1113]
        hbc_diagonal_pairs = [(138, 1113 ), (462, 787)]

        upper_gl_residues = [265, 589, 914, 1240 ]
        upper_gl_diagonal_pairs = [(265, 1240 ), (589, 914)]

        lower_gl_residues = [259, 583, 908, 1234 ]
        lower_gl_diagonal_pairs = [(259, 1234 ), (583, 908)]

        # sf_low_res_residues = [101, 425, 750, 1076]   the I of TIGYG; G2 and G12 WT use the T
        # sf_low_res_diagonal_pairs = [(101, 1076 ), (425, 750)]
        sf_low_res_residues = [100, 424, 749, 1075]  # T of TIGYG; assumes the GAT / D173N numbering (no frame checked)
        sf_low_res_diagonal_pairs = [(100, 1075), (424, 749)]

        glu_residues = [98,422,747,1073]
        glu_residues_pairs = [(98,1073), (422,747)]

        asn_residues = [130,454,779,1105 ]
        asn_residues_pairs = [(130,1105), (454,779)]

        pip_resids = [1301, 1302, 1303, 1304]

        gly_residues = [126, 450, 775, 1101]

        frame_duration = 0.075

        subunit_groups = {
            'A': [422, 454],  # GLU and ASN/ASP of subunit A
            'B': [98, 130],
            'C': [747, 779],
            'D': [1073, 1105]
        }
        sf_residues = [100, 424, 749, 1075]  

        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 4300

        pip_mapping = {
            1301: "G1",
            1302: "2c",
            1303: "2a",
            1304: "2b"
        }

        top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_WT/RUN{run_number}/com_4fs.prmtop")
        traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_WT/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)



    elif args.channel_type == "G12_D173N" or args.channel_type == "G12_D173N_4fs":
        # upper1 = [107, 431, 757, 1082]
        # upper1 = [105, 429, 755, 1080]   755 is the R after GYGY in subunit C; the Y is 754
        upper1 = [105, 429, 754, 1080]  # Y after GYG in every subunit (checked on a frame PDB)
        lower1 = [100, 424, 749, 1075]  #sf_residues
  
        upper2 = [100, 424, 749, 1075]  #sf_residues
        lower2 = [130,454,779,1105 ]  #asn_residues

        upper3 = [130,454,779,1105 ]
        lower3 = [138,462,787,1113]

        upper4 = [138,462,787,1113]  #hbc_residues
        lower4 = [265, 589, 914 ,1240]

        pip_mapping = {
            1301: "2b",
            1302: "2a",
            1303: "2c",
            1304: "G1"
        }

        # mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12_GAT/A_B_C/pip_residue_mapping.json"

        hbc_residues = [138,462,787,1113]
        hbc_diagonal_pairs = [(462, 787), (138, 1113 )]

        upper_gl_residues = [265, 589, 914, 1240 ]
        upper_gl_diagonal_pairs = [(589, 914), (265, 1240 )]

        lower_gl_residues = [259, 583, 908, 1234 ]
        lower_gl_diagonal_pairs = [(583, 908),(259, 1234 )]

        # sf_low_res_residues = [101, 425, 750, 1076]   the I of TIGYG; G2 and G12 WT use the T
        # sf_low_res_diagonal_pairs = [(101, 1076 ), (425, 750)]
        sf_low_res_residues = [100, 424, 749, 1075]  # T of TIGYG in every subunit (checked on a frame PDB)
        sf_low_res_diagonal_pairs = [(424, 749), (100, 1075)]

        glu_residues = [98,422,747,1073]
        glu_residues_pairs = [(422,747), (98,1073)]

        asn_residues = [130,454,779,1105 ]
        asn_residues_pairs = [(454,779), (130,1105)]

        pip_resids = [1301, 1302, 1303, 1304]

        gly_residues = [126, 450, 775, 1101]

        frame_duration = 0.075

        subunit_groups = {
            'A': [422, 454],  # GLU and ASN/ASP of subunit A
            'B': [98, 130],
            'C': [747, 779],
            'D': [1073, 1105]
        }
        sf_residues = [100, 424, 749, 1075]  

        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 4300

        # pip_mapping = {
        #     1301: "G1",
        #     1302: "2c",
        #     1303: "2a",
        #     1304: "2b"
        # }
        if args.channel_type == "G12_D173N":
            top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_D173N/RUN{run_number}/com.prmtop")
            traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_D173N/RUN{run_number}/protein.nc")
        else:
            top_file =    Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/mutant/G12_D173N/RUN{run_number}/com_4fs.prmtop")
            traj_file =   Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/mutant/G12_D173N/RUN{run_number}/protein.nc")
        results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)


    elif args.channel_type == "G12_E141Q" or args.channel_type == "G12_E141Q_4fs":
        # upper1 = [107, 431, 757, 1082]
        # upper1 = [105, 429, 755, 1080]   755 is the R after GYGY in subunit C (as in GAT / D173N)
        upper1 = [105, 429, 754, 1080]  # Y after GYG; assumes the GAT / D173N numbering (no frame checked)
        lower1 = [100, 424, 749, 1075]  #sf_residues
  
        upper2 = [100, 424, 749, 1075]  #sf_residues
        lower2 = [130,454,779,1105 ]  #asn_residues

        upper3 = [130,454,779,1105 ]
        lower3 = [138,462,787,1113]

        upper4 = [138,462,787,1113]  #hbc_residues
        lower4 = [265, 589, 914 ,1240]

        pip_mapping = {
            1301: "2b",
            1302: "2a",
            1303: "2c",
            1304: "G1"
        }

        print("HELLO")
        # mapping_json = "/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/find_pip_residue_mapping/G12_GAT/A_B_C/pip_residue_mapping.json"

        hbc_residues = [138,462,787,1113]
        hbc_diagonal_pairs = [(462, 787), (138, 1113 )]

        upper_gl_residues = [265, 589, 914, 1240 ]
        upper_gl_diagonal_pairs = [(589, 914), (265, 1240 )]

        lower_gl_residues = [259, 583, 908, 1234 ]
        lower_gl_diagonal_pairs = [(583, 908), (259, 1234 )]

        # sf_low_res_residues = [101, 425, 750, 1076]   the I of TIGYG; G2 and G12 WT use the T
        # sf_low_res_diagonal_pairs = [(101, 1076 ), (425, 750)]
        sf_low_res_residues = [100, 424, 749, 1075]  # T of TIGYG; assumes the GAT / D173N numbering (no frame checked)
        sf_low_res_diagonal_pairs = [(424, 749), (100, 1075)]

        glu_residues = [98,422,747,1073]
        glu_residues_pairs = [(422,747), (98,1073)]

        asn_residues = [130,454,779,1105 ]
        asn_residues_pairs = [(454,779), (130,1105)]

        pip_resids = [1301, 1302, 1303, 1304]

        gly_residues = [126, 450, 775, 1101]

        frame_duration = 0.075

        subunit_groups = {
            'A': [422, 454],  # GLU and ASN/ASP of subunit A
            'B': [98, 130],
            'C': [747, 779],
            'D': [1073, 1105]
        }
        sf_residues = [100, 424, 749, 1075]  

        start_frame = 0
        # start_frame = 2500
        # end_frame = 1000
        # end_frame = 1250
        end_frame = 6799
        # end_frame = 4300

        # pip_mapping = {
        #     1301: "G1",
        #     1302: "2c",
        #     1303: "2a",
        #     1304: "2b"
        # }

        if args.channel_type == "G12_E141Q":
            top_file =    Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_E141Q/RUN{run_number}/com.prmtop")
            traj_file =   Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/jaguar/GIRK12_E141Q/RUN{run_number}/protein.nc")
            results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        else:
            top_file =    Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/mutant/G12_E141Q/RUN{run_number}/com_4fs.prmtop")
            traj_file =   Path(f"/media/ziyue/0ee8ca64-ce91-46ac-a5e9-713084eedfed/mutant/G12_E141Q/RUN{run_number}/protein.nc")
            results_dir = Path(f"/media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/{args.channel_type}/RUN{run_number}")
        results_dir.mkdir(parents=True, exist_ok=True)


#########################################################################################


    from analysis.analyzer_utils import save_analyzer_state, load_analyzer_state, restore_analyzer_from_state
    # end_frame = 6562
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
                          pip_mapping=None if args.skip_pip_check else _cfg.get("pip_mapping"))
    except SubunitCheckError:
        if not args.skip_subunit_check:
            raise SystemExit("Subunit check failed - see the report above "
                             "(rerun with --skip_subunit_check to ignore it).")
        print("--skip_subunit_check: continuing although the subunit check failed")
    if args.skip_pip_check:
        print("--skip_pip_check: PIP2 sites were NOT checked -- do not trust PIP2 results of this run")
    if args.subunit_check_only:
        raise SystemExit("--subunit_check_only: done.")
    results_dir.mkdir(exist_ok=True)

    # start_frame = 5414
    # end_frame = 5553
    # start_frame = 5000
    # end_frame = 5500
    # start_frame = 6500
    start_frame = 0
    # start_frame = 2800
    # # start_frame = 6799

    end_frame = len(u.trajectory) - 1

    if args.esp_only:
        from analysis.cavity_esp_classical import run_cavity_esp
        ESP_FRAMES = {("G12", 3): [5606], ("G2", 14): [814], ("G12_E141Q", 5): [6220]}
        run_cavity_esp(
            u, glu_residues, asn_residues, results_dir=results_dir, run=run_number,
            channel_type=args.channel_type, frame_duration=frame_duration,
            extra_frames=ESP_FRAMES.get((args.channel_type, int(run_number)), []),
            stride=1,                                 # every frame
            force_rerun=args.force_pkl_generation,
            drop_girk1=(args.channel_type == "G12"),  # also the potential without E141 and without D173
        )
        raise SystemExit("--esp_only: done.")

    if args.stop_forces_only:
        from analysis.stop_forces import run_stop_forces_for_run
        is_g12 = args.channel_type == "G12"
        sc_dir = args.stop_forces_site_chain_dir or (
            results_dir.parent / "aggregated_site_chain" / ("t3.5_d10_stride5" if is_g12 else "t3.5_d2"))
        stride = args.stop_forces_stride or (5 if is_g12 else 1)
        cfg = dict(sf_up=upper1, sf_low=lower1, glu=glu_residues, asn=asn_residues, dt=frame_duration,
                   stride=stride)
        # 1) the site-chain frames only (G12 every 5th, 0.375 ns; G2 every frame, 0.4 ns): to compare
        #    the channels  -> results_dir/stop_forces/
        # 2) if the site-chain analysis used a stride (G12): every trajectory frame as well
        #    -> results_dir/stop_forces_every_frame/
        versions = [(None, "stop_forces")] + (
            [(1, "stop_forces_every_frame")] if stride > 1 and not args.stop_forces_no_every_frame else [])
        for step, folder in versions:
            print(f"\n=== stop forces, {folder} ===")
            run_stop_forces_for_run(
                u, cfg=cfg,
                site_chain_dir=sc_dir,
                run=run_number,
                out_dir=results_dir / folder,
                window_ns=0.75,    # averaging window at each stop
                cutoff=20.0,       # residue-based cutoff (A)
                step=step,         # None = only the site-chain frames; 1 = every frame
            )
        raise SystemExit("--stop_forces_only: done.")

    if args.hbc_open_closed_only:
        from analysis.hbc_open_closed import run_hbc_open_closed
        run_hbc_open_closed(u, hbc_residues, hbc_diagonal_pairs, results_dir,
                            manual_windows=args.hbc_windows,
                            subunit_groups=_cfg.get("subunit_groups"),
                            asn_residues=_cfg.get("asn_residues"),
                            column=args.hbc_column,
                            open_above=args.hbc_open_above,
                            close_below=args.hbc_close_below)
        raise SystemExit("--hbc_open_closed_only: done.")


    # python3 main.py --gate_states_pool /media/ziyue/328bfc27-c1a6-4fce-9199-95c389ecd48d/Konstantina/girk_analyser_results/G12
    if args.gate_states_only:
        from analysis.gate_states import run_gate_states
        run_gate_states(u, hbc_diagonal_pairs, sf_lower=_cfg.get("lower1"),
                        sf_upper=_cfg.get("upper1"), results_dir=results_dir,
                        subunit_groups=_cfg.get("subunit_groups"),
                        asn_residues=_cfg.get("asn_residues"), channel_type=args.channel_type,
                        min_jump=args.gs_min_jump)
        raise SystemExit("--gate_states_only: done.")
    if args.bd_jump_only:
        from analysis.bd_jump_residues import run_bd_jump_residues
        run_bd_jump_residues(u, hbc_diagonal_pairs, sf_lower=_cfg.get("lower1"),
                             sf_upper=_cfg.get("upper1"), results_dir=results_dir,
                             subunit_groups=_cfg.get("subunit_groups"),
                             asn_residues=_cfg.get("asn_residues"),
                             modes=("window", "segment") if args.bd_modes == "both"
                             else (args.bd_modes,),
                             channel_type=args.channel_type,
                             min_jump=args.bd_min_jump,
                             window=[int(w) for w in str(args.bd_window).split(",") if w.strip()],
                             segment_max=args.bd_segment_max)
        raise SystemExit("--bd_jump_only: done.")
    # end_frame = 3000
    print(f"Using end_frame = {end_frame} (last frame of trajectory)")

    if args.neighbors_resids:
        from analysis.residue_neighbors_analysis import run_residue_neighbors_analysis
        from analysis.converter import to_pdb
        if args.neighbors_resids.strip().lower() == "glu":
            nb_resids = [int(r) for r in glu_residues]
        else:
            nb_resids = [int(x) for x in args.neighbors_resids.replace(",", " ").split()]
        for r in nb_resids:
            print(f"  neighbours of resid {r} = "
                  f"{u.select_atoms(f'resid {r}').residues[0].resname}{to_pdb(r, args.channel_type)}")
        run_residue_neighbors_analysis(
            u=u, results_dir=results_dir, channel_type=args.channel_type,
            resids=nb_resids, start_frame=start_frame, end_frame=end_frame,
            threshold=4.0, prescreen_factor=3.0, smoothing_window=100,
            # partner must be < 4 A for >= ~7.35 % of the frames to be plotted
            # (500 frames for a 6800-frame G12 run, ~92 for a 1250-frame G2 run)
            min_frames=max(1, int(round(0.0735 * (end_frame - start_frame + 1)))),
        )
        raise SystemExit("--neighbors_resids: done.")

    if args.pip_binding_only:
        from analysis.pip_binding_quality import run_pip_binding_quality
        run_pip_binding_quality(
            u=u, results_dir=results_dir, channel_type=args.channel_type,
            pip_resids=pip_resids, pip_mapping=pip_mapping,
            start_frame=start_frame, end_frame=end_frame,
            cutoff=4.0, sb_cutoff=4.0, min_event=5,
            force_rerun=args.pip_force_rerun,
        )
        raise SystemExit("--pip_binding_only: done.")

    # if channel_type in ("G12", "G2"):
    #     from analysis.pore_salt_bridge import run_pore_salt_bridge, SaltBridgeCheckError

    #     try:
    #         run_pore_salt_bridge(
    #             universe         = u,
    #             results_dir      = results_dir,
    #             channel_type     = channel_type,
    #             frame_duration   = frame_duration,
    #             start_frame      = start_frame,
    #             end_frame        = end_frame,
    #             max_frames       = args.salt_bridge_frames,
    #             diagnostics_only = args.salt_bridge_diagnostics_only,
    #             force_rerun      = args.salt_bridge_rerun,
    #         )
    #     except SaltBridgeCheckError:
    #         raise SystemExit("Salt bridge diagnostics failed - see the message above.")
    
    ch1 = Channel(u, upper1, lower1, num=1, radius=2.5)
    ch2 = Channel(u, upper2, lower2, num=2, radius=15.0)
    ch3 = Channel(u, upper3, lower3, num=3, radius=15.0)
    ch4 = Channel(u, upper4, lower4, num=4, radius=10.0)

    if args.hbond_cavity_pairs:
        from analysis.hbond_by_cavity_ions import run_hbond_by_cavity_ions
        spec = args.hbond_cavity_pairs.strip()
        if spec.lower() == "glu":
            cav_pairs = [(int(g) - 4, int(g)) for g in glu_residues]
        else:
            cav_pairs = []
            for item in spec.replace(" ", "").split(","):
                a_, b_ = item.split("-")
                cav_pairs.append((int(a_), int(b_)))
        run_hbond_by_cavity_ions(
            u=u, results_dir=results_dir, channel_type=args.channel_type,
            residue_pairs=cav_pairs, channel1=ch1, channel2=ch2,
            start_frame=start_frame, end_frame=end_frame,
            hbond_dist=3.5, hbond_angle=120.0,
        )
        raise SystemExit("--hbond_cavity_pairs: done.")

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
    
    # from analysis.end2_utils import get_end2_all_frames, get_end3_all_frames

    # end2_all = get_end2_all_frames(results_dir, analyzer.permeation_events)
    # end3_all = get_end3_all_frames(results_dir, analyzer.permeation_events)

    # from analysis.ion_state_sequence import run_ion_state_sequence

    # run_ion_state_sequence(
    #     universe          = u,
    #     permeation_events = analyzer.permeation_events,
    #     glu_residues      = glu_residues,
    #     asn_residues      = asn_residues,
    #     results_dir       = results_dir,
    #     channel_type      = channel_type,
    #     frame_duration    = frame_duration,
    #     run               = run_number,
    #     channel2          = ch2,
    #     force_rerun       = False,
    # )

    # from analysis.pip_binding_quality import run_pip_binding_quality

    # run_pip_binding_quality(
    #     u            = u,
    #     results_dir  = results_dir,
    #     channel_type = args.channel_type,
    #     pip_resids   = pip_resids,
    #     pip_mapping  = pip_mapping,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     cutoff       = 4.0,
    #     sb_cutoff    = 4.0,
    #     min_event    = 5,
    #     force_rerun  = False,
    # )

    # from analysis.end2_contact_force import run_end2_contact_force

    # for ev in ("end_2", "end_3"):
    #     run_end2_contact_force(universe=u, permeation_events=analyzer.permeation_events,
    #                     results_dir=results_dir, channel_type=channel_type,
    #                     frame_duration=frame_duration, run=run_number, event=ev,
    #                     force_rerun=True)

    # from analysis.cavity_mobility import run_cavity_mobility

    # run_cavity_mobility(
    #     universe          = u,
    #     permeation_events = analyzer.permeation_events,
    #     results_dir       = results_dir,
    #     channel_type      = channel_type,
    #     frame_duration    = frame_duration,
    #     start_frame       = start_frame,
    #     end_frame         = end_frame,
    #     run               = run_number,
    #     glu_residues      = glu_residues,
    #     asn_residues      = asn_residues,
    #     hbc_residues      = hbc_residues,
    #     force_rerun       = False,
    # )

    # from analysis.cavity_water_regions import run_cavity_water_regions

    # run_cavity_water_regions(
    #     universe          = u,
    #     permeation_events = analyzer.permeation_events,
    #     results_dir       = results_dir,
    #     channel_type      = channel_type,
    #     frame_duration    = frame_duration,
    #     start_frame       = start_frame,
    #     end_frame         = end_frame,
    #     radius            = 12.0,
    #     run               = run_number,
    #     glu_residues      = glu_residues,
    #     asn_residues      = asn_residues,
    #     hbc_residues      = hbc_residues,
    #     force_rerun       = False,
    # )

    # from analysis.ion_hydration_regions import run_ion_hydration_regions

    # run_ion_hydration_regions(
    #     universe          = u,
    #     permeation_events = analyzer.permeation_events,
    #     results_dir       = results_dir,
    #     channel_type      = channel_type,
    #     frame_duration    = frame_duration,
    #     start_frame       = start_frame,
    #     end_frame         = end_frame,
    #     shell             = 3.5,
    #     run               = run_number,
    #     glu_residues      = glu_residues,
    #     asn_residues      = asn_residues,
    #     hbc_residues      = hbc_residues,
    #     force_rerun       = False,
    # )

    # from analysis.permeation_ion_table import run_permeation_ion_table

    # run_permeation_ion_table(
    #     universe          = u,
    #     permeation_events = analyzer.permeation_events,
    #     glu_residues      = glu_residues,
    #     asn_residues      = asn_residues,
    #     results_dir       = results_dir,
    #     channel_type      = channel_type,
    #     frame_duration    = frame_duration,
    #     start_frame       = start_frame,
    #     end_frame         = end_frame,
    #     cutoff            = 3.5,
    #     run               = run_number,
    #     force_rerun       = False,
    # )

    # from analysis.permeation_ion_stats import run_permeation_ion_stats

    # run_permeation_ion_stats(
    #     results_dir    = results_dir,
    #     channel_type   = channel_type,
    #     frame_duration = frame_duration,
    #     run            = run_number,
    #     force_rerun    = False,
    # )

    # from analysis.permeation_correlation import run_permeation_correlation

    # run_permeation_correlation(
    #     results_dir    = results_dir,
    #     channel_type   = channel_type,
    #     frame_duration = frame_duration,
    #     run            = run_number,
    #     force_rerun    = False,
    # )

    # from analysis.permeation_ion_combinations import run_permeation_combinations

    # run_permeation_combinations(
    #     results_dir  = results_dir,
    #     channel_type = channel_type,
    #     run          = run_number,
    #     unit         = "frames",
    #     force_rerun  = False,
    # )

    # from analysis.glu_asn_cavity_split_analysis import run_cavity_split_analysis

    # run_cavity_split_analysis(
    #     u                 = u,
    #     results_dir       = results_dir,
    #     channel_type      = args.channel_type,
    #     permeation_events = analyzer.permeation_events,
    #     frame_duration    = frame_duration,
    #     glu_resids      = glu_residues,
    #     asn_resids      = asn_residues,
    #     force_rerun       = True,
    # )

    # from analysis.pip_199_64_permeation_corr import build_hbc_permeation_percentage_table

    # triples = [
    #     (1301, 471, 336),
    #     (1302, 146, 10),
    #     (1303, 1120, 985),
    #     (1304, 795, 660),
    # ]

    # build_hbc_permeation_percentage_table(
    #     u              = u,
    #     triples        = triples,
    #     pip_mapping    = pip_mapping,
    #     results_dir    = results_dir,
    #     run_number     = run_number,
    #     channel_type   = args.channel_type,
    #     hbc_frames     = end3_all,
    #     start_frame    = start_frame,
    #     end_frame      = end_frame,
    #     phosphate      = "P5",
    #     cutoff         = 4.0,
    # )
    # from analysis.glu_asn_geometry_analysis import run_glu_asn_geometry_analysis

    # run_glu_asn_geometry_analysis(
    #     u                   = u,
    #     glu_residues        = glu_residues,
    #     glu_residues_pairs  = glu_residues_pairs,
    #     asn_residues        = asn_residues,
    #     asn_residues_pairs  = asn_residues_pairs,
    #     sf_low_res_residues = sf_low_res_residues,
    #     hbc_residues        = hbc_residues,
    #     results_dir         = results_dir,
    #     channel_type        = args.channel_type,
    #     start_frame         = start_frame,
    #     end_frame           = end_frame,
    #     frame_duration      = frame_duration,
    # )

    # CAVITY REFILLING / TRANSIT TIMES per run -> RUN*/cavity_refilling/cavity_refilling_results.csv;
    # pool the runs with aggregate_cavity_refilling.py (transit-time histograms, with and without
    # the frame-0 / pre-equilibration ions)
    # from analysis.cavity_refilling_analysis import run_cavity_refilling_analysis

    # run_cavity_refilling_analysis(
    #     permeation_events = analyzer.permeation_events,
    #     results_dir       = results_dir,
    #     channel_type      = args.channel_type,
    #     frame_duration    = frame_duration,
    #     end_frame         = end_frame,   # ← add this
    #     force_rerun       = True,
    # )

    # # only these channel types have a bound ligand
    # # only these channel types have a bound ligand — each may use a different resname
    # LIGAND_RESNAME_BY_CHANNEL = {
    #     "G12_ML":  "LIG",
    #     "G12_GAT": "GAT",
    # }
    # lig_resname = LIGAND_RESNAME_BY_CHANNEL.get(args.channel_type, None)

    # from analysis.ion_residue_force_analysis import run_ion_residue_force_analysis

    # run_ion_residue_force_analysis(
    #     u                   = u,
    #     permeation_events   = analyzer.permeation_events,
    #     glu_residues        = glu_residues,
    #     asn_residues        = asn_residues,
    #     sf_low_res_residues = sf_low_res_residues,
    #     hbc_residues        = hbc_residues,
    #     results_dir         = results_dir,
    #     channel_type        = args.channel_type,
    #     lig_resname         = lig_resname,
    # )

#============== REMOVE
    # from analysis.network_gating_distance_analysis import run_network_distance_analysis

    # run_network_distance_analysis(
    #     u=u,
    #     res_313=res_313,
    #     res_315=res_315,
    #     res_233=res_233,
    #     res_199=res_199,
    #     results_dir=results_dir,
    #     channel_type=args.channel_type,
    #     run_number=run_number,
    #     start_frame=start_frame,
    #     end_frame=end_frame,
    #     smooth_window=50,
    #     threshold=4.0,
    #     force_rerun=False,
    # )

    # from analysis.network_199_315_324_233 import run_network_distance_analysis

    # run_network_distance_analysis(
    #     u=u,
    #     res_324=res_324,
    #     res_315=res_315,
    #     res_233=res_233,
    #     res_199=res_199,
    #     results_dir=results_dir,
    #     channel_type=args.channel_type,
    #     run_number=run_number,
    #     start_frame=start_frame,
    #     end_frame=end_frame,
    #     smooth_window=50,
    #     threshold=4.0,
    #     force_rerun=False,
    # )

    # from analysis.relay_state_classification import run_relay_state_classification

    # run_relay_state_classification(
    #     results_dir=results_dir,
    #     channel_type=args.channel_type,
    #     run_number=run_number,
    #     mode="functional_atoms",
    #     threshold=4.0,
    #     min_occupancy_pct=2.0,
    # )

    # from analysis.residence_time_stratified_analysis import run_residence_time_stratified_analysis


    # run_residence_time_stratified_analysis(
    #     permeation_events = analyzer.permeation_events,
    #     results_dir       = results_dir,
    #     channel_type      = args.channel_type,
    #     frame_duration    = frame_duration,
    #     force_rerun       = True,   # or True/False, matching however you pass this elsewhere
    # )

    # from analysis.pmf_seed_frame_finder import run_pmf_seed_frame_selection

    # run_pmf_seed_frame_selection(
    #     u              = u,
    #     upper1         = upper1,
    #     lower1         = lower1,
    #     results_dir    = results_dir,
    #     channel_type   = args.channel_type,
    #     frame_duration = frame_duration,
    #     force_rerun    = True,
    # )
    # from analysis.cavity_environment_analysis import run_cavity_environment_analysis
    # do_cavity_environment = True
    # force_rerun_cavity_env = True

    # if do_cavity_environment:
    #     run_cavity_environment_analysis(
    #         u                     = u,
    #         results_dir           = results_dir,
    #         gate_definitions      = {
    #             "glu": {"residues": glu_residues,
    #                     "diagonal_pairs": glu_residues_pairs},
    #             "asn": {"residues": asn_residues,
    #                     "diagonal_pairs": asn_residues_pairs},
    #             "hbc": {"residues": hbc_residues,
    #                     "diagonal_pairs": hbc_diagonal_pairs},
    #             "sf":  {"residues": sf_low_res_residues,
    #                     "diagonal_pairs": sf_low_res_diagonal_pairs},
    #         },
    #         cavity_upper_residues = sf_residues,
    #         cavity_lower_residues = hbc_residues,
    #         permeation_events     = analyzer.permeation_events,
    #         permeation_stage      = "end_3",
    #         start_frame           = start_frame,
    #         end_frame             = end_frame,
    #         frame_duration        = frame_duration,
    #         channel_type          = args.channel_type,
    #         run_number            = run_number,
    #         force_rerun           = force_rerun_cavity_env,
    #     )
    #=============== PIP ANALYSIS =============================================

    # from analysis.pip_pose_analysis import run_pip_pose_analysis

    # run_pip_pose_analysis(
    #     u            = u,
    #     mapping_json = mapping_json,
    #     results_dir  = results_dir,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     channel_type = channel_type,
    #     end2_all     = end2_all,   # from get_end2_all_frames()
    #     end3_all     = end3_all,   # from get_end3_all_frames()
    # )

    # from analysis.lys90_cooccurrence_analysis import run_lys90_cooccurrence_analysis

    # run_lys90_cooccurrence_analysis(
    #     u            = u,
    #     mapping_json = mapping_json,
    #     results_dir  = results_dir,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     channel_type = channel_type,
    #     end2_all     = end2_all,
    #     end3_all     = end3_all,
    # )

    # from analysis.pip_pocket_geometry import run_pip_pocket_geometry

    # run_pip_pocket_geometry(
    #     u            = u,
    #     mapping_json = mapping_json,
    #     results_dir  = results_dir,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     channel_type = args.channel_type,
    # )

    # from analysis.pip_headgroup_distances import run_pip_headgroup_distances

    # run_pip_headgroup_distances(
    #     u            = u,
    #     mapping_json = mapping_json,
    #     results_dir  = results_dir,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     channel_type = args.channel_type,
    #     end2_all     = end2_all,
    #     end3_all     = end3_all,
    # )

    # from analysis.pip_proximity_analysis import run_pip_proximity_analysis

    
 
    # run_pip_proximity_analysis(
    #     u                = u,
    #     results_dir      = results_dir,
    #     start_frame      = start_frame,
    #     end_frame        = end_frame,
    #     channel_type     = args.channel_type,
    #     pip_resids       = pip_resids,
    #     pip_mapping      = pip_mapping,
    #     threshold        = 4.0,
    #     prescreen_factor = 5.0,
    #     smoothing_window = 20,
    #     end2_all         = end2_all,
    #     end3_all         = end3_all,
    # )

    # from analysis.pip_gate_correlation import run_pip_gate_correlation

    # run_pip_gate_correlation(
    #     results_dir      = results_dir,
    #     prescreen_factor = 5.0, # Used to find the pip_proximity folder — it looks for pip_proximity_5/ in your results directory
    #     min_r            = 0.2, # The minimum absolute Spearman correlation |r| to include in the filtered output files
    # )

    # from analysis.pip_rmsd_analysis import run_pip_rmsd_analysis

    
    # run_pip_rmsd_analysis(
    #     u            = u,
    #     results_dir  = results_dir,
    #     start_frame  = start_frame,
    #     end_frame    = end_frame,
    #     channel_type = args.channel_type,
    #     pip_mapping  = pip_mapping,
    # )

    # from analysis.residue_pip_p4p5_proximity import run_p4p5_proximity

    # run_p4p5_proximity(
    #     u             = u,
    #     pairs         = [(1301, 471), (1302, 146), (1303, 1120), (1304, 795)],
    #     results_dir   = results_dir,
    #     start_frame   = start_frame,
    #     end_frame     = end_frame,
    #     channel_type  = args.channel_type,
    #     cutoff        = 4.0,
    #     force=False,   # default — use cache if valid, else compute
    #     gate_filters  = [
    #         {
    #             "name": "hbc",
    #             "csv": results_dir / "hbc_distances.csv",
    #             "thresholds": [5, 6, 7, 8, 9, 10, 11, 12],
    #         },
    #         {
    #             "name": "upper_gl",
    #             "csv": results_dir / "upper_gl_distances.csv",
    #             "thresholds": [5, 6, 7, 8, 9, 10, 11, 12],
    #         },
    #     ],
    # )
    # from analysis.residue_pip_two_residues_proximity import run_phosphate_two_residue_proximity

    # triples = [
    #     (1301, 471, 336),   # PIP1301 <-> 199.2b / 64.2b
    #     (1302, 146, 10),    # PIP1302 <-> 188.G1 / ARG at G1 copy
    #     (1303, 1120, 985),  # PIP1303 <-> 199.2c / 64.2c
    #     (1304, 795, 660),   # PIP1304 <-> 199.2a / 64.2a
    # ]

    # gate_filters = [
    #     {
    #         "name": "hbc",
    #         "csv": results_dir / "hbc_distances.csv",
    #         "thresholds": [5, 6, 7, 8, 9, 10, 11, 12],
    #     },
    #     {
    #         "name": "upper_gl",
    #         "csv": results_dir / "upper_gl_distances.csv",
    #         "thresholds": [5, 6, 7, 8, 9, 10, 11, 12],
    #     },
    # ]

    # # P5 vs residues 199/64
    # run_phosphate_two_residue_proximity(
    #     u                  = u,
    #     triples            = triples,
    #     results_dir        = results_dir,
    #     start_frame        = start_frame,
    #     end_frame          = end_frame,
    #     channel_type       = args.channel_type,
    #     phosphate          = "P5",
    #     cutoff             = 4.0,
    #     res_a_label        = "199",
    #     res_b_label        = "64",
    #     res_a_aa           = "LYS",
    #     res_b_aa           = "LYS",
    #     res_b_aa_overrides = {10: "ARG"},   # G1 copy of residue 64 is an Arg
    #     force              = False,
    #     gate_filters       = gate_filters,
    # )

    # # P4 vs residues 199/64 — same triples, written to a separate folder
    # run_phosphate_two_residue_proximity(
    #     u                  = u,
    #     triples            = triples,
    #     results_dir        = results_dir,
    #     start_frame        = start_frame,
    #     end_frame          = end_frame,
    #     channel_type       = args.channel_type,
    #     phosphate          = "P4",
    #     cutoff             = 4.0,
    #     res_a_label        = "199",
    #     res_b_label        = "64",
    #     res_a_aa           = "LYS",
    #     res_b_aa           = "LYS",
    #     res_b_aa_overrides = {10: "ARG"},
    #     force              = False,
    #     gate_filters       = gate_filters,
    # )
    #=============== PIP ANALYSIS END =============================================

    # from analysis.hbc_open_pip_analysis import run_hbc_open_pip_analysis

    # run_hbc_open_pip_analysis(
    #     results_dir      = results_dir,
    #     hbc_threshold    = 5.0,
    #     contact_cutoff   = 4.0,
    #     prescreen_factor = 5.0,
    # )

    # ===================== DCCM analysis =========================================
    # from analysis.dccm_pathway_analysis import run_dccm_pathway_analysis

    # run_dccm_pathway_analysis(
    #     u              = u,
    #     results_dir    = results_dir,
    #     channel_type   = args.channel_type,
    #     start_frame    = 1000,
    #     end_frame      = 6800,
    #     residue_pairs  = [
    #         ("192.2b", "192.2a"),
    #         ("192.2b", "192.2c"),
    #         ("192.2b", "181.G1"),

    #         ("90.2b", "192.2b"),

    #         ("197.2b", "192.2b"),
    #         ("197.2b", "192.2a"),
    #         ("197.2b", "192.2c"),
    #         ("197.2b", "181.G1"),

    #         ("194.2a", "192.2b"),
    #         ("194.2a", "192.2a"),
    #         ("194.2a", "192.2c"),
    #         ("194.2a", "181.G1"),
    #     ],
    #     corr_threshold = 0.7,
    #     dist_cutoff    = 6.0,
    # )

    # ===================== Kink analysis =========================================
    # from analysis.helix_bending_analysis import run_helix_bending_analysis

    # run_helix_bending_analysis(
    #     u                = u,
    #     results_dir      = results_dir,
    #     channel_type     = args.channel_type,
    #     gly_residues     = gly_residues,
    #     start_frame      = start_frame,
    #     end_frame        = end_frame,
    #     window           = 1,
    #     smoothing_window = 100,
    # )
    # # ============================ Neighboring Residues ================================
#     from analysis.residue_neighbors_analysis import run_residue_neighbors_analysis

# # G12 [262,587,911,1236], #[1122, 473, 797, 148],               #gln[1118, 469, 793, 144],      # [1122, 473, 797, 148], 
# # G2 gln
# # g12_gat [143,467,792,1118]
#     run_residue_neighbors_analysis(
#         u                = u,
#         results_dir      = results_dir,
#         channel_type     = args.channel_type,
#         resids           =  [471, 146, 1120, 795], #199 g12
#         start_frame      = start_frame,
#         end_frame        = end_frame,
#         threshold        = 4.0,
#         prescreen_factor = 3.0,
#         smoothing_window = 100,
#         min_frames       = 500,  # must be < 4Å for at least 500 frames (~7% of trajectory)
#     )

#############################################

    # from analysis.hbond_occupancy_gln197_lys199 import run_hbond_occupancy_gln197_lys199

    # run_hbond_occupancy_gln197_lys199(results_dir=results_dir)

    # # ======================= Hbonds when residue is close to P5 vs when it is far =========================
    # from analysis.pip_bound_free_hbond_analysis import run_pip_bound_free_hbond_analysis

    # run_pip_bound_free_hbond_analysis(
    #     results_dir      = results_dir,
    #     resid_query      = "197",
    #     pip_resids       = [1301, 1302, 1303, 1304],
    #     pip_mapping      = pip_mapping,
    #     threshold        = 4.0,
    #     prescreen_factor = 5.0,
    # )

    # ============================ chi_angle_analysis ==========================
    # from analysis.chi_angle_analysis import run_chi_angle_analysis

    # run_chi_angle_analysis(
    #     u                = u,
    #     results_dir      = results_dir,
    #     channel_type     = args.channel_type,
    #     resids           = [469],   # GLN197.2b
    #     start_frame      = start_frame,
    #     end_frame        = end_frame,
    #     smoothing_window = 100,
    # )

#  #  # ==================== Protein Rmsd ===========================
#     from analysis.protein_rmsd_analysis import run_protein_rmsd_analysis

#     run_protein_rmsd_analysis(
#         u                = u,
#         results_dir      = results_dir,
#         channel_type     = args.channel_type,
#         start_frame      = start_frame,
#         end_frame        = end_frame,
#         smoothing_window = 100,
#     )

    # ==================== Hbond detection ============================

    # from analysis.hbond_pair_analysis import run_hbond_pair_analysis

    # run_hbond_pair_analysis(
    #     u                = u,
    #     results_dir      = results_dir,
    #     channel_type     = args.channel_type,
    #     residue_pairs    = [(469, 591)],  # GLN197.2b ↔ MET319.2b
    #     start_frame      = start_frame,
    #     end_frame        = end_frame,
    #     smoothing_window = 100,
    #     hbond_dist       = 4,
    #     hbond_angle      = 120.0,
    # )

    # from analysis.hbc_rmsf_analysis import run_hbc_rmsf_analysis

    # run_hbc_rmsf_analysis(
    #     u              = u,
    #     hbc_residues   = hbc_residues,
    #     results_dir    = results_dir,
    #     channel_type   = args.channel_type,
    #     start_frame    = start_frame,
    #     end_frame      = end_frame,
    #     frame_duration = frame_duration,
    #     smoothing_window = 100,
    # )

    # from analysis.untracked_cavity_ions import run_untracked_cavity_ions

    # run_untracked_cavity_ions(
    #     u           = u,
    #     channel2    = ch2,
    #     results_dir = results_dir,
    #     start_frame = start_frame,
    #     end_frame   = end_frame,
    #     frame_duration = frame_duration,
    # )

    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    # from analysis.ion_ion_permeation_analysis import run_ion_ion_permeation_analysis

    # run_ion_ion_permeation_analysis(
    #     u                   = u,
    #     permeation_events   = analyzer.permeation_events,
    #     channel1            = ch1,
    #     channel2            = ch2,
    #     sf_low_res_residues = sf_low_res_residues,
    #     hbc_residues        = hbc_residues,
    #     results_dir         = results_dir,
    #     channel_type        = args.channel_type,
    # )

    # from analysis.cavity_occupancy_analysis import run_cavity_occupancy_analysis

    # cavity_analyzer = run_cavity_occupancy_analysis(
    #     universe=u,
    #     channel2=ch2,
    #     permeation_events=analyzer.permeation_events,
    #     asn_residues=asn_residues,
    #     glu_residues=glu_residues,
    #     subunit_groups=subunit_groups,
    #     channel_type=channel_type,
    #     threshold=3.0,
    #     results_dir=f"{results_dir}/cavity_occupancy",
    #     channel3=ch3,            # add this
    #     hbc_residues=hbc_residues,  # add this
    #     force_rerun=True,
    # )

    # # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    # from analysis.cavity_occupancy_analysis import run_cavity_occupancy_analysis
    # run_cavity_occupancy_analysis(
    #     u, ch2, analyzer.permeation_events,
    #     asn_residues, glu_residues, subunit_groups,
    #     channel_type=args.channel_type,
    #     results_dir=results_dir,   # base RUN*/ dir — subfolder created automatically
    #     start_frame=start_frame, end_frame=end_frame, frame_duration=frame_duration,
    #     channel3=ch3, hbc_residues=hbc_residues,
    #     channel1=ch1, sf_residues=sf_residues,
    #     force_rerun=args.force_pkl_generation,
    # )

    # # from analysis.permeation_stage_times import run_permeation_stage_times_analysis
    # # run_permeation_stage_times_analysis(
    # #     permeation_events=analyzer.permeation_events,
    # #     results_dir=results_dir,
    # #     channel_type=args.channel_type,
    # #     frame_duration=frame_duration,
    # # )

    # from analysis.ion_residue_force_analysis import run_ion_residue_force_analysis

    # run_ion_residue_force_analysis(
    #     u                   = u,
    #     permeation_events   = analyzer.permeation_events,
    #     glu_residues        = glu_residues,
    #     asn_residues        = asn_residues,
    #     sf_low_res_residues = sf_low_res_residues,
    #     hbc_residues        = hbc_residues,
    #     results_dir         = results_dir,
    #     channel_type        = args.channel_type,
    # )

    # from analysis.ion_axial_motion import run_ion_cavity_analysis

    # run_ion_cavity_analysis(
    #     u                          = u,
    #     permeation_events          = analyzer.permeation_events,
    #     sf_low_res_residues        = sf_low_res_residues,
    #     hbc_residues               = hbc_residues,
    #     glu_residues               = glu_residues,
    #     asn_residues               = asn_residues,
    #     results_dir                = results_dir,
    #     frame_duration             = frame_duration,
    #     channel_type               = args.channel_type,
    #     hbc_oscillation_threshold  = 10.0,   # change this to adjust the filter
    # )

    # from analysis.cavity_water_count import run_cavity_water_count

    # run_cavity_water_count(
    #     u=u,
    #     channel2=ch2,
    #     permeation_events=analyzer.permeation_events,
    #     results_dir=results_dir,
    #     start_frame=start_frame,
    #     end_frame=end_frame,
    # )
    # from analysis.cavity_water_flux import run_cavity_water_flux

    # run_cavity_water_flux(
    #     u=u,
    #     channels=(ch1, ch2, ch3, ch4),
    #     permeation_events=analyzer.permeation_events,
    #     results_dir=results_dir,
    #     start_frame=start_frame,
    #     end_frame=end_frame,
    #     frame_duration=frame_duration,
    # )
    # from analysis.cavity_water_residence import run_cavity_water_residence

    # run_cavity_water_residence(
    #     u=u,
    #     channel2=ch2,
    #     results_dir=results_dir,
    #     start_frame=start_frame,
    #     end_frame=end_frame,
    #     water_radius=12.0,
    # )

    # from analysis.asn_axis_analysis import run_asn_axis_analysis

    # run_asn_axis_analysis(u, sf_residues, hbc_residues, asn_residues,
    #                   results_dir, channel_type=args.channel_type,
    #                   start_frame=start_frame, end_frame=end_frame,
    #                   use_ca=False)


    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    # from analysis.ion_force_correlation_analysis import run_force_correlation_analysis

    # force_analyzer = run_force_correlation_analysis(
    #     universe=u, channel1=ch1, channel2=ch2,
    #     permeation_events=analyzer.permeation_events,
    #     asn_residues=asn_residues, glu_residues=glu_residues,
    #     results_dir=results_dir / "force_correlation_analysis"
    # )

    # from analysis.dihedral_analysis_module import run_dihedral_analysis

    # # In your main(), after your ion permeation analysis:
    # dihedral_results, peak_frames = run_dihedral_analysis(
    #     u=u,                           # Your existing Universe
    #     channel_type=args.channel_type,        # Or args.channel_type
    #     results_dir=results_dir/ "dihedral_analysis"       # Your existing results directory
    # )

    # if args.channel_type in ["G12_ML", "G12_GAT"]:
    #     from analysis.ligand_distance_analysis import run_ligand_distance_analysis
    #     run_ligand_distance_analysis(
    #         u                  = u,
    #         results_dir        = results_dir,
    #         start_frame        = start_frame,
    #         end_frame          = end_frame,
    #         channel_type       = args.channel_type,
    #         frame_duration     = frame_duration,
    #         permeation_events  = analyzer.permeation_events,  # ← add this
    #     )

    # if args.channel_type in ["G12_ML", "G12_GAT"]:
    #     from analysis.ligand_cavity_correlation_analysis import (
    #         run_ligand_cavity_correlation_analysis
    #     )
    #     run_ligand_cavity_correlation_analysis(
    #         results_dir       = results_dir,
    #         permeation_events = analyzer.permeation_events,
    #         channel_type      = args.channel_type,
    #     )

#     from analysis.ion_proximity_analysis import run_ion_proximity_analysis

#     run_ion_proximity_analysis(
#         u=u,
#         results_dir=results_dir,
#         glu_residues=glu_residues,
#         asn_residues=asn_residues,
#         channel_type=args.channel_type,
#         start_frame=start_frame,
#         end_frame=end_frame,
#         threshold=4
#     )

# # ========== GEOMETRY ANALYSIS (AFTER MAIN ANALYSIS) ==========
#     if len(analyzer.permeation_events) > 0:
#         print("\n" + "="*80)
#         print("RUNNING RESIDUE GEOMETRY ANALYSIS")
#         print("="*80)
        
#         # Import the geometry analyzer
#         from analysis.analyze_angles import run_angle_analysis
        
        
#         all_residues_for_angles = asn_residues + glu_residues  # Add any others you want
    
#         run_angle_analysis(
#             topology_file=top_file,
#             trajectory_file=traj_file,
#             results_dir=results_dir,
#             residue_ids=all_residues_for_angles,
#             start_frame=start_frame,
#             end_frame=end_frame,
#             permeation_stage='end_2'  # Mark permeation events at end_2
#         )
        
#         print("\n" + "="*80)
#         print("GEOMETRY ANALYSIS COMPLETE!")
#         print("="*80)

#     from analysis.permeation_frame_significance import test_permeation_frame_significance

#         # The function will extract them from start_2 to end_2-1 for each ion
#     significance_results = test_permeation_frame_significance(
#         universe=u,
#         channel2=ch2,
#         all_residues=asn_residues + glu_residues,
#         permeation_events=analyzer.permeation_events,  # Must have 'ion_id', 'start_2', 'end_2'
#         results_dir=results_dir / "significance_analysis_end1",
#         channel_type=channel_type,
#         n_bootstrap=1000,
#         sample_size=50,
#         min_frames_method2=100,
#         use_end1=True  # Use end_1 instead of start_2!
#     )
    
#     print("\n✓ Statistical significance analysis complete!")

    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    # from analysis.occupancy_alignment import run_comprehensive_end2_analysis

    # ============= COMPREHENSIVE END_2 ANALYSIS =============
    # if len(analyzer.permeation_events) > 0:
    #     print("\n" + "="*80)
    #     print("Running Comprehensive end_2 Analysis...")
    #     print("="*80)

    #     threshold=3
    #     comp_analyzer = run_comprehensive_end2_analysis(
    #         universe=u,
    #         channel1=ch1,
    #         channel2=ch2,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         subunit_groups=subunit_groups,
    #         channel_type=channel_type,
    #         threshold=threshold,  # Distance threshold for "close to residue"
    #         results_dir=f"{results_dir}/occupancy_alignment/{threshold}"  # <-- Separate folder
    #     )

    #     print("\nComprehensive end_2 Analysis Complete!")



    # (uses the SF cylinder ch1: rerun after an SF residue fix, e.g. with --force_pkl_generation)
    # if len(analyzer.permeation_events) > 0:
    #     sf_analyzer = run_sf_alignment_analysis(
    #         universe=u,
    #         channel1=ch1,
    #         channel2=ch2,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         results_dir=results_dir
    #     )


    # from analysis.closest_residue_analysis import run_closest_residue_analysis

    # threshold=3
    # closest_res_analyzer = run_closest_residue_analysis(
    #     universe=u,
    #     permeation_events=analyzer.permeation_events,
    #     asn_residues=asn_residues,
    #     glu_residues=glu_residues,
    #     channel_type=channel_type,
    #     threshold=threshold,
    #     analysis_start_frame=start_frame,
    #     residue_types=['ASN'],  # Only ASN
    #     results_dir=f"{results_dir}/closest_res/{threshold}"
    # )  

    # from analysis.longest_duration_analysis import run_last_duration_analysis
    # threshold = 2.5
    # min_duration = 3

    # # Run 1: RESIDUE-LEVEL
    # run_last_duration_analysis(
    #     universe=u,
    #     permeation_events=analyzer.permeation_events,
    #     asn_residues=asn_residues,
    #     glu_residues=glu_residues,
    #     channel_type=channel_type,
    #     threshold=threshold,
    #     min_duration=min_duration,
    #     analysis_start_frame=start_frame,
    #     residue_types=['ASN', 'GLU'],
    #     subunit_groups=None,  # <-- Residue mode
    #     results_dir=f"{results_dir}/duration_residue/{threshold}_{min_duration}"
    # )

    # # Run 2: SUBUNIT-LEVEL
    # run_last_duration_analysis(
    #     universe=u,
    #     permeation_events=analyzer.permeation_events,
    #     asn_residues=asn_residues,
    #     glu_residues=glu_residues,
    #     channel_type=channel_type,
    #     threshold=threshold,
    #     min_duration=min_duration,
    #     analysis_start_frame=start_frame,
    #     residue_types=['ASN', 'GLU'],
    #     subunit_groups=subunit_groups,  # <-- Subunit mode
    #     results_dir=f"{results_dir}/duration_subunit/{threshold}_{min_duration}"
    # )

    # FIRST contact after leaving the SF (end_1 -> end_2, same window as the last contact)
    # from analysis.longest_duration_analysis import run_first_duration_analysis
    # threshold = 3.5
    # min_duration = 10
    # for groups, mode in ((None, "residue"), (subunit_groups, "subunit")):
    #     run_first_duration_analysis(
    #         universe=u,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         channel_type=channel_type,
    #         threshold=threshold,
    #         min_duration=min_duration,
    #         analysis_start_frame=start_frame,
    #         residue_types=['ASN', 'GLU'],
    #         subunit_groups=groups,
    #         results_dir=f"{results_dir}/duration_first_{mode}/{threshold}_{min_duration}"
    #     )

    # FIRST TOUCH: first residue within the threshold in the first `window` frames after the SF
    # (no minimum duration; reads only `window` frames per event, so it is fast)
    # #hereeee
    # from analysis.longest_duration_analysis import run_first_touch_analysis
    # threshold = 3.5
    # window = 10
    # for groups, mode in ((None, "residue"), (subunit_groups, "subunit")):
    #     run_first_touch_analysis(
    #         universe=u,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         channel_type=channel_type,
    #         threshold=threshold,
    #         window=window,
    #         analysis_start_frame=start_frame,
    #         residue_types=['ASN', 'GLU'],
    #         subunit_groups=groups,
    #         results_dir=f"{results_dir}/duration_touch_{mode}/{threshold}_w{window}"
    #     )

    # LAST TOUCH: last residue within the threshold in the last `window` frames before the
    # ion leaves the cavity (end_2); no minimum duration, reads only `window` frames per event
    # from analysis.longest_duration_analysis import run_last_touch_analysis
    # threshold = 3.5
    # window = 10
    # for groups, mode in ((None, "residue"), (subunit_groups, "subunit")):
    #     run_last_touch_analysis(
    #         universe=u,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         channel_type=channel_type,
    #         threshold=threshold,
    #         window=window,
    #         analysis_start_frame=start_frame,
    #         residue_types=['ASN', 'GLU'],
    #         subunit_groups=groups,
    #         results_dir=f"{results_dir}/duration_lasttouch_{mode}/{threshold}_w{window}"
    #     )

    # GLU / ASN OCCUPANCY AT SF EXIT: first touch (same rule as FIRST TOUCH) + which GLU and
    # ASN/ASP residues have another K+ at <= threshold, at end_1, at the touch and around end_1
    # (needs analyzer.permeation_events: the saved-state / IonPermeationAnalysis block above)
    # window = 10    first touch in the first 10 frames after the SF -> glu_occupancy_exit/3.5_w10/
    # window = None  no window: first touch anywhere in the cavity (end_1 to end_2) -> glu_occupancy_exit/3.5_no_w/
    # from analysis.glu_occupancy_at_exit import run_glu_occupancy_at_exit_analysis, settings_folder
    # threshold = 3.5
    # window = None
    # run_glu_occupancy_at_exit_analysis(
        # universe=u,
        # permeation_events=analyzer.permeation_events,
        # asn_residues=asn_residues,
        # glu_residues=glu_residues,
        # channel_type=channel_type,
        # threshold=threshold,
        # window=window,
        # analysis_start_frame=start_frame,
        # sf_residues=lower1,      # SF bottom (CA - 3 Å) = top of the GLU region
        # results_dir=f"{results_dir}/glu_occupancy_exit/{settings_folder(threshold, window)}"
    # )


    # SF OCCUPANCY: K+ in the SF (ch1, region 1) at every frame, from analyzer.ion_region_tracking
    # (no trajectory reading), and the frame each permeating ion leaves the SF (end_1).
    # -> sf_occupancy/ (per-frame CSV, summary JSON, time series). Aggregate over runs with
    # aggregate_sf_occupancy.py (mean occupancy vs permeations, occupancy distribution, 50 ns windows).
    # (needs analyzer.permeation_events: the saved-state / IonPermeationAnalysis block above)
    # from analysis.sf_occupancy import run_sf_occupancy_analysis
    # run_sf_occupancy_analysis(
    #     ion_region_tracking=analyzer.ion_region_tracking,
    #     permeation_events=analyzer.permeation_events,
    #     start_frame=analyzer.start_frame,
    #     end_frame=analyzer.end_frame,
    #     run=run_number,
    #     results_dir=results_dir,
    #     frame_duration=frame_duration,
    #     force_rerun=args.force_pkl_generation
    # )

    # TOUCH -> NEXT STAY: first touch on the ASN/ASP ring, the next residue the ion stays on
    # (stays as in the last/first-contact plots), split by GLUs occupied when it leaves the
    # touched residue. First touch anywhere from end_1 to end_2 (no_window=True; False: first
    # 2 frames for G2, 10 for G12). Stays >= 2 frames for G2, 10 for G12 systems.
    # -> touch_to_next_stay/t3.5_wno_d10/ (G2: t3.5_wno_d2/); G12 systems also with stays >= 5 frames
    # -> touch_to_next_stay/t3.5_wno_d5/. Needs ch1 / ch2 (regions 1 and 2) for the K+ above / below.
    # (needs analyzer.permeation_events: the saved-state / IonPermeationAnalysis block above)
    # from analysis.touch_to_next_stay import run_touch_to_next_stay_analysis
    # load_mode 'glu': figures 2-3 split by GLUs occupied; 'above': by K+ above the ion in the
    # cavity (ch2), in <settings>_above/. Both store n_glu_occupied, n_above, n_below, n_sf.
    # stay_settings = [None] + ([5] if channel_type.startswith("G12") else [])   # None: 10 G12, 2 G2
    # for load_mode, min_duration in [(m, d) for m in ('glu', 'above') for d in stay_settings]:
    #     run_touch_to_next_stay_analysis(
    #         universe=u,
    #         permeation_events=analyzer.permeation_events,
    #         asn_residues=asn_residues,
    #         glu_residues=glu_residues,
    #         channel_type=channel_type,
    #         run=run_number,
    #         results_dir=results_dir,
    #         frame_duration=frame_duration,
    #         cutoff=3.5,
    #         min_duration=min_duration,
    #         analysis_start_frame=start_frame,
    #         no_window=True,
    #         load_mode=load_mode,
    #         channel1=ch1,
    #         channel2=ch2,
    #         force_rerun=args.force_pkl_generation   # n_sf uses the SF cylinder ch1
    #     )

    # CLASSICAL CAVITY ESP: the electrostatic potential in the Glu -> Asn/Asp cylinders of the QM analysis
    # (esp_cylinders.py), from the force-field charges of the same atoms (8 ring residues + ACE/NME-like caps,
    # no ions), on a regular mesh, every frame + the frames of interest (the QM frames). Validated against
    # the QM with esp_classical_check.py. One pass per run -> cavity_esp/ (cached); pool with
    # aggregate_cavity_esp.py.
    # from analysis.cavity_esp_classical import run_cavity_esp
    # ESP_FRAMES = {("G12", 3): [5606], ("G2", 14): [814], ("G12_E141Q", 5): [6220]}
    # run_cavity_esp(
    #     u, glu_residues, asn_residues, results_dir=results_dir, run=run_number,
    #     channel_type=args.channel_type, frame_duration=frame_duration,
    #     extra_frames=ESP_FRAMES.get((args.channel_type, int(run_number)), []),
    #     stride=1,                                 # every frame
    #     force_rerun=args.force_pkl_generation,
    #     drop_girk1=(args.channel_type == "G12")   # also the potential without E141 and without D173
    # )

    # # GLU IONS + H-BONDS: per frame and cavity Glu (glu_residues), its side chain-side chain H-bonds
    # # with the 4 partners (GIRK2 S148 W106 Q176 N184, GIRK1 F137 W95 Q165 D173) and the K+ within
    # # 3.5 A of any Glu atom / of its carboxylate O. The H-bonds are READ from hbond_by_cavity_ions/
    # # (run main.py --hbond_cavity_pairs first; it stops and prints the command if any are missing).
    # # -> glu_ion_hbond/<GLU>/ (cached; --force_pkl_generation redoes it); pool with
    # # aggregate_glu_ion_hbond.py.
    # from analysis.glu_ion_hbond import run_glu_ion_hbond
    # run_glu_ion_hbond(
    #     u=u, results_dir=results_dir, channel_type=args.channel_type,
    #     glu_residues=glu_residues, channel1=ch1, channel2=ch2,
    #     start_frame=start_frame, end_frame=end_frame,
    #     run_number=run_number, force_rerun=args.force_pkl_generation,
    # )

    # SITE-TO-SITE CHAIN: every permeating ion as visits to the GLU / ASN-ASP residues,
    # state = residue | K+ above | K+ below when it leaves; network, exit by K+ counts
    # (real and control), crowding checks, Markov tests. Only ions entering after the
    # protein has equilibrated (fitted Ca RMSD flat) are analysed. Stays >= 10 frames
    # for G12, 2 for G2. -> site_chain/t3.5_d10/ (G2: t3.5_d2/); pool the runs with
    # aggregate_site_chain.py. Needs ch1 / ch2 (regions 1 and 2) for the K+ counts.
    from analysis.site_chain import run_site_chain
    run_site_chain(
        u, analyzer.permeation_events, asn_residues, glu_residues,
        channel1=ch1, channel2=ch2,
        results_dir=results_dir,
        run=run_number,
        channel_type=channel_type,
        frame_duration=frame_duration,
        analysis_start_frame=start_frame,
        force_rerun=args.force_pkl_generation   # recollect the frames (reads the trajectory again)
    )

    # # WATER AT THE SITE-CHAIN STOPS: per frame of every permeation, the waters in the first shell of
    # # the permeating K+ (3.4 A) and the waters within 3.5 A of each Glu/Asp/Asn side-chain oxygen.
    # # One trajectory pass -> visit_water/ (cached); pool with aggregate_visit_water.py (joins to the
    # # site-chain visits, ion tracking and, with --pairs, the H-bond state).
    # from analysis.visit_water import run_visit_water
    # run_visit_water(
    #     u, analyzer.permeation_events, asn_residues, glu_residues,
    #     results_dir=results_dir, run=run_number, channel_type=channel_type,
    #     force_rerun=args.force_pkl_generation
    # )

    # # H-BOND OF EACH GLU TO THE RESIDUE 4 BEFORE IT (GIRK2 S148 above E152, GIRK1 F137 above E141),
    # # for the visit-1 / ion-tracking split by bond state (aggregate_visit_hbond.py) and the water split.
    # # -> hbond_analysis/<RES><pdb>_<GLU><pdb>/hbond_per_frame.csv; the folder name carries the residue
    # # names from the topology, so check it reads SER148..._GLU152... (PHE137..._GLU141... for GIRK1).
    # # Pairs already done (hbond_per_frame.csv present) are skipped.
    # from analysis.hbond_pair_analysis import run_hbond_pair_analysis
    # from analysis.converter import to_pdb
    # def _hb_done(a, b):
    #     name = lambda r: f"{u.select_atoms(f'resid {r}').residues[0].resname}{to_pdb(r, args.channel_type)}"
    #     d = results_dir / "hbond_analysis" / f"{name(a)}_{name(b)}".replace(".", "_")
    #     return (d / "hbond_per_frame.csv").exists()
    # hb_pairs = [(int(g) - 4, int(g)) for g in glu_residues]
    # for a, b in hb_pairs:
    #     print(f"H-bond pair: {u.select_atoms(f'resid {a}').residues[0].resname}{a} - "
    #           f"{u.select_atoms(f'resid {b}').residues[0].resname}{b}")
    # hb_pairs = [p for p in hb_pairs if args.force_pkl_generation or not _hb_done(*p)]
    # if hb_pairs:
    #     run_hbond_pair_analysis(
    #         u                = u,
    #         results_dir      = results_dir,
    #         channel_type     = args.channel_type,
    #         residue_pairs    = hb_pairs,
    #         start_frame      = start_frame,
    #         end_frame        = end_frame,
    #         smoothing_window = 100,
    #         hbond_dist       = 3.5,
    #         hbond_angle      = 120.0,
    #     )

#     #  NEW: Add proximity analysis
#     print("\n" + "="*70)
#     print("RUNNING RESIDUE PROXIMITY ANALYSIS")
#     print("="*70)
    
#     proximity_analyzer = ResidueProximityAnalysis(
#         universe=u,
#         ion_selection="resname K+ K",
#         glu_residues=glu_residues,
#         asn_residues=asn_residues,
#         start_frame=start_frame,
#         end_frame=end_frame,
#         results_dir=results_dir,
#         channel_type=channel_type,  # NEW: pass the channel_type
#         cutoff=3.5   # 3.0 -> writes into results_dir; any other value -> results_dir/proximity_<cutoff>A/
#     )
    
#     proximity_analyzer.run_analysis()
#     proximity_analyzer.print_results()
#     proximity_analyzer.save_results()
    
#     # Generate timeline plots
#     print("\nGenerating timeline plots...")
#     proximity_analyzer.plot_individual_glu_timelines()
#     proximity_analyzer.plot_individual_asn_timelines()
#     proximity_analyzer.plot_all_residues_combined()
#     proximity_analyzer.plot_aggregate_comparison()
    
#     # Generate bar chart plots
#     print("\nGenerating bar chart plots...")
#     proximity_analyzer.plot_individual_residue_bar_chart()
#     proximity_analyzer.plot_all_residues_bar_chart()
#     proximity_analyzer.plot_aggregate_bar_chart()
#     proximity_analyzer.plot_percentage_comparison_bar_chart()

if __name__ == "__main__":
    main()
