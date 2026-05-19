"""
run_sweep.py
────────────
Find the best StimProtocol for your prep within a time budget.

Edit Section A (biology), Section B (mask), Section C (optimizer), then run.
All logic lives in htb/ — nothing to change here beyond those sections.

For blob+simplex: Section B runs a widefield pre-movie first to find cells,
then builds the BlobDesign automatically before the sweep starts.
"""
import multiprocessing
import matplotlib.pyplot as plt
import numpy as np
from htb import (
    BioParams, AnalysisConfig,
    HadamardDesign, HadamardMask, SingleCellMask, RandomSubsetMask,
    BlobDesign, SimplexMask,
    Simulator, StimProtocol,
    ProtocolOptimizer, OptimizeConfig,
    run_widefield_sim, extract_blobs, extract_blobs_from_image,
)

# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(

    # ── Calcium indicator ─────────────────────────────────────────────────────
    # GCaMP6f:   tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # GCaMP6s:   tau_ca_rise=0.18, tau_ca_decay=1.80, dF_F_max=3.5
    # jGCaMP8f:  tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.05,    # s          — SET WHEN KNOWN
    tau_ca_decay = 1.20,    # s          — SET WHEN KNOWN
    dF_F_max     = 2.5,     # dF/F/spike — SET WHEN KNOWN
    noise_sigma  = 0.03,    # dF/F       — SET WHEN KNOWN
    F_baseline   = 1.0,

    # ── Network ───────────────────────────────────────────────────────────────
    w_excit_mean  = 0.5,    # Hz/spike   — SET WHEN KNOWN
    w_inhib_mean  = None,   # None → 1.5 × w_excit_mean
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,   #            — SET WHEN KNOWN
    r_spont       = 0.5,    # Hz         — SET WHEN KNOWN
    tau_syn       = 0.25,   # s
    syn_delay_min = 0.04,   # s
    syn_delay_max = 0.18,   # s

    # ── Imaging geometry ──────────────────────────────────────────────────────
    N_px_x    = 800,        # pixels     — SET WHEN KNOWN
    N_px_y    = 160,        # pixels     — SET WHEN KNOWN
    N_cells   = 100,        #            — SET WHEN KNOWN
    camera_hz = 500.0,      # Hz         — SET WHEN KNOWN
    PSF_sigma_px = 2.5,     # pixels

    # ── Opsin ─────────────────────────────────────────────────────────────────
    # ChR2 low: ~20–50   ChR2 high: ~50–150   CoChR/ChRmine: ~100–300 Hz/mW/mm²
    opsin_sensitivity_hz_per_mw = 50.0,  # SET WHEN KNOWN

    # ── Neuropil ──────────────────────────────────────────────────────────────
    neuropil_r         = 0.7,    # SET WHEN KNOWN  (0.0 to disable)
    neuropil_radius_px = 50.0,
)

# ── Section B: Mask ───────────────────────────────────────────────────────────
# Uncomment exactly one block.

# ── Option 1: Hadamard blocks ─────────────────────────────────────────────────
#design = HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=64)
#mask   = HadamardMask(design)

# ── Option 2: Single cell ─────────────────────────────────────────────────────
#mask = SingleCellMask()

# ── Option 3: Random subsets ──────────────────────────────────────────────────
mask = RandomSubsetMask(n_patterns=400, density=0.5)

# ── Option 4: Blob simplex  ───────────────────────────────────────────────────
# Runs a widefield pre-movie to find cells, then builds BlobDesign automatically.
# Two sub-options — simulation (testing) or real data:

# ── 4a: Load blobs from a saved pre-movie (run run_premovie.py first) ─────────
#data        = np.load('blobs.npz')
#blob_design = BlobDesign(blob_cx=data['cx'], blob_cy=data['cy'],
#                         blob_radii=data['radii'])
#mask = SimplexMask(blob_design, density=0.5)

# ── 4b: Run the pre-movie inline (simulation — useful for testing) ────────────
#_wide_proto = StimProtocol(
#    stim_dur=0.5, stim_min_isi=3.0, illumination_power_mw=5.0,
#    n_pulses=1, pulse_width_frac=1.0,
#)
#_premovie   = run_widefield_sim(bio, _wide_proto, seed=0, n_reps=10)
#_blobs      = extract_blobs(_premovie.cx, _premovie.cy, _premovie.peak_response,
#                            min_response=0.05, blob_radius_px=20.0)
#_blobs.summary()
#mask = SimplexMask(_blobs.to_blob_design(), density=0.5)

# ── 4c: Run the pre-movie inline (real data) ──────────────────────────────────
#import tifffile
#_dff_movie    = tifffile.imread('premovie_dff.tif')   # (n_rows, n_cols, n_frames)
#_stim_onsets  = np.load('stim_onsets.npy')            # (n_trials,) seconds
#_blobs        = extract_blobs_from_image(
#                    _dff_movie, _stim_onsets,
#                    camera_hz=bio.camera_hz,
#                    stim_dur_s=0.5,
#                    blob_radius_px=20.0,
#                    min_response=0.05,
#)
#_blobs.summary()
#mask = SimplexMask(_blobs.to_blob_design(), density=0.5)

# ── Section C: Optimizer config ───────────────────────────────────────────────
cfg = OptimizeConfig(
    time_budget_s      = 300,
    F1_target          = 0.90,
    n_optuna_trials    = 25,
    n_parallel_studies = 4,
    n_jobs             = 8,
)

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')
    sim       = Simulator(bio, mask)
    print(sim)
    optimizer = ProtocolOptimizer(sim)
    result    = optimizer.run(cfg)
    print(f"\nBest F1:       {result['best_f1']:.3f}")
    print(f"Best protocol: {result['best_protocol'].describe()}")
