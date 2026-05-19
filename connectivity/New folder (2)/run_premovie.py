"""
run_premovie.py
───────────────
Step 1 of the blob-simplex pipeline: widefield pre-movie → blob extraction.

Run this BEFORE run_sweep_simplex.py to find your cells.

Workflow
────────
  A. Simulation (for testing without hardware):
       → run_widefield_sim()  produces per-cell responses from the physics model
       → extract_blobs()      clusters responding cells into blobs
       → BlobSet.to_blob_design()

  B. Real data (from your imaging system):
       → load your dF/F movie and stim onset times
       → extract_blobs_from_image()  finds responding pixels, fits blobs
       → BlobSet.to_blob_design()

  Both paths produce a BlobDesign you save to disk and load in run_sweep_simplex.py.
"""

import multiprocessing
import matplotlib.pyplot as plt
import numpy as np

from htb import (
    BioParams,
    BlobDesign, BlobSet,
    StimProtocol,
    PreMovieResult,
    run_widefield_sim,
    extract_blobs,
    extract_blobs_from_image,
)


# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(
    tau_ca_rise  = 0.05,
    tau_ca_decay = 1.20,
    dF_F_max     = 2.5,
    noise_sigma  = 0.03,
    F_baseline   = 1.0,

    w_excit_mean  = 0.5,
    w_inhib_mean  = None,
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,
    r_spont       = 0.5,
    tau_syn       = 0.25,
    syn_delay_min = 0.04,
    syn_delay_max = 0.18,

    N_px_x    = 800,
    N_px_y    = 160,
    N_cells   = 100,
    camera_hz = 500.0,
    PSF_sigma_px = 2.5,

    opsin_sensitivity_hz_per_mw = 50.0,

    neuropil_r         = 0.7,
    neuropil_radius_px = 50.0,
)


# ── Section B: Widefield protocol ─────────────────────────────────────────────
# Short flashes — enough to identify responding cells, not a full connectivity
# run.  A few reps is enough; you just need a clean mean response image.
widefield_protocol = StimProtocol(
    stim_dur              = 0.50,   # s  — long enough to see Ca transient
    stim_min_isi          = 3.00,   # s  — allow full Ca decay between flashes
    illumination_power_mw = 5.0,    # mW/mm² — higher power than connectivity run
                                    #           to get clean signal from all cells
    n_pulses              = 1,      # single pulse — simplest widefield flash
    pulse_width_frac      = 1.0,
    intensity_start       = 1.0,
    intensity_end         = 1.0,
    pre_stim_quiet_s      = 0.0,
)

# Number of widefield flashes
N_REPS = 10        # more reps = cleaner mean response image


# ── Section C: Blob extraction settings ──────────────────────────────────────
# min_response : dF/F threshold — cells/pixels below this are not blobs.
#   Too low  → noise peaks become blobs.
#   Too high → dim or weakly-expressing cells are missed.
#   Start at 0.05; lower if you're missing cells you can see visually.
MIN_RESPONSE    = 0.05    # dF/F

# blob_radius_px : radius of each detected blob in pixels.
#   Should match your typical soma diameter.
#   ~10–25 px for standard 2-photon with typical magnification.
BLOB_RADIUS_PX  = 20.0   # pixels

# merge_dist_px : cells closer than this share a blob (simulation path).
#   Set to ~soma diameter.  None → same as blob_radius_px.
MERGE_DIST_PX   = None   # pixels  (None = blob_radius_px)

# Output file — BlobDesign saved here; load in run_sweep_simplex.py
BLOBS_OUT = 'blobs.npz'


# ── Section D: Data source — choose A (simulation) or B (real data) ──────────
# ── Option A: Simulation ──────────────────────────────────────────────────────
# Runs the full physics model with widefield illumination.
# Use this for testing the pipeline before you have real data.
USE_SIMULATION = True          # set False to use real data (Option B)
SIM_SEED       = 42            # network seed for the pre-movie simulation

# ── Option B: Real imaging data ───────────────────────────────────────────────
# Load your dF/F movie and stim onset times from your acquisition system.
# Uncomment and fill in when you have real data.
#
# import tifffile
# dff_movie     = tifffile.imread('premovie_dff.tif')   # (n_rows, n_cols, n_frames)
# stim_onsets_s = np.load('stim_onsets.npy')            # (n_trials,) in seconds
#
# LATE_START_S  = 0.05   # s after stim onset — start of response window
# LATE_END_S    = 0.80   # s after stim onset — end of response window


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    if USE_SIMULATION:
        # ── Simulation path ───────────────────────────────────────────────────
        print("Running widefield pre-movie simulation...")
        print(f"  {N_REPS} reps × {widefield_protocol.stim_dur}s stim "
              f"@ {widefield_protocol.illumination_power_mw}mW/mm²")

        result = run_widefield_sim(bio, widefield_protocol,
                                   seed=SIM_SEED, n_reps=N_REPS)

        print(f"  {bio.N_cells} cells simulated")
        print(f"  Peak response: min={result.peak_response.min():.3f}  "
              f"mean={result.peak_response.mean():.3f}  "
              f"max={result.peak_response.max():.3f}")

        blobs = extract_blobs(
            result.cx, result.cy, result.peak_response,
            min_response   = MIN_RESPONSE,
            blob_radius_px = BLOB_RADIUS_PX,
            merge_dist_px  = MERGE_DIST_PX,
        )

    else:
        # ── Real data path ────────────────────────────────────────────────────
        print("Processing real widefield pre-movie...")
        blobs = extract_blobs_from_image(
            dff_movie      = dff_movie,
            stim_onsets_s  = stim_onsets_s,
            camera_hz      = bio.camera_hz,
            stim_dur_s     = widefield_protocol.stim_dur,
            blob_radius_px = BLOB_RADIUS_PX,
            min_response   = MIN_RESPONSE,
            late_start_s   = LATE_START_S,
            late_end_s     = LATE_END_S,
        )

    # ── Report + plot ─────────────────────────────────────────────────────────
    print()
    blobs.summary()
    blobs.plot(bio=bio, save_path='premovie_blobs.png')

    # ── Save for run_sweep_simplex.py ─────────────────────────────────────────
    np.savez(BLOBS_OUT,
             cx     = blobs.blob_cx,
             cy     = blobs.blob_cy,
             radii  = blobs.blob_radii,
             amp    = blobs.blob_amplitude)
    print(f"\nSaved blob positions to '{BLOBS_OUT}'")
    print(f"  → load in run_sweep_simplex.py Section B:")
    print(f"       data       = np.load('{BLOBS_OUT}')")
    print(f"       blob_cx    = data['cx']")
    print(f"       blob_cy    = data['cy']")
    print(f"       blob_radii = data['radii']")
