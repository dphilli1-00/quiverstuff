"""
run_pipeline.py
───────────────
Two-stage pipeline: network recovery → prior-informed PSP measurement.

Stage 1 optimises a Hadamard protocol purely for F1 and recovers the
connectivity map C.  Stage 2 uses the sparsity structure of C to design
efficient targeted stimulation — only stimulating known source units
for each target, skipping all zero-weight connections.

Edit Section A (biology) and Section B (pipeline config), then run.
"""

import multiprocessing
import matplotlib.pyplot as plt
import numpy as np

from htb import (
    BioParams,
    MultiScaleHadamardMask,
    Simulator,
    PipelineConfig,
    ConnectivityPipeline,
    recommended_block_sizes,
    summarise_psps,
    plot_psps,
)


# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(

    # jGCaMP8f  — recommended for PSP recovery (fast rise time)
    # GCaMP6f:   tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # jGCaMP8f:  tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.020,   # s   — SET WHEN KNOWN
    tau_ca_decay = 0.200,   # s   — SET WHEN KNOWN
    dF_F_max     = 2.0,     #     — SET WHEN KNOWN
    noise_sigma  = 0.03,    #     — SET WHEN KNOWN
    F_baseline   = 1.0,

    w_excit_mean  = 0.5,    # Hz/spike  — SET WHEN KNOWN
    w_inhib_mean  = None,
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,   #           — SET WHEN KNOWN
    r_spont       = 1,    # Hz        — SET WHEN KNOWN
    tau_syn       = 0.25,
    syn_delay_min = 0.04,
    syn_delay_max = 0.18,

    N_px_x    = 800,        # pixels    — SET WHEN KNOWN
    N_px_y    = 160,        # pixels    — SET WHEN KNOWN
    N_cells   = 100,        #           — SET WHEN KNOWN
    camera_hz = 500.0,      # Hz        — SET WHEN KNOWN
    PSF_sigma_px = 2.5,

    opsin_sensitivity_hz_per_mw = 50.0,  # SET WHEN KNOWN

    neuropil_r         = 0.7,   # SET WHEN KNOWN
    neuropil_radius_px = 50.0,
)


# ── Section B: Pipeline config ────────────────────────────────────────────────
cfg = PipelineConfig(

    # Total experiment time across both stages
    total_time_budget_s = 600.0,    # 10 minutes

    # Fraction of budget for Stage 1 (network recovery)
    # Remainder goes to Stage 2 (PSP)
    stage1_fraction = 0.60,         # 360s Stage 1, 240s Stage 2

    # Stage 1: connectivity F1 target
    f1_target = 0.85,

    # Connections below this fraction of max|C| are treated as zero
    # and skipped in Stage 2 — adjust if too many or too few PSPs found
    min_conn_strength = 0.10,

    # Stage 2: repetitions per pattern per target group
    # More reps → better PSP SNR, more time
    psp_reps = 20,

    # Stage 2 stim duration — None → 0.5 × tau_ca_rise (auto)
    # For jGCaMP8f (tau_ca_rise=20ms): auto gives 10ms
    # For GCaMP6f  (tau_ca_rise=50ms): auto gives 25ms
    psp_stim_dur_s   = None,    # None = auto

    # Stage 2 stim power — None → same as best Stage 1 protocol
    psp_stim_power_mw = None,   # None = auto

    # Stage 2 ISI — None → 5 × tau_ca_decay (full Ca recovery between trials)
    # For jGCaMP8f (tau_ca_decay=200ms): auto gives 1.0s
    # For GCaMP6f  (tau_ca_decay=1.2s):  auto gives 6.0s
    psp_isi_s = None,           # None = auto

    # Temporal window for PSP response extraction and fitting
    psp_window_s = 1.0,

    # Stage 1 optimiser settings
    n_optuna_trials    = 25,
    n_parallel_studies = 4,
    n_jobs             = 8,
)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    # Build mask at the right spatial scale for this cell density
    scales = recommended_block_sizes(bio)
    mask   = MultiScaleHadamardMask(bio.N_px_x, bio.N_px_y,
                                     block_sizes=scales,
                                     activity_threshold=0.1)
    sim    = Simulator(bio, mask)

    pipe   = ConnectivityPipeline(sim)
    result = pipe.run(cfg, seed=42)

    # ── Connectivity ──────────────────────────────────────────────────────────
    print(f"Connectivity F1:   {result['f1']:.3f}")
    print(f"Connections found: {result['n_connections']}")

    # ── PSP results ───────────────────────────────────────────────────────────
    psps      = result['psps']
    good_psps = [p for p in psps if p.r_squared > 0.3]

    print(f"\nPSP fits (all):    {len(psps)}")
    print(f"PSP fits (R²>0.3): {len(good_psps)}")

    if psps:
        summarise_psps(psps)
        plot_psps(psps, n_top=min(6, len(good_psps) or len(psps)),
                  save_path='pipeline_psp_fits.png')

    # ── Save connectivity matrix ───────────────────────────────────────────────
    np.save('pipeline_C.npy', result['C'])
    print("\nSaved: pipeline_C.npy  pipeline_psp_fits.png")
