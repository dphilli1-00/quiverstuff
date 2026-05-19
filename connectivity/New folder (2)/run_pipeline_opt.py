"""
run_pipeline_opt.py
────────────────────
Two-stage pipeline: optimise Stage-1 (Hadamard connectivity) and
Stage-2 (targeted PSP) protocols jointly, then blind-evaluate.

Lessons applied
───────────────
• min_conn_strength=0.25  — cuts k̄ from ~18 to ~5, gives 15+ reps/target
• psp_stim_dur enforced ≤ τ_ca_rise in blind_eval
• psp_isi = 5 × τ_ca_decay — clean Ca baseline for each PSP trial
• Metrics: weight_corr + E_f1 + I_f1 (not binary F1)
• Blind eval reports all three metrics + PSP τ distributions
"""

import multiprocessing
import matplotlib.pyplot as plt
import numpy as np

from htb import (BioParams, MultiScaleHadamardMask, Simulator,
                  recommended_block_sizes, summarise_psps, plot_psps)
from htb.pipeline_opt import PipelineOptConfig, PipelineOptimizer


# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(
    tau_ca_rise  = 0.020,   tau_ca_decay = 0.200,
    dF_F_max     = 2.0,     noise_sigma  = 0.03,   F_baseline = 1.0,
    w_excit_mean = 0.5,     w_inhib_mean = .5,   w_std_frac = 0.20,
    frac_excit   = 0.5,    conn_prob    = 0.15,   r_spont    = 20,
    tau_syn      = 0.25,    syn_delay_min= 0.04,   syn_delay_max = 0.18,
    N_px_x = 800, N_px_y = 160, N_cells = 100,
    camera_hz = 500.0, PSF_sigma_px = 2.5,
    opsin_sensitivity_hz_per_mw = 50.0,
    neuropil_r = 0.7, neuropil_radius_px = 50.0,
)


# ── Section B: Pipeline config ────────────────────────────────────────────────
cfg = PipelineOptConfig(
    total_time_budget_s  = 90.0,

    # Weights: joint = f1_w × net_score + psp_w × psp_score
    # net_score = 0.50×weight_corr + 0.35×E_f1 + 0.15×I_f1
    f1_weight  = 0.50,
    psp_weight = 0.50,

    f1_target  = 0.85,
    snr_target = 3.0,

    # 0.25 keeps k̄ ≈ 3–6 → 15+ reps per target group → good PSP fits
    # 0.10 gives k̄ ≈ 18 → reps=3 → poor PSP quality
    min_conn_strength    = 0.25,

    time_s1_min_fraction = 0.30,
    time_s1_max_fraction = 0.80,

    n_optuna_trials    = 30,
    n_parallel_studies = 4,
    n_jobs             = 8,
)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    scales = recommended_block_sizes(bio)
    mask   = MultiScaleHadamardMask(bio.N_px_x, bio.N_px_y,
                                     block_sizes=scales,
                                     activity_threshold=0.1)
    sim  = Simulator(bio, mask)
    opt  = PipelineOptimizer(sim)

    # Phase 1: optimise
    result = opt.run(cfg)

    # Phase 2: execute best
    best = opt.execute_best(result, seed=42)

    # Results
    psps      = best['psps']
    good_psps = [p for p in psps if p.r_squared > 0.3]
    print(f"\nPSP fits: {len(psps)} total  {len(good_psps)} good (R²>0.3)")
    if psps:
        summarise_psps(psps)
        plot_psps(psps, n_top=min(6, len(good_psps) or len(psps)),
                  save_path='pipeline_opt_psp_fits.png')

    np.save('pipeline_opt_C.npy', best['C'])
    print("Saved: pipeline_opt_C.npy  pipeline_opt_psp_fits.png")

    # Blind evaluation on new networks
    blind = opt.blind_eval(
        result,
        seeds             = [1000, 1001, 1002, 1003, 1004],
        min_conn_strength = cfg.min_conn_strength,
        psp_window_s      = 1.0,
    )

    print(f"\nBlind weight_corr: {blind['wcorr_mean']:.3f}")
    print(f"Blind E F1:        {blind['e_f1_mean']:.3f} ± {blind['e_f1_std']:.3f}")
    print(f"Blind I F1:        {blind['i_f1_mean']:.3f} ± {blind['i_f1_std']:.3f}")
    print(f"Blind PSPs:        {blind['psp_count_mean']:.1f} ± "
          f"{blind['psp_count_std']:.1f}  good (R²>0.3)")
    print(f"Blind mean R²:     {blind['psp_r2_mean']:.3f}")
