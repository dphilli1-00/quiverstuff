"""
run_joint.py
────────────
Single-pass joint optimisation: recover connectivity AND PSP shapes
from one 60-second experiment.

One protocol, one run, one time budget.
Traces are stored during the Hadamard sweep and used for both
connectivity reconstruction and PSP fitting — no separate Stage 2.

Edit Section A (biology) and Section B (config), then run.
"""

import multiprocessing
import matplotlib.pyplot as plt
import numpy as np

from htb import (
    BioParams,
    MultiScaleHadamardMask,
    Simulator,
    SinglePassConfig,
    SinglePassOptimizer,
    recommended_block_sizes,
    extract_temporal_responses,
    fit_psps,
    summarise_psps,
    plot_psps,
)


# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(

    # jGCaMP8f — fast rise time critical for PSP recovery within 60s
    # GCaMP6f:  tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # jGCaMP8f: tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.020,   # s  — SET WHEN KNOWN
    tau_ca_decay = 0.200,   # s  — SET WHEN KNOWN
    dF_F_max     = 2.0,
    noise_sigma  = 0.03,
    F_baseline   = 1.0,

    w_excit_mean  = 0.5,
    w_inhib_mean  = None,
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,
    r_spont       = 10,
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


# ── Section B: Optimiser config ───────────────────────────────────────────────
cfg = SinglePassConfig(

    # Target experiment time per FOV
    time_budget_s = 90.0,

    # Objective weights — equal priority for connectivity and PSP
    net_weight = 0.50,
    psp_weight = 0.50,

    # PSP SNR target — 3× noise is reliably fittable
    snr_target = 3.0,

    # Connections below this fraction of max|C| skipped in PSP eval
    min_conn_strength = 0.20,

    # ISI constraint: minimum = isi_min_factor × τ_ca_decay
    # At 2× τ_ca_decay the residual Ca is exp(-2) ≈ 14%
    # At 3× it's exp(-3) ≈ 5%  — cleaner baseline, fewer reps
    isi_min_factor = 2.0,
    isi_max_s      = 4.0,

    # PSP temporal window — how long after stim to extract
    psp_window_s = 1.0,

    # Search settings
    n_optuna_trials    = 40,
    n_parallel_studies = 4,
    n_jobs             = 8,
)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    scales = recommended_block_sizes(bio)
    # For 60s budget: double the block sizes to halve the pattern count.
    # recommended_block_sizes → 64px fine → 173 patterns → 81s per rep at
    # minimum ISI.  Double → 128px fine → ~50 patterns → ~24s per rep → 2 reps.
    scales_60s = tuple(s * 2 for s in scales)
    print(f"Scaling blocks for 60s: {scales} → {scales_60s}")
    mask   = MultiScaleHadamardMask(bio.N_px_x, bio.N_px_y,
                                     block_sizes=scales_60s,
                                     activity_threshold=0.1)
    sim    = Simulator(bio, mask)
    opt    = SinglePassOptimizer(sim)

    # ── Optimise ──────────────────────────────────────────────────────────────
    result = opt.run(cfg)

    # ── Final PSP fits on best protocol ──────────────────────────────────────
    psps      = opt.fit_best(result, seed=0)
    good_psps = [p for p in psps if p.r_squared > 0.3]

    print(f"\nPSP fits (all):    {len(psps)}")
    print(f"PSP fits (R²>0.3): {len(good_psps)}")

    if good_psps:
        summarise_psps(good_psps)
        plot_psps(good_psps, n_top=6, save_path='joint_psp_fits.png')

    # ── Save ──────────────────────────────────────────────────────────────────
    C = sim.reconstruct(
        sim.run(result['best_protocol'], seed=0,
                max_reps=result['best_n_reps']),
        n_reps=result['best_n_reps'])
    np.save('joint_C.npy', C)
    print("Saved: joint_C.npy  joint_psp_fits.png  joint_convergence.png")

    # ── Blind evaluation on new networks ─────────────────────────────────────
    print("\nRunning blind evaluation on new networks...")
    proto    = result['best_protocol']
    n_reps   = result['best_n_reps']
    seeds    = [1000, 1001, 1002, 1003, 1004]
    f1s, i_f1s, psp_counts, r2s = [], [], [], []

    for seed in seeds:
        print(f"  Seed {seed} ...", end=' ', flush=True)
        r      = sim.run(proto, seed=seed, max_reps=n_reps, store_traces=True)
        sd     = sim.compute_score(r, n_reps=n_reps)
        C_b    = sim.reconstruct(r, n_reps=n_reps)
        R_t    = extract_temporal_responses(r, bio, window_s=cfg.psp_window_s)
        psps_b = fit_psps(C_b, R_t, r, bio, proto, min_strength=0.02)
        good_b = [p for p in psps_b if p.r_squared > 0.3]
        r2_b   = float(np.mean([p.r_squared for p in good_b])) if good_b else 0.0
        f1s.append(sd['E_f1'])
        i_f1s.append(sd['I_f1'])
        psp_counts.append(len(good_b))
        r2s.append(r2_b)
        print(f"E_f1={sd['E_f1']:.3f}  I_f1={sd['I_f1']:.3f}  "
              f"wcorr={sd['weight_corr']:.3f}  "
              f"good_PSPs={len(good_b)}  mean_R²={r2_b:.3f}")

    f1s  = np.array(f1s);  i_f1s = np.array(i_f1s)
    r2s  = np.array(r2s);  cnt   = np.array(psp_counts)
    print(f"\n{'─'*60}")
    print(f"  BLIND EVAL  ({len(seeds)} networks)")
    print(f"  E F1:       mean={f1s.mean():.3f}  std={f1s.std():.3f}")
    print(f"  I F1:       mean={i_f1s.mean():.3f}  std={i_f1s.std():.3f}")
    print(f"  Good PSPs:  mean={cnt.mean():.1f}  std={cnt.std():.1f}")
    print(f"  Mean R²:    mean={r2s.mean():.3f}  std={r2s.std():.3f}")
    print(f"{'─'*60}")
