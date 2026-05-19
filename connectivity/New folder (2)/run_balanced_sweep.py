"""
run_balanced_sweep.py
─────────────────────
Find the StimProtocol that best recovers BOTH E and I connections
within a given time budget.

Balanced scoring
────────────────
  balanced_F1 = 0.5 × E_F1 + 0.5 × I_F1

Each class gets its own threshold sweep, so rare inhibitory connections
are not crowded out by the larger excitatory class.

Duration tradeoff
─────────────────
  final_score = balanced_F1 × (1 − duration_weight × t_norm)
  t_norm = experiment_time / time_budget_s

  duration_weight = 0.0  →  maximise F1 regardless of time
  duration_weight = 0.3  →  mild efficiency pressure  [default]
  duration_weight = 1.0  →  maximise F1 per unit time

5-fold cross-validation
───────────────────────
Trials are split into 5 folds stratified by pattern.  Each fold trains
on 80% of the data and scores against ground-truth weights.  CV std
indicates robustness: low std → protocol works with fewer trials.

Workflow
────────
  1. Edit Section A (biology) and Section B (mask).
  2. Tune Section C (duration_weight is the main knob).
  3. Run — paste the printed best_protocol into run_drug_screen.py
     or run_variability.py.
  4. Inspect balanced_sweep_results.png for the Pareto frontier.
"""

import multiprocessing
import matplotlib.pyplot as plt

from htb import (
    BioParams,
    HadamardDesign, HadamardMask,
    SingleCellMask,
    RandomSubsetMask,
    Simulator,
    recommended_block_sizes,
)
from htb.balanced import BalancedConfig, BalancedOptimizer


# ── Section A: Biology ────────────────────────────────────────────────────────
bio = BioParams(

    # ── Calcium indicator ─────────────────────────────────────────────────────
    # GCaMP6f:   tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # GCaMP6s:   tau_ca_rise=0.18, tau_ca_decay=1.80, dF_F_max=3.5
    # jGCaMP8f:  tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.05,    # s          — SET WHEN KNOWN
    tau_ca_decay = 1.20,    # s          — SET WHEN KNOWN
    dF_F_max     = 2.5,     # dF/F/spike — SET WHEN KNOWN
    noise_sigma  = 0.0,    # dF/F       — SET WHEN KNOWN
    F_baseline   = 1.0,

    # ── Network ───────────────────────────────────────────────────────────────
    # frac_excit controls the E/I ratio — affects how many I connections exist.
    # A lower frac_excit (e.g. 0.70) gives more I connections to recover.
    w_excit_mean  = 0.5,    # Hz/spike   — SET WHEN KNOWN
    w_inhib_mean  = None,   # None → 1.5 × w_excit_mean
    w_std_frac    = 0.20,
    frac_excit    = 0.80,   # fraction of excitatory cells  — SET WHEN KNOWN
    conn_prob     = 0.15,   #                               — SET WHEN KNOWN
    r_spont       = 0.5,    # Hz                            — SET WHEN KNOWN
    tau_syn       = 0.25,   # s
    syn_delay_min = 0.04,   # s
    syn_delay_max = 0.18,   # s

    # ── Imaging geometry ──────────────────────────────────────────────────────
    N_px_x    = 800,        # pixels     — SET WHEN KNOWN
    N_px_y    = 160,        # pixels     — SET WHEN KNOWN
    N_cells   = 100,        #            — SET WHEN KNOWN
    camera_hz = 500.0,      # Hz         — SET WHEN KNOWN
    PSF_sigma_px = 2.5,

    # ── Opsin ─────────────────────────────────────────────────────────────────
    opsin_sensitivity_hz_per_mw = 50.0,  # SET WHEN KNOWN

    # ── Neuropil ──────────────────────────────────────────────────────────────
    neuropil_r         = 0.7,   # SET WHEN KNOWN  (0.0 to disable)
    neuropil_radius_px = 50.0,
)


# ── Section B: Mask ───────────────────────────────────────────────────────────
# Fine-scale HadamardMask is the right choice for balanced E/I recovery.
#
# recommended_block_sizes() returns (coarse, medium, fine) — we use the
# finest scale so each block contains as few cells as possible, minimising
# E/I mixing in the block-level weight matrix that balanced_ei_f1 scores.
# Fewer cells per block → W_unit_weights sign is more reliable.
#
# Rule of thumb: aim for ~2–4 cells per occupied block.
# recommended_block_sizes() targets this automatically.

scales     = recommended_block_sizes(bio)
fine_bs    = scales[-1]   # finest block size in pixels
design     = HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=fine_bs)
mask       = HadamardMask(design)

# Override fine_bs manually if needed, e.g. block_size=32 for denser FOVs:
# design = HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=32)
# mask   = HadamardMask(design)

# ── Single cell (cleanest E/I, but slow at N_cells > ~80) ─────────────────────
# mask = SingleCellMask()

# ── Random subsets (good E/I if n_patterns ≥ 4×N_cells, needs short ISI) ──────
# mask = RandomSubsetMask(n_patterns=400, density=0.5)


# ── Section C: Search config ──────────────────────────────────────────────────
cfg = BalancedConfig(

    # Total experiment time per FOV  (seconds)
    time_budget_s = 100.0,

    # ── Duration-efficiency tradeoff ──────────────────────────────────────────
    # final_score = balanced_F1 × (1 − duration_weight × t_norm)
    # t_norm = experiment_time / time_budget_s
    #
    #  0.0  →  pure quality: find the protocol with the highest F1,
    #           regardless of how long it takes.
    #  0.3  →  mild efficiency pressure.  A protocol using 50% of the
    #           budget scores ~15% lower than one at the same F1 using 10%.
    #           Good starting point.
    #  0.7  →  strong efficiency pressure.  Short, fast protocols win even
    #           if their absolute F1 is somewhat lower.
    #  1.0  →  maximum: any protocol that uses the full budget scores ≈ 0.
    #           Only useful to find the absolute minimum-time protocol.
    duration_weight = 0.30,

    # ── Cross-network evaluation ──────────────────────────────────────────────
    # Each Optuna trial runs the protocol on n_eval_seeds independently sampled
    # networks and returns mean ± std balanced F1.  The std is the key output:
    # it directly measures prep-to-prep robustness.
    #
    # eval_seeds are fixed for the whole search so all trials are comparable.
    # They must be distinct from rng_seeds (which seed Optuna's TPE sampler).
    #
    # n_eval_seeds = 3  fast, catches failures
    # n_eval_seeds = 5  recommended default
    # n_eval_seeds = 8  for final validation
    n_eval_seeds = 5,
    eval_seeds   = [100, 101, 102, 103, 104, 105, 106, 107],

    # Threshold sweep resolution for E/I F1 (20 is fast and accurate enough)
    n_thresholds = 20,

    # ── Optuna search budget ──────────────────────────────────────────────────
    n_optuna_trials    = 300,
    n_parallel_studies = 4,
    n_jobs             = 8,
)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    sim    = Simulator(bio, mask)
    opt    = BalancedOptimizer(sim)
    result = opt.run(cfg)

    # ── Results ───────────────────────────────────────────────────────────────
    print(f"\n── Balanced E/I sweep complete ────────────────────────────────")
    print(f"  Balanced F1:     {result['best_mean_f1']:.3f} "
          f"± {result['best_std_f1']:.3f}  ({cfg.n_eval_seeds} networks)")
    print(f"  E F1:            {result['best_E_f1']:.3f}  "
          f"(~{result['best_n_E']} true connections)")
    print(f"  I F1:            {result['best_I_f1']:.3f}  "
          f"(~{result['best_n_I']} true connections)")
    print(f"  Experiment time: {result['best_t_exp']:.0f}s")
    print(f"\nBest protocol (paste into run_drug_screen.py / run_variability.py):")
    p = result['best_protocol']
    print(f"  best_protocol = StimProtocol(")
    print(f"      stim_dur={p.stim_dur:.4f}, stim_min_isi={p.stim_min_isi:.4f},")
    print(f"      illumination_power_mw={p.illumination_power_mw:.4f},")
    print(f"      n_pulses={p.n_pulses}, pulse_width_frac={p.pulse_width_frac:.4f},")
    print(f"      intensity_start={p.intensity_start:.4f},")
    print(f"      intensity_end={p.intensity_end:.4f},")
    print(f"      pre_stim_quiet_s={p.pre_stim_quiet_s:.4f},")
    print(f"  )")
