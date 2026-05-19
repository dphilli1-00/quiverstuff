"""
run_comparison.py
─────────────────
Run all four mask strategies head-to-head and produce a comparison report.

Masks compared
──────────────
  1. HadamardMask     — spatial blocks + matched filter
  2. SingleCellMask   — one cell per pattern, direct readout
  3. RandomSubsetMask — random binary patterns + least-squares
  4. SimplexMask      — blob-level simplex subsets + least-squares
                        (runs widefield pre-movie inline to find blobs)

Output
──────
  comparison_report.png   — multi-panel figure: waveforms + F1 bar + convergence
  comparison_results.json — all numbers

Edit Section A (biology) and Section B (per-mask settings), then run.
The optimizer config in Section C applies to all masks equally.
"""

import json
import multiprocessing
import time

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from htb import (
    BioParams,
    HadamardDesign, HadamardMask,
    SingleCellMask,
    RandomSubsetMask,
    BlobDesign, SimplexMask,
    Simulator, StimProtocol,
    ProtocolOptimizer, OptimizeConfig,
    run_widefield_sim, extract_blobs,
)

DARK = '#121215'
PAL  = ['#5599ff', '#ff6b6b', '#51cf66', '#ffd43b']   # one colour per mask


# ══════════════════════════════════════════════════════════════════════════════
# Section A: Biology
# ══════════════════════════════════════════════════════════════════════════════

bio = BioParams(

    # Calcium indicator
    # GCaMP6f:   tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # GCaMP6s:   tau_ca_rise=0.18, tau_ca_decay=1.80, dF_F_max=3.5
    # jGCaMP8f:  tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.05,
    tau_ca_decay = 1.20,
    dF_F_max     = 2.5,
    noise_sigma  = 0.03,
    F_baseline   = 1.0,

    # Network
    w_excit_mean  = 0.5,
    w_inhib_mean  = None,
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,
    r_spont       = 0.5,
    tau_syn       = 0.25,
    syn_delay_min = 0.04,
    syn_delay_max = 0.18,

    # Imaging geometry
    N_px_x    = 800,
    N_px_y    = 160,
    N_cells   = 100,
    camera_hz = 500.0,
    PSF_sigma_px = 2.5,

    # Opsin
    opsin_sensitivity_hz_per_mw = 50.0,

    # Neuropil
    neuropil_r         = 0.7,
    neuropil_radius_px = 50.0,
)


# ══════════════════════════════════════════════════════════════════════════════
# Section B: Per-mask settings
# ══════════════════════════════════════════════════════════════════════════════

# ── Mask 1: Hadamard ──────────────────────────────────────────────────────────
HADAMARD_BLOCK_SIZE = 64   # pixels — DMD block size

# ── Mask 2: SingleCell ────────────────────────────────────────────────────────
# No settings — one pattern per cell

# ── Mask 3: RandomSubset ──────────────────────────────────────────────────────
RANDOM_N_PATTERNS = 400    # total patterns; rule of thumb ≥ 4 × N_cells
RANDOM_DENSITY    = 0.5    # fraction of cells ON per pattern

# ── Mask 4: Simplex (blob) ────────────────────────────────────────────────────
# Widefield pre-movie to detect blobs
SIMPLEX_PREMOVIE_PROTOCOL = StimProtocol(
    stim_dur              = 0.50,
    stim_min_isi          = 3.00,
    illumination_power_mw = 5.0,
    n_pulses              = 1,
    pulse_width_frac      = 1.0,
)
SIMPLEX_PREMOVIE_REPS  = 10      # widefield flashes
SIMPLEX_PREMOVIE_SEED  = 0
SIMPLEX_MIN_RESPONSE   = 0.05    # dF/F threshold (fraction of max in simulation)
SIMPLEX_BLOB_RADIUS_PX = 20.0    # pixels
SIMPLEX_DENSITY        = 0.5     # fraction of blobs ON per pattern
SIMPLEX_DESIGN_SEED    = 0


# ══════════════════════════════════════════════════════════════════════════════
# Section C: Optimizer config (applies to all masks equally)
# ══════════════════════════════════════════════════════════════════════════════

cfg = OptimizeConfig(
    time_budget_s      = 300,
    F1_target          = 0.90,
    n_optuna_trials    = 25,
    n_parallel_studies = 4,
    n_jobs             = 8,
)


# ══════════════════════════════════════════════════════════════════════════════
# Build masks
# ══════════════════════════════════════════════════════════════════════════════

def build_masks(bio):
    masks = {}

    masks['Hadamard'] = HadamardMask(
        HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=HADAMARD_BLOCK_SIZE))

    masks['SingleCell'] = SingleCellMask()

    masks['RandomSubset'] = RandomSubsetMask(
        n_patterns=RANDOM_N_PATTERNS, density=RANDOM_DENSITY)

    print("Running widefield pre-movie for SimplexMask...")
    premovie = run_widefield_sim(bio, SIMPLEX_PREMOVIE_PROTOCOL,
                                 seed=SIMPLEX_PREMOVIE_SEED,
                                 n_reps=SIMPLEX_PREMOVIE_REPS)
    blobs = extract_blobs(premovie.cx, premovie.cy, premovie.peak_response,
                          min_response=SIMPLEX_MIN_RESPONSE,
                          blob_radius_px=SIMPLEX_BLOB_RADIUS_PX)
    blobs.summary()
    masks['Simplex'] = SimplexMask(blobs.to_blob_design(),
                                   density=SIMPLEX_DENSITY,
                                   design_seed=SIMPLEX_DESIGN_SEED)

    return masks


# ══════════════════════════════════════════════════════════════════════════════
# Reporting
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(results):
    print(f"\n{'═'*65}")
    print(f"  COMPARISON SUMMARY")
    print(f"{'═'*65}")
    print(f"  {'Mask':<14}  {'F1':>6}  {'dur':>6}  {'isi':>6}  "
          f"{'pwr':>6}  {'n_p':>4}  {'wall':>7}")
    print(f"  {'─'*63}")
    for name, r in results.items():
        p = r['protocol']
        print(f"  {name:<14}  {r['f1']:>6.3f}  {p.stim_dur:>5.2f}s  "
              f"{p.stim_min_isi:>5.2f}s  {p.illumination_power_mw:>5.1f}mW  "
              f"{r['n_patterns']:>4}  {r['wall_s']:>6.0f}s")
    print(f"{'═'*65}\n")


def plot_report(results, bio, cfg, save_path='comparison_report.png'):
    names  = list(results.keys())
    n      = len(names)
    f1s    = [results[k]['f1']       for k in names]
    walls  = [results[k]['wall_s']   for k in names]
    trials = [results[k]['all_trials'] for k in names]

    fig = plt.figure(figsize=(18, 14), facecolor=DARK)
    fig.suptitle(
        f"Mask Comparison  |  budget={cfg.time_budget_s}s  "
        f"N_cells={bio.N_cells}  conn_prob={bio.conn_prob}",
        color='white', fontsize=11, y=0.98)

    gs = gridspec.GridSpec(3, n, figure=fig, hspace=0.55, wspace=0.35,
                           top=0.93, bottom=0.06)

    # ── Row 0: best waveform per mask ─────────────────────────────────────────
    for ci, name in enumerate(names):
        ax  = fig.add_subplot(gs[0, ci]); ax.set_facecolor(DARK)
        p   = results[name]['protocol']
        dt  = bio.dt
        wv  = p.build_vector(dt) * p.illumination_power_mw
        t   = np.arange(len(wv)) * dt * 1000
        c   = PAL[ci]
        ax.fill_between(t, wv, alpha=0.35, color=c)
        ax.plot(t, wv, color=c, lw=1.5)
        ax.axvline(0, color='#aaa', lw=0.8, ls=':')
        ax.axvline(p.stim_dur * 1000, color='#ff6b6b', lw=0.8, ls='--')
        # Late window shading
        from htb import AnalysisConfig
        an  = AnalysisConfig.from_bio(bio)
        stim_ms = p.stim_dur * 1000
        ls  = max(an.late_start_s * 1000, stim_ms + an.late_post_buf_s * 1000)
        le  = max(ls + an.late_min_width_s * 1000, an.late_end_s * 1000)
        ax.axvspan(ls, le, alpha=0.15, color='#51cf66')
        ax.set_title(
            f"{name}\nF1={results[name]['f1']:.3f}  "
            f"{p.stim_dur:.2f}s  {p.illumination_power_mw:.1f}mW",
            color=c, fontsize=8)
        ax.set_xlabel('Time (ms)', color='white', fontsize=7)
        ax.set_ylabel('Power (mW/mm²)', color='white', fontsize=7)
        ax.tick_params(colors='white', labelsize=6)
        for sp in ax.spines.values(): sp.set_color('#444')

    # ── Row 1 left: F1 bar chart ───────────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[1, :2]); ax_bar.set_facecolor(DARK)
    bars = ax_bar.bar(names, f1s, color=PAL[:n], alpha=0.8, width=0.5)
    for bar, f1 in zip(bars, f1s):
        ax_bar.text(bar.get_x() + bar.get_width()/2, f1 + 0.01,
                    f'{f1:.3f}', ha='center', va='bottom',
                    color='white', fontsize=9, fontweight='bold')
    ax_bar.axhline(cfg.F1_target, color='white', lw=1, ls='--', alpha=0.6,
                   label=f'target={cfg.F1_target}')
    ax_bar.axhline(0.8, color='#ffaa22', lw=1, ls=':', alpha=0.5, label='F1=0.8')
    ax_bar.set_ylim(0, 1.08)
    ax_bar.set_ylabel('Best F1', color='white')
    ax_bar.set_title('F1 by mask strategy', color='white', fontsize=9)
    ax_bar.tick_params(colors='white')
    ax_bar.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.4)
    for sp in ax_bar.spines.values(): sp.set_color('#444')

    # ── Row 1 right: wall-time bar ────────────────────────────────────────────
    ax_time = fig.add_subplot(gs[1, 2:]); ax_time.set_facecolor(DARK)
    ax_time.bar(names, walls, color=PAL[:n], alpha=0.8, width=0.5)
    for i, (name, w) in enumerate(zip(names, walls)):
        ax_time.text(i, w + 1, f'{w:.0f}s', ha='center', va='bottom',
                     color='white', fontsize=9)
    ax_time.set_ylabel('Search time (s)', color='white')
    ax_time.set_title('Optimizer wall time', color='white', fontsize=9)
    ax_time.tick_params(colors='white')
    for sp in ax_time.spines.values(): sp.set_color('#444')

    # ── Row 2: convergence curves ──────────────────────────────────────────────
    for ci, name in enumerate(names):
        ax  = fig.add_subplot(gs[2, ci]); ax.set_facecolor(DARK)
        c   = PAL[ci]
        ts  = trials[ci]
        if ts:
            f1_seq = [1 - t.value for t in ts if t.value is not None]
            ax.scatter(range(1, len(f1_seq)+1), f1_seq,
                       s=8, alpha=0.3, color=c)
            ax.plot(range(1, len(f1_seq)+1), np.maximum.accumulate(f1_seq),
                    color=c, lw=2, label='best so far')
        ax.axhline(cfg.F1_target, color='white', lw=0.8, ls='--', alpha=0.6)
        ax.axhline(0.8, color='#ffaa22', lw=0.8, ls=':', alpha=0.5)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Trial', color='white', fontsize=7)
        ax.set_ylabel('F1', color='white', fontsize=7)
        ax.set_title(f'{name} convergence', color=c, fontsize=8)
        ax.tick_params(colors='white', labelsize=6)
        for sp in ax.spines.values(): sp.set_color('#444')

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.show()
    print(f"Saved {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    multiprocessing.freeze_support()
    plt.close('all')

    masks   = build_masks(bio)
    results = {}

    for name, mask in masks.items():
        print(f"\n{'═'*65}")
        print(f"  MASK: {name}")
        print(f"{'═'*65}")
        sim = Simulator(bio, mask)
        print(sim)

        t0     = time.time()
        out    = ProtocolOptimizer(sim).run(cfg)
        wall_s = time.time() - t0

        # Flatten all trials across parallel studies for convergence plot
        all_trials = sorted(
            [t for s in out['studies'] if s
             for t in s.trials if t.value is not None],
            key=lambda t: t.number)

        results[name] = dict(
            f1          = out['best_f1'],
            protocol    = out['best_protocol'],
            wall_s      = wall_s,
            all_trials  = all_trials,
            n_patterns  = sim.run(out['best_protocol'], seed=7, max_reps=1).N_patterns,
        )

    print_summary(results)
    plot_report(results, bio, cfg, save_path='comparison_report.png')

    # Save JSON (protocol as dict, trials omitted — too large)
    with open('comparison_results.json', 'w') as f:
        json.dump({
            name: dict(
                f1         = r['f1'],
                wall_s     = r['wall_s'],
                n_patterns = r['n_patterns'],
                protocol   = dict(
                    stim_dur              = r['protocol'].stim_dur,
                    stim_min_isi          = r['protocol'].stim_min_isi,
                    illumination_power_mw = r['protocol'].illumination_power_mw,
                    n_pulses              = r['protocol'].n_pulses,
                    pulse_width_frac      = r['protocol'].pulse_width_frac,
                    intensity_start       = r['protocol'].intensity_start,
                    intensity_end         = r['protocol'].intensity_end,
                    pre_stim_quiet_s      = r['protocol'].pre_stim_quiet_s,
                ),
            )
            for name, r in results.items()
        }, f, indent=2)
    print("Saved comparison_results.json")
