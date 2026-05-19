"""
hadamard_sweep.py

Python port of hadamard_sweep3.m
Vectorized NumPy simulation + joblib parallelism + optuna Bayesian optimization.

Goal: find the best F1 achievable within a fixed time budget (default 5 min),
      searching over stimulation waveform shape, timing, and illumination power.

Usage:
    python hadamard_sweep.py

Requirements:
    pip install numpy scipy optuna joblib matplotlib
"""

import numpy as np
from scipy.special import erf
from scipy.linalg import hadamard, pinv
import optuna
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import warnings
import time
import json
from dataclasses import dataclass, field, asdict
from typing import Optional
import multiprocessing

# Numba JIT for the simulation inner loop — ~20x speedup over pure NumPy
# Falls back gracefully if numba not installed
try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("WARNING: numba not installed. Simulation will be slow.")
    print("Install with: pip install numba")

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
# SECTION A — BIOLOGICAL PARAMETERS  (set when known, placeholders OK)
# ══════════════════════════════════════════════════════════════════════════════

# ── Calcium indicator ─────────────────────────────────────────────────────────
# GCaMP6f:  tau_rise=0.05  tau_decay=0.40  dF_F_max=3.0
# GCaMP6s:  tau_rise=0.18  tau_decay=1.80  dF_F_max=3.5
# jGCaMP8f: tau_rise=0.02  tau_decay=0.10  dF_F_max=2.0
BIO = dict(
    tau_ca_rise  = 0.05,    # s          — SET WHEN KNOWN
    tau_ca_decay = 1.20,    # s          — SET WHEN KNOWN
    dF_F_max     = 2.5,     # peak dF/F  — SET WHEN KNOWN
    noise_sigma  = 0.03,    # read noise — SET WHEN KNOWN
    F_baseline   = 1.0,

    # Network — w_excit: Hz drive added per presynaptic spike
    # Cortex in vivo (weak): 0.05-0.20,  strong/in vitro: 0.5-2.0
    w_excit_mean  = 0.5,    # Hz/spike — SET WHEN KNOWN
    w_inhib_mean  = None,   # None = 1.5 * w_excit_mean
    w_std_frac    = 0.20,
    frac_excit    = 0.80,
    conn_prob     = 0.15,
    r_spont       = 0.5,    # Hz spontaneous rate — SET WHEN KNOWN
    tau_syn       = 0.25,
    syn_delay_min = 0.04,
    syn_delay_max = 0.18,

    # Imaging
    PSF_sigma_px  = 2.5,
    N_px_x        = 800,    # FOV px — SET WHEN KNOWN
    N_px_y        = 160,     # FOV px — SET WHEN KNOWN
    N_cells       = 150,    # cells in FOV — SET WHEN KNOWN
    camera_hz     = 500,    # frame rate — SET WHEN KNOWN

    # ── Opsin calibration ─────────────────────────────────────────────────────
    # Converts illumination_power (mW/mm²) → neural drive (Hz).
    # opsin_sensitivity = peak firing rate at 1 mW/mm² full illumination.
    #
    
    
    # Typical values (patch clamp + calcium imaging literature):
    #   ChR2 (H134R), low expression:   ~20-50  Hz per mW/mm²
    #   ChR2 (H134R), high expression:  ~50-150 Hz per mW/mm²
    #   CoChR / ChRmine:                ~100-300 Hz per mW/mm²
    #   soma-targeted (soCoChR):        ~200-500 Hz per mW/mm²
    #
    # SET THIS from your own prep: measure spike rate vs power in a patched cell,
    # or estimate from calcium trace amplitude at known power.
    # Until calibrated, the optimizer still works — results just won't map to
    # real hardware power units.
    opsin_sensitivity_hz_per_mw = 50.0,   # Hz per mW/mm² — SET WHEN KNOWN
)
BIO['dt'] = 1.0 / BIO['camera_hz']
if BIO['w_inhib_mean'] is None:
    BIO['w_inhib_mean'] = 1.5 * BIO['w_excit_mean']

# ══════════════════════════════════════════════════════════════════════════════
# SECTION B — OPTIMIZATION PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════

EXPT = dict(
    time_budget_s       = 30,      # experiment time budget in seconds
    F1_target           = 0.90,
    rng_seeds           = [7, 42, 123, 17, 99, 256, 13, 77],
    n_seeds_per_eval    = 1,
    n_optuna_trials     = 25,       # per parallel study (4 studies × 25 = 100 total)
    n_parallel_studies  = 4,
    n_jobs              = 8,
)

# Fixed 64px block size for 100-cell FOV
H_FIXED = dict(
    block_size = 64,
    D_max_px   = 40,
    shift_seed = 42,
)

# Analysis windows
# Early window: PRE-STIM baseline measured BEFORE stim onset.
#   Negative values = before stim onset. e.g. -0.15s to -0.02s before onset.
#   This captures resting fluorescence uncontaminated by any light drive.
# Late window: POST-STIM synaptic response measured AFTER stim ends.
#   n_late_start_s is a minimum offset from stim onset — clamped to >= stim_dur in extraction.
CFG = dict(
    n_early_start_s  = -0.15,   # s before stim onset (negative = before stim)
    n_early_end_s    = -0.02,   # s before stim onset
    n_late_start_s   = BIO['tau_ca_rise'] * 3,            # s after stim onset — minimum; clamped to >= stim_dur
    n_late_end_s     = min(BIO['tau_ca_decay'] * 0.8, 1.5),
    n_late_post_stim = 0.05,    # s buffer after stim ends before late window opens
)

# ── Unified stimulation design space ─────────────────────────────────────────
# All waveform shapes are generated from a single parameter set.
# This lets optuna explore the full space continuously rather than
# switching between named types.
#
# The waveform structure:
#
#  |<-- pre_quiet -->|<-------- n_pulses pulses -------->|<-- post_quiet -->|
#  |                 |___|   |___|   |___|   |___|        |                  |
#  |<----------------------- stim_dur ---------------------------------------->|
#
#  Each pulse has:
#    - width = pulse_width_s
#    - period = (stim_dur - pre_quiet - post_quiet) / n_pulses
#    - amplitude = linear ramp from intensity_start to intensity_end
#
#  Special cases naturally covered:
#    constant:    n_pulses=1, pulse_width=full active window, start=end=1
#    ramp up:     n_pulses=many, intensity_start=0, intensity_end=1
#    ramp down:   n_pulses=many, intensity_start=1, intensity_end=0
#    pulse train: n_pulses=N, intensity_start=intensity_end=1
#    ramp+pulse:  n_pulses=N, intensity_start=0, intensity_end=1

BOUNDS = dict(
    # Timing
    stim_dur          = (0.05,  2.0),    # s — total trial stimulus window
    stim_min_isi      = (0.3,   8.0),    # s — inter-trial interval (start-to-start)
    pre_stim_quiet_s  = (0.0,   0.3),    # s — silence before first pulse (reduces onset artifact)

    # Pulse structure
    n_pulses          = (1,     30),     # integer — pulses per stim window
    pulse_width_frac  = (0.05,  0.8),    # fraction of pulse period that is ON

    # Intensity envelope
    intensity_start   = (0.0,   1.0),    # amplitude of first pulse (fraction of peak)
    intensity_end     = (0.0,   1.0),    # amplitude of last pulse (fraction of peak)

    # Illumination power — mW/mm² at the sample
    illumination_power_mw = (0.1, 10.0),  # mW/mm² — adjust to your hardware range
)

# ── Budget validation and auto-clamp ─────────────────────────────────────────
# Must be after BOUNDS is defined
_min_budget = int(31 * (BOUNDS['stim_dur'][0] + BOUNDS['stim_min_isi'][0])) + 1
assert EXPT['time_budget_s'] >= _min_budget, \
    (f"time_budget_s={EXPT['time_budget_s']}s is too small to fit even 1 rep. "
     f"Minimum is {_min_budget}s given current BOUNDS "
     f"(stim_dur_min={BOUNDS['stim_dur'][0]}s + isi_min={BOUNDS['stim_min_isi'][0]}s).")

# Auto-clamp ISI upper bound so optuna doesn't waste trials on protocols
# that can't fit in the budget
_max_trial_dur = EXPT['time_budget_s'] / 31
_max_isi = max(BOUNDS['stim_min_isi'][0], _max_trial_dur - BOUNDS['stim_dur'][0])
if _max_isi < BOUNDS['stim_min_isi'][1]:
    BOUNDS['stim_min_isi'] = (BOUNDS['stim_min_isi'][0], _max_isi)
    print(f"Note: ISI upper bound auto-clamped to {_max_isi:.2f}s "
          f"to match {EXPT['time_budget_s']}s budget")

# Enforce ISI min so:
#  1. Trials don't overlap: isi > stim_dur + margin
#  2. Late window fits: stim_dur + post_buf + 200ms measurement < isi
#  3. Pre-stim baseline fits: abs(n_early_start_s) before next onset
_pre_stim_margin = abs(CFG['n_early_start_s']) + 0.05
_min_isi_late    = BOUNDS['stim_dur'][0] + CFG['n_late_post_stim'] + 0.20 + _pre_stim_margin
_isi_min_safe    = _min_isi_late
if BOUNDS['stim_min_isi'][0] < _isi_min_safe:
    BOUNDS['stim_min_isi'] = (_isi_min_safe, max(BOUNDS['stim_min_isi'][1], _isi_min_safe))
    print(f"Note: ISI lower bound set to {_isi_min_safe:.2f}s "
          f"to ensure pre-stim baseline and late window fit")


# ══════════════════════════════════════════════════════════════════════════════
# WAVEFORM GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def make_stim_waveform(waveform: dict, stim_dur: float, dt: float) -> np.ndarray:
    """
    Build a waveform vector from the unified parameter set.

    Parameters (all in waveform dict):
        n_pulses          : int   — number of pulses in the active window
        pulse_width_frac  : float — fraction of pulse period that is ON (0-1)
        intensity_start   : float — amplitude of first pulse (0-1)
        intensity_end     : float — amplitude of last pulse (0-1)
        pre_stim_quiet_s  : float — silence before first pulse (s)
        post_stim_quiet_s : float — silence after last pulse (s)

    The active window = stim_dur - pre_quiet - post_quiet.
    Pulse period = active_window / n_pulses.
    Pulse ON duration = pulse_period * pulse_width_frac.

    Energy-normalized so illumination_power is comparable across shapes.
    """
    n   = max(1, round(stim_dur / dt))
    vec = np.zeros(n, dtype=np.float64)

    pre_q  = float(waveform.get('pre_stim_quiet_s',  0.0))
    post_q = float(waveform.get('post_stim_quiet_s', 0.0))
    n_puls = int(waveform.get('n_pulses', 1))
    pw_frac = float(waveform.get('pulse_width_frac', 0.5))
    i_start = float(waveform.get('intensity_start', 1.0))
    i_end   = float(waveform.get('intensity_end',   1.0))

    # Active window bounds in seconds
    active_start = pre_q
    active_end   = max(active_start + dt, stim_dur - post_q)
    active_dur   = active_end - active_start

    if active_dur <= 0 or n_puls < 1:
        return vec.astype(np.float32)

    pulse_period = active_dur / n_puls
    pulse_width  = pulse_period * min(pw_frac, 0.95)

    # Intensity envelope: linear ramp from i_start to i_end across pulses
    if n_puls == 1:
        amplitudes = np.array([0.5 * (i_start + i_end)])
    else:
        amplitudes = np.linspace(i_start, i_end, n_puls)

    # Build pulse train in active window
    for pi in range(n_puls):
        pulse_on  = active_start + pi * pulse_period
        pulse_off = pulse_on + pulse_width
        i0 = int(round(pulse_on  / dt))
        i1 = int(round(pulse_off / dt))
        i0 = max(0, min(i0, n))
        i1 = max(0, min(i1, n))
        if i1 > i0:
            vec[i0:i1] = amplitudes[pi]

    # Energy-normalize so illumination_power is comparable across shapes.
    # IMPORTANT: only scale DOWN to unit energy, never amplify.
    # A 2ms pulse must not be amplified to match the energy of a 1s pulse —
    # that would produce physically impossible peak drive levels (50,000 Hz).
    # Instead: normalize to unit energy only if the waveform is already ≤1.0 peak.
    # If peak > 1.0 after normalization, clamp back to peak=1.0.
    energy = vec.sum() * dt
    if energy > 1e-9:
        vec_norm = vec / energy
        peak     = vec_norm.max()
        if peak > 1.0:
            # Pulse is too short to carry unit energy at peak≤1 — clamp peak
            # This means short pulses deliver less total energy than long ones,
            # which is physically correct (hardware has a max power limit)
            vec = vec / vec.max()   # normalize to peak=1.0, not unit energy
        else:
            vec = vec_norm

    return vec.astype(np.float32)


def waveform_description(wv: dict) -> str:
    """Human-readable summary of waveform params for logging."""
    n   = wv.get('n_pulses', 1)
    pwf = wv.get('pulse_width_frac', 0.5)
    i0  = wv.get('intensity_start', 1.0)
    i1  = wv.get('intensity_end', 1.0)
    preq  = wv.get('pre_stim_quiet_s', 0.0)
    postq = wv.get('post_stim_quiet_s', 0.0)

    # Classify shape
    if n == 1:
        shape = 'single_pulse'
    elif abs(i0 - i1) < 0.1:
        shape = 'pulse_train'
    elif i1 > i0:
        shape = 'ramp_up_pulse'
    else:
        shape = 'ramp_down_pulse'

    return (f"{shape}  n={n}  duty={pwf:.2f}  "
            f"amp={i0:.2f}→{i1:.2f}  "
            f"quiet={preq:.2f}s/{postq:.2f}s")


# ══════════════════════════════════════════════════════════════════════════════
# HADAMARD DESIGN (single scale)
# ══════════════════════════════════════════════════════════════════════════════

def build_hadamard_scale(block_size: int, N_px_y: int, N_px_x: int) -> dict:
    """
    Build Hadamard pattern matrix for a single block scale.
    Returns dict with H_exp (n_patterns x n_blocks), H_pinv, block geometry.
    """
    row_edges = list(range(0, N_px_y, block_size)) + [N_px_y]
    col_edges = list(range(0, N_px_x, block_size)) + [N_px_x]
    n_rows_b  = len(row_edges) - 1
    n_cols_b  = len(col_edges) - 1
    n_blocks  = n_rows_b * n_cols_b

    had_n = int(2 ** np.ceil(np.log2(n_blocks + 1)))
    H     = hadamard(had_n)                         # had_n x had_n, values ±1
    Hbin  = ((H + 1) // 2).astype(np.uint8)         # 0/1

    # Greedy column assignment: skip col 0 (all-ones) and row 0
    # Build block coordinates
    block_rc = np.array([[r, c] for r in range(n_rows_b) for c in range(n_cols_b)])

    # Simple assignment: skip col 0, assign cols 1..n_blocks
    col_assignment = np.arange(1, n_blocks + 1)   # 1-indexed into H columns

    # Skip row 0 (all-ones), use remaining rows
    H_exp  = Hbin[1:, col_assignment]              # (had_n-1) x n_blocks
    H_pinv = pinv(H_exp.astype(float))             # n_blocks x (had_n-1)

    return dict(
        block_size  = block_size,
        n_blocks    = n_blocks,
        n_rows_b    = n_rows_b,
        n_cols_b    = n_cols_b,
        row_edges   = row_edges,
        col_edges   = col_edges,
        H_exp       = H_exp,          # (had_n-1) x n_blocks, uint8
        H_pinv      = H_pinv,         # n_blocks x (had_n-1)
    )


def build_occ_hadamard(n_occ: int) -> np.ndarray:
    """
    Build small balanced Hadamard over occupied blocks only.
    Returns H_occ: (had_n-1) x n_occ, float64, values 0/1.
    Skip col 0 (all-ones) AND row 0 (all-ones) for balance.
    Minimum size: 4 * n_occ to ensure overdetermined system.
    """
    had_n_occ = int(2 ** np.ceil(np.log2(max(n_occ + 1, 4 * n_occ))))
    H         = hadamard(had_n_occ)
    H_occ     = ((H[1:, 1:n_occ+1] + 1) / 2).astype(float)   # skip row 0 and col 0
    return H_occ   # (had_n_occ-1) x n_occ


# ══════════════════════════════════════════════════════════════════════════════
# JIT-COMPILED SIMULATION KERNEL
# ══════════════════════════════════════════════════════════════════════════════

if NUMBA_AVAILABLE:
    @njit(cache=True, fastmath=True)
    def _sim_kernel(r_light, pre_e, post_e, w_e, del_e,
                    af, as_, ay, dt,
                    r_spont, F_baseline, dF_F_max, noise_sigma,
                    rand_spike, rand_noise,
                    N, N_t, max_delay):
        """
        Inner simulation loop — JIT compiled.
        All arrays pre-allocated by caller.
        Returns F_traces (N x N_t) and spikes (N x N_t bool).
        """
        F_traces  = np.empty((N, N_t), dtype=np.float32)
        spikes    = np.zeros((N, N_t), dtype=np.bool_)
        Ca_fast   = np.zeros(N, dtype=np.float32)
        Ca_slow   = np.zeros(N, dtype=np.float32)
        syn_in    = np.zeros(N, dtype=np.float32)
        spike_buf = np.zeros((N, max_delay), dtype=np.bool_)
        n_edges   = len(pre_e)

        for ti in range(N_t):
            # Synaptic input from delayed spikes
            if n_edges > 0:
                syn_drive = np.zeros(N, dtype=np.float32)
                for ei in range(n_edges):
                    buf_idx = (ti - del_e[ei] - 1) % max_delay
                    if spike_buf[pre_e[ei], buf_idx]:
                        syn_drive[post_e[ei]] += w_e[ei]
                syn_in = syn_in * ay + syn_drive

            # Spike probability
            for ci in range(N):
                r_total = r_spont + r_light[ci, ti] + syn_in[ci]
                prob    = min(0.95, max(0.0, 1.0 - np.exp(-r_total * dt)))
                fired   = rand_spike[ci, ti] < prob
                spike_buf[ci, ti % max_delay] = fired
                spikes[ci, ti] = fired

                Ca_fast[ci] = Ca_fast[ci] * af + fired
                Ca_slow[ci] = Ca_slow[ci] * as_ + fired
                Ca = max(Ca_slow[ci] - Ca_fast[ci], 0.0)
                F_traces[ci, ti] = (F_baseline + dF_F_max * Ca +
                                    noise_sigma * rand_noise[ci, ti])

        return F_traces, spikes

    @njit(cache=True, fastmath=True)
    def _build_r_light(r_light, onset_idx, pattern_seq, stim_profile,
                       stim_wave, r_stim_max, N, N_t, n_wave, n_trials):
        """Build full r_light matrix — JIT compiled."""
        for k in range(n_trials):
            i0 = onset_idx[k]
            i1 = min(i0 + n_wave, N_t)
            pp = pattern_seq[k]
            for ti in range(i0, i1):
                amp = stim_wave[ti - i0] * r_stim_max
                if amp > 0.0:
                    for ci in range(N):
                        r_light[ci, ti] += stim_profile[ci, pp] * amp

else:
    # Pure NumPy fallbacks (slow but correct)
    def _sim_kernel(r_light, pre_e, post_e, w_e, del_e,
                    af, as_, ay, dt,
                    r_spont, F_baseline, dF_F_max, noise_sigma,
                    rand_spike, rand_noise,
                    N, N_t, max_delay):
        F_traces  = np.zeros((N, N_t), dtype=np.float32)
        spikes    = np.zeros((N, N_t), dtype=np.bool_)
        Ca_fast   = np.zeros(N, dtype=np.float32)
        Ca_slow   = np.zeros(N, dtype=np.float32)
        syn_in    = np.zeros(N, dtype=np.float32)
        spike_buf = np.zeros((N, max_delay), dtype=np.bool_)
        n_edges   = len(pre_e)
        for ti in range(N_t):
            if n_edges > 0:
                buf_idx    = (ti - del_e - 1) % max_delay
                fired_past = spike_buf[pre_e, buf_idx]
                syn_drive  = np.zeros(N, dtype=np.float32)
                np.add.at(syn_drive, post_e, w_e * fired_past)
                syn_in = syn_in * ay + syn_drive
            r_total = r_spont + r_light[:, ti] + syn_in
            prob    = np.clip(1.0 - np.exp(-r_total * dt), 0.0, 0.95)
            fired   = (rand_spike[:, ti] < prob)
            spike_buf[:, ti % max_delay] = fired
            spikes[:, ti] = fired
            Ca_fast = Ca_fast * af + fired
            Ca_slow = Ca_slow * as_ + fired
            Ca      = np.maximum(Ca_slow - Ca_fast, 0.0)
            F_traces[:, ti] = (F_baseline + dF_F_max * Ca +
                                noise_sigma * rand_noise[:, ti])
        return F_traces, spikes

    def _build_r_light(r_light, onset_idx, pattern_seq, stim_profile,
                       stim_wave, r_stim_max, N, N_t, n_wave, n_trials):
        for k in range(n_trials):
            i0 = onset_idx[k]
            i1 = min(i0 + n_wave, N_t)
            if i1 <= i0:
                continue
            wave_slice = stim_wave[:i1-i0]
            pp = pattern_seq[k]
            r_light[:, i0:i1] += (r_stim_max *
                np.outer(stim_profile[:, pp].astype(np.float32), wave_slice))


_NUMBA_WARMED_UP = False

def _warmup_numba():
    """Trigger JIT compilation once at startup — avoids cold-start on first trial."""
    global _NUMBA_WARMED_UP
    if not NUMBA_AVAILABLE or _NUMBA_WARMED_UP:
        return
    print("Warming up Numba JIT (one-time compile ~10s)...", flush=True)
    N_w, N_t_w = 5, 100
    rl  = np.zeros((N_w, N_t_w), dtype=np.float32)
    rs  = np.random.rand(N_w, N_t_w).astype(np.float32)
    rn  = np.random.randn(N_w, N_t_w).astype(np.float32)
    pe  = np.array([0], dtype=np.int64)
    poe = np.array([1], dtype=np.int64)
    we  = np.array([0.1], dtype=np.float32)
    de  = np.array([2],   dtype=np.int64)
    _sim_kernel(rl, pe, poe, we, de,
                np.float32(0.9), np.float32(0.9), np.float32(0.9), 0.002,
                0.0, 1.0, 2.5, 0.03, rs, rn, N_w, N_t_w, 5)
    sw  = np.ones(10, dtype=np.float32)
    sp  = np.ones((N_w, 4), dtype=np.float32)
    oi  = np.array([5, 20, 35], dtype=np.int64)
    ps  = np.array([0, 1, 2],   dtype=np.int64)
    _build_r_light(rl, oi, ps, sp, sw, 100.0, N_w, N_t_w, 10, 3)
    _NUMBA_WARMED_UP = True
    print("Numba JIT ready.\n", flush=True)




def run_sim_and_extract(params: dict, scale_info: dict, seed: int, max_reps: int):
    """
    Build network, simulate, extract R_occ_trials.

    Key speedup vs MATLAB:
    - Light drive precomputed as dense N_cells x N_t matrix before the sim loop
    - Synaptic update vectorized across all edges simultaneously
    - Calcium update vectorized across all cells

    Returns:
        R_occ_trials : (n_trials, n_occ) float32
        pattern_seq  : (n_trials,) int32
        N_pulses     : int
        H_occ        : (N_pulses, n_occ) float64
        W_block_occ  : (n_occ, n_occ) bool
        n_occ        : int
        occ_blocks   : (n_occ,) int  — block indices into full grid
    """
    rng = np.random.default_rng(seed)
    dt  = params['dt']

    # ── Network ───────────────────────────────────────────────────────────────
    N  = params['N_cells']
    cx = rng.uniform(0, params['N_px_x'], N)
    cy = rng.uniform(0, params['N_px_y'], N)
    is_excit = rng.random(N) < params['frac_excit']

    W = np.zeros((N, N), dtype=np.float32)
    mask = (rng.random((N, N)) < params['conn_prob'])
    np.fill_diagonal(mask, False)
    exc_mask = mask & is_excit[:, None]
    inh_mask = mask & ~is_excit[:, None]
    W[exc_mask] = (params['w_excit_mean'] *
                   (1 + params['w_std_frac'] * rng.standard_normal(exc_mask.sum()))).astype(np.float32)
    W[inh_mask] = (-params['w_inhib_mean'] *
                   (1 + params['w_std_frac'] * rng.standard_normal(inh_mask.sum()))).astype(np.float32)

    if W.any() == 0 or not np.any(W != 0):
        raise ValueError("No edges generated")

    pre_e, post_e = np.where(W != 0)
    w_e = W[pre_e, post_e]
    D_s = rng.uniform(params['syn_delay_min'], params['syn_delay_max'], (N, N))
    D_steps = np.round(D_s / dt).astype(int)
    D_steps[W == 0] = 0
    del_e = D_steps[pre_e, post_e]
    n_edges = len(pre_e)

    # ── Cell-to-block assignment ──────────────────────────────────────────────
    bs  = scale_info['block_size']
    re  = scale_info['row_edges']
    ce  = scale_info['col_edges']
    nrb = scale_info['n_rows_b']
    ncb = scale_info['n_cols_b']

    rb = np.clip(np.ceil((cy - 0.5) / bs).astype(int), 0, nrb - 1)
    cb_idx = np.clip(np.ceil((cx - 0.5) / bs).astype(int), 0, ncb - 1)
    cell_block = rb * ncb + cb_idx   # 0-indexed block index per cell

    # ── Hadamard over occupied blocks ─────────────────────────────────────────
    occ_blocks = np.unique(cell_block)
    n_occ      = len(occ_blocks)
    H_occ      = build_occ_hadamard(n_occ)    # (N_pulses, n_occ)
    N_pulses   = H_occ.shape[0]

    # Map each cell to its occ_idx
    cell_occ_idx = np.searchsorted(occ_blocks, cell_block)

    # stim_profile: (N_cells, N_pulses) — 1 if cell's block is ON in pattern pp
    stim_profile = H_occ[np.arange(N_pulses)[:, None], cell_occ_idx].T  # N x N_pulses

    # ── Pattern sequence ──────────────────────────────────────────────────────
    rng2 = np.random.default_rng(seed + 1)
    pattern_seq = np.concatenate([rng2.permutation(N_pulses) for _ in range(max_reps)])
    n_trials    = len(pattern_seq)
    stim_onsets = (np.arange(1, n_trials + 1) * params['stim_min_isi'])
    T           = stim_onsets[-1] + params['stim_dur'] + 2.0

    # ── Precompute waveform ───────────────────────────────────────────────────
    wv_struct = dict(params['stim_waveform'])   # copy to avoid mutation
    stim_wave = make_stim_waveform(wv_struct, params['stim_dur'], dt)
    # energy normalization is built into make_stim_waveform
    n_wave    = len(stim_wave)

    # ── Precompute light drive matrix via JIT kernel ──────────────────────────
    N_t       = int(round(T / dt)) + 1
    onset_idx = np.round(stim_onsets / dt).astype(np.int64)
    r_light   = np.zeros((N, N_t), dtype=np.float32)

    _build_r_light(r_light, onset_idx,
                   pattern_seq.astype(np.int64),
                   stim_profile.astype(np.float32),
                   stim_wave.astype(np.float32),
                   float(params['r_stim_max']),
                   N, N_t, n_wave, n_trials)

    # ── Simulate via JIT kernel ───────────────────────────────────────────────
    af  = np.float32(np.exp(-dt / params['tau_ca_rise']))
    as_ = np.float32(np.exp(-dt / params['tau_ca_decay']))
    ay  = np.float32(np.exp(-dt / params['tau_syn']))
    max_delay = int(del_e.max()) + 2 if n_edges > 0 else 2

    # Pre-generate random numbers — allows JIT to avoid Python RNG calls
    rng3       = np.random.default_rng(seed + 2)
    rand_spike = rng3.random((N, N_t), dtype=np.float32)
    rand_noise = rng3.standard_normal((N, N_t)).astype(np.float32)

    F_traces, _ = _sim_kernel(
        r_light,
        pre_e.astype(np.int64), post_e.astype(np.int64),
        w_e.astype(np.float32), del_e.astype(np.int64),
        af, as_, ay, dt,
        float(params['r_spont']),
        float(params['F_baseline']),
        float(params['dF_F_max']),
        float(params['noise_sigma']),
        rand_spike, rand_noise,
        N, N_t, max_delay
    )

    # ── Block measurements via PSF overlap (M_bc) ─────────────────────────────
    nb  = scale_info['n_blocks']
    sq2 = np.sqrt(2) * params['PSF_sigma_px']
    M_bc = np.zeros((nb, N), dtype=np.float64)

    for r in range(nrb):
        y0 = re[r];   y1 = re[r + 1]
        for c in range(ncb):
            x0   = ce[c];   x1 = ce[c + 1]
            bidx = r * ncb + c
            ey   = (erf((y1 - cy) / sq2) - erf((y0 - cy) / sq2)) / 2
            ex   = (erf((x1 - cx) / sq2) - erf((x0 - cx) / sq2)) / 2
            M_bc[bidx, :] = ex * ey

    F_cell_dff    = (F_traces.astype(np.float64) - params['F_baseline']) / params['F_baseline']
    H_exp_f       = scale_info['H_exp'].astype(np.float64)
    F_blocks_orig = H_exp_f @ M_bc @ F_cell_dff          # n_patterns x N_t
    F_rec         = scale_info['H_pinv'] @ F_blocks_orig  # n_blocks x N_t

    # ── Extract R_occ_trials ──────────────────────────────────────────────────
    # Analysis window indices — offsets from stim onset (negative = before stim)
    # Early window: pre-stim baseline (negative offsets from t0)
    n_es = int(round(CFG['n_early_start_s'] / dt))   # negative — before stim
    n_ee = int(round(CFG['n_early_end_s']   / dt))   # negative — before stim
    # Late window: post-stim synaptic response — clamped to after stim ends
    stim_dur_steps  = int(round(params['stim_dur'] / dt))
    post_buf_steps  = int(round(CFG['n_late_post_stim'] / dt))
    n_ls_min        = int(round(CFG['n_late_start_s']   / dt))
    n_ls = max(n_ls_min, stim_dur_steps + post_buf_steps)
    n_le_min = int(round(CFG['n_late_end_s'] / dt))
    n_le     = max(n_ls + int(round(0.2 / dt)), n_le_min)

    R_occ_trials = np.zeros((n_trials, n_occ), dtype=np.float32)
    for k in range(n_trials):
        t0 = int(round(stim_onsets[k] / dt))
        # Early window: pre-stim baseline (n_es, n_ee are negative offsets)
        ei_start = max(0, t0 + n_es)
        ei_end   = min(N_t, t0 + n_ee)
        # Late window: post-stim response
        li_start = t0 + n_ls
        li_end   = min(N_t, t0 + n_le)
        if ei_end <= ei_start or li_end <= li_start:
            continue
        baseline = F_rec[occ_blocks, ei_start:ei_end].mean(axis=1)
        resp     = F_rec[occ_blocks, li_start:li_end].mean(axis=1) - baseline
        pp       = pattern_seq[k]
        resp[H_occ[pp, :] == 1] = 0.0
        R_occ_trials[k, :] = resp.astype(np.float32)

    # ── Ground truth block connectivity ───────────────────────────────────────
    W_block = np.zeros((nb, nb), dtype=bool)
    for i in range(N):
        for j in range(N):
            if i != j and W[i, j] != 0:
                W_block[cell_block[i], cell_block[j]] = True
    W_block_occ = W_block[np.ix_(occ_blocks, occ_blocks)]

    return R_occ_trials, pattern_seq, N_pulses, H_occ, W_block_occ, n_occ, occ_blocks


# ══════════════════════════════════════════════════════════════════════════════
# MATCHED FILTER + F1
# ══════════════════════════════════════════════════════════════════════════════

def compute_f1_at_reps(R_occ_trials, pattern_seq, N_pulses, H_occ,
                        W_block_occ, n_occ, n_reps):
    """
    Subsample to n_reps, run matched filter, return best F1 near auto threshold.
    Returns 0 if signal quality is too low to distinguish from noise.
    """
    # Epoch average
    R_occ_sub = np.zeros((N_pulses, n_occ), dtype=np.float64)
    for pp in range(N_pulses):
        tidx = np.where(pattern_seq == pp)[0][:n_reps]
        if len(tidx) > 0:
            R_occ_sub[pp, :] = R_occ_trials[tidx, :].mean(axis=0)

    # Matched filter
    C_sub = np.zeros((n_occ, n_occ))
    for j in range(n_occ):
        off = H_occ[:, j] == 0
        n_off = off.sum()
        if n_off > 0:
            C_sub[:, j] = (H_occ[off, :].T @ R_occ_sub[off, j]) / n_off

    # Auto threshold from null distribution
    r_flat = R_occ_sub[R_occ_sub != 0]
    if len(r_flat) == 0:
        return 0.0
    null_std = r_flat.std() / np.sqrt(max(N_pulses // 2, 1))
    thresh   = 3.0 * null_std

    # Signal quality check — if C_sub has no entries above 1-sigma,
    # the matched filter found nothing above noise. Return 0 to prevent
    # optuna from exploiting threshold-sweep false positives on noise.
    if np.abs(C_sub).max() < null_std:
        return 0.0

    # Sweep thresholds near auto, return best F1
    best_f1 = 0.0
    W_flat  = W_block_occ.ravel()
    np.fill_diagonal(C_sub, 0)
    C_abs   = np.abs(C_sub).ravel()

    for mult in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
        thr  = thresh * mult
        pred = C_abs > thr
        tp   = (pred & W_flat).sum()
        fp   = (pred & ~W_flat).sum()
        fn   = (~pred & W_flat).sum()
        p_   = tp / max(tp + fp, 1)
        r_   = tp / max(tp + fn, 1)
        f1   = 2 * p_ * r_ / max(p_ + r_, 1e-9)
        if f1 > best_f1:
            best_f1 = f1

    return float(best_f1)


# ══════════════════════════════════════════════════════════════════════════════
# SINGLE EVALUATION  (called by optuna objective)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_one(params: dict, scale_info: dict, seed: int,
                 time_budget_s: float) -> float:
    """
    Run one sim+analysis, return F1.
    Simulates exactly as many reps as the budget allows — no more.
    """
    try:
        trial_dur = params['stim_dur'] + params['stim_min_isi']
        # Need actual N_pulses to know how many reps fit — estimate conservatively
        # using worst case (max blocks = 14 → N_pulses = 63) so we never over-simulate
        # Then compute_f1 subsamples to actual budget after getting real N_pulses
        n_reps_max_possible = max(1, int(time_budget_s / (31 * trial_dur)))  # 31 = min N_pulses
        out = run_sim_and_extract(params, scale_info, seed, n_reps_max_possible)
        R_occ_trials, pattern_seq, N_pulses, H_occ, W_block_occ, n_occ, _ = out
        # Clamp to actual budget using real N_pulses
        n_reps = max(1, min(n_reps_max_possible,
                            int(time_budget_s / (N_pulses * trial_dur))))
        return compute_f1_at_reps(R_occ_trials, pattern_seq, N_pulses,
                                   H_occ, W_block_occ, n_occ, n_reps)
    except Exception as e:
        return 0.0


def make_params(bio: dict, trial_params: dict, waveform: dict) -> dict:
    """Merge bio params with trial-specific params into a single params dict."""
    p = dict(bio)
    p.update(trial_params)
    p['stim_waveform'] = waveform
    return p


# ══════════════════════════════════════════════════════════════════════════════
# OPTUNA OBJECTIVE  (unified design space — single study)
# ══════════════════════════════════════════════════════════════════════════════

def make_objective(bio: dict, scale_info: dict, bounds: dict,
                   expt: dict, N_pulses_typical: int):
    """
    Single optuna objective covering the full unified waveform design space.
    No separate studies per waveform — one search finds the global optimum.
    Objective: minimize 1-F1 (maximize F1) within the time budget.
    """
    best_f1_so_far = [0.0]
    t_study_start  = [time.time()]

    def objective(trial):
        t_trial = time.time()

        # ── Timing params ─────────────────────────────────────────────────────
        stim_dur   = trial.suggest_float('stim_dur',         *bounds['stim_dur'],         log=True)
        stim_isi   = trial.suggest_float('stim_min_isi',     *bounds['stim_min_isi'],     log=True)
        pre_quiet  = trial.suggest_float('pre_stim_quiet_s', *bounds['pre_stim_quiet_s'])

        # pre_quiet eats into active window — cap at stim_dur - min_active
        min_active = max(0.05, BIO['dt'] * 10)   # at least 10 camera frames
        pre_quiet  = min(pre_quiet, stim_dur - min_active)
        pre_quiet  = max(pre_quiet, 0.0)
        active_dur = stim_dur - pre_quiet

        # No post_stim_quiet — late window buffer is handled by n_late_post_stim in CFG.
        # post_quiet was exploited by optimizer to collapse active window to zero.
        post_quiet = 0.0

        # Enforce ISI > stim_dur + late window duration so windows don't overlap trials
        min_isi_for_late = stim_dur + CFG['n_late_post_stim'] + 0.20 + 0.05
        stim_isi = max(stim_isi, min_isi_for_late)

        # ── Pulse structure ───────────────────────────────────────────────────
        n_pulses       = trial.suggest_int  ('n_pulses',         *bounds['n_pulses'])
        pulse_wid_frac = trial.suggest_float('pulse_width_frac', *bounds['pulse_width_frac'])
        intensity_start= trial.suggest_float('intensity_start',  *bounds['intensity_start'])
        intensity_end  = trial.suggest_float('intensity_end',    *bounds['intensity_end'])

        # ── Power ─────────────────────────────────────────────────────────────
        ill_power_mw = trial.suggest_float('illumination_power_mw',
                                           *bounds['illumination_power_mw'], log=True)

        # Convert mW/mm² → Hz neural drive using opsin calibration
        # r_stim_max (Hz) = power (mW/mm²) × sensitivity (Hz per mW/mm²)
        r_stim_hz = ill_power_mw * bio['opsin_sensitivity_hz_per_mw']

        # Build waveform struct
        wv = dict(
            n_pulses          = n_pulses,
            pulse_width_frac  = pulse_wid_frac,
            intensity_start   = intensity_start,
            intensity_end     = intensity_end,
            pre_stim_quiet_s  = pre_quiet,
            post_stim_quiet_s = 0.0,   # removed from search — exploitable
        )

        trial_params = dict(
            stim_dur     = stim_dur,
            r_stim_max   = r_stim_hz,    # Hz — converted from mW/mm²
            stim_min_isi = stim_isi,
        )
        params = make_params(bio, trial_params, wv)

        # n_reps and total_time computed inside evaluate_one using actual N_pulses
        # Estimate here for logging only — actual value may differ by seed
        trial_dur      = stim_dur + stim_isi
        n_reps_est     = max(1, int(expt['time_budget_s'] / (N_pulses_typical * trial_dur)))
        total_time_est = N_pulses_typical * n_reps_est * trial_dur

        # Evaluate across seeds — n_reps computed per seed inside evaluate_one
        seeds   = expt['rng_seeds'][:expt['n_seeds_per_eval']]
        f1_vals = Parallel(n_jobs=min(len(seeds), expt['n_jobs']),
                           prefer='threads')(
            delayed(evaluate_one)(params, scale_info, s, expt['time_budget_s'])
            for s in seeds
        )
        f1_each = [round(v, 3) for v in f1_vals]
        mean_f1 = float(np.nanmean(f1_vals))
        elapsed = time.time() - t_trial
        wall    = time.time() - t_study_start[0]

        improved = mean_f1 > best_f1_so_far[0]
        if improved:
            best_f1_so_far[0] = mean_f1

        wv_desc = waveform_description(wv)
        flag    = ' ★ NEW BEST' if improved else ''
        print(f"  trial {trial.number+1:3d}/{expt['n_optuna_trials']}"
              f"  F1={mean_f1:.3f}{flag}"
              f"  seeds={f1_each}"
              f"  reps~{n_reps_est}  dur={stim_dur:.2f}s  isi={stim_isi:.2f}s"
              f"  power={ill_power_mw:.2f}mW/mm²  (={r_stim_hz:.0f}Hz)"
              f"  [{wv_desc}]"
              f"  wall={wall:.0f}s  ETA~{wall/max(trial.number+1,1)*(expt['n_optuna_trials']-trial.number-1):.0f}s",
              flush=True)

        trial.set_user_attr('mean_f1',    mean_f1)
        trial.set_user_attr('f1_each',    f1_each)
        trial.set_user_attr('n_reps_est', n_reps_est)
        trial.set_user_attr('total_time', total_time_est)
        trial.set_user_attr('trial_wall', elapsed)
        trial.set_user_attr('wv_desc',    wv_desc)
        trial.set_user_attr('active_dur', active_dur)
        trial.set_user_attr('pre_stim_quiet_clamped', pre_quiet)

        return 1.0 - mean_f1

    return objective


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("HADAMARD CONNECTIVITY — QUICK CHECK (5 min budget)")
    print("=" * 70)

    # Build Hadamard scale info (single 64px scale)
    scale_info = build_hadamard_scale(
        H_FIXED['block_size'], BIO['N_px_y'], BIO['N_px_x'])
    print(f"FOV: {BIO['N_px_x']}x{BIO['N_px_y']} px  |  "
          f"block: {H_FIXED['block_size']}px  |  "
          f"blocks: {scale_info['n_cols_b']}x{scale_info['n_rows_b']}={scale_info['n_blocks']}")

    # Estimate N_pulses from typical occupied block count
    rng_tmp = np.random.default_rng(EXPT['rng_seeds'][0])
    cx_tmp  = rng_tmp.uniform(0, BIO['N_px_x'], BIO['N_cells'])
    cy_tmp  = rng_tmp.uniform(0, BIO['N_px_y'], BIO['N_cells'])
    bs      = H_FIXED['block_size']
    ncb     = scale_info['n_cols_b']
    nrb     = scale_info['n_rows_b']
    rb_tmp  = np.clip(np.ceil((cy_tmp - 0.5) / bs).astype(int), 0, nrb - 1)
    cb_tmp  = np.clip(np.ceil((cx_tmp - 0.5) / bs).astype(int), 0, ncb - 1)
    blocks_tmp     = rb_tmp * ncb + cb_tmp
    n_occ_typical  = len(np.unique(blocks_tmp))
    had_n_typical  = int(2 ** np.ceil(np.log2(max(n_occ_typical + 1, 4 * n_occ_typical))))
    N_pulses_typical = had_n_typical - 1

    print(f"N_cells: {BIO['N_cells']}  |  occupied blocks ~{n_occ_typical}  |  "
          f"N_pulses ~{N_pulses_typical}")
    print(f"Budget: {EXPT['time_budget_s']}s ({EXPT['time_budget_s']/60:.1f} min)  |  "
          f"Target F1: {EXPT['F1_target']}  |  "
          f"Workers: {EXPT['n_jobs']}\n")

    # Warm up Numba JIT before studies start
    _warmup_numba()

    all_results = {}
    t_total = time.time()

    # ── Parallel independent studies ─────────────────────────────────────────
    # N parallel studies with different sampler seeds = diverse exploration.
    # Each study uses a different rng seed for sim evaluation.
    # Workers split as: n_parallel_studies threads, each evaluating 1 seed.
    n_par    = EXPT['n_parallel_studies']
    n_trials = EXPT['n_optuna_trials']
    workers_per_study = max(1, EXPT['n_jobs'] // n_par)

    print(f"Running {n_par} parallel studies x {n_trials} trials each "
          f"= {n_par*n_trials} total evaluations "
          f"({workers_per_study} threads/study)\n")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    def run_one_study(study_idx):
        sampler_seed  = 42 + study_idx * 97
        rng_seed      = EXPT['rng_seeds'][study_idx % len(EXPT['rng_seeds'])]
        expt_local    = dict(EXPT)
        expt_local['n_seeds_per_eval'] = 1
        expt_local['n_jobs']           = workers_per_study
        expt_local['rng_seeds']        = [rng_seed]

        s = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(n_startup_trials=8, seed=sampler_seed),
        )
        obj_fn = make_objective(BIO, scale_info, BOUNDS, expt_local, N_pulses_typical)
        s.optimize(obj_fn, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
        return study_idx, s

    studies   = [None] * n_par
    best_overall = 0.0

    with ThreadPoolExecutor(max_workers=n_par) as executor:
        futures = {executor.submit(run_one_study, i): i for i in range(n_par)}
        for future in as_completed(futures):
            idx, s = future.result()
            studies[idx] = s
            b   = s.best_trial
            bf1 = b.user_attrs.get('mean_f1', 0.0)
            bp  = b.params
            best_overall = max(best_overall, bf1)
            print(f"\n  study {idx+1}/{n_par} done  "
                  f"F1={bf1:.3f}  overall_best={best_overall:.3f}  "
                  f"wall={time.time()-t_total:.0f}s"
                  f"\n    [{b.user_attrs.get('wv_desc','?')}]"
                  f"  dur={bp['stim_dur']:.2f}s  isi={bp['stim_min_isi']:.2f}s"
                  f"  power={bp['illumination_power_mw']:.2f}mW/mm²"
                  f"  n_pulses={bp['n_pulses']}"
                  f"  amp={bp['intensity_start']:.2f}→{bp['intensity_end']:.2f}"
                  f"  reps~{b.user_attrs.get('n_reps_est','?')}",
                  flush=True)

    # ── Merge and find global best ────────────────────────────────────────────
    all_trials = []
    for s in studies:
        if s: all_trials.extend([t for t in s.trials if t.value is not None])
    all_trials.sort(key=lambda t: t.value)
    best   = all_trials[0]
    best_f1  = best.user_attrs['mean_f1']
    bp       = best.params
    n_reps   = best.user_attrs.get('n_reps_est', '?')
    tt       = best.user_attrs['total_time']
    pre_q    = best.user_attrs.get('pre_stim_quiet_clamped', bp['pre_stim_quiet_s'])
    active   = best.user_attrs.get('active_dur', bp['stim_dur'] - pre_q)
    active   = max(active, 0.001)
    pulse_period = active / bp['n_pulses']
    pulse_width  = pulse_period * bp['pulse_width_frac']

    print(f"\n{'='*70}")
    print(f"RESULT  ({EXPT['time_budget_s']}s = {EXPT['time_budget_s']/60:.1f} min budget, "
          f"N={BIO['N_cells']}, ~{N_pulses_typical} patterns, "
          f"{len(all_trials)} total trials)")
    print(f"{'='*70}")
    print(f"Best F1: {best_f1:.3f}  "
          f"({'[OK] ACHIEVED' if best_f1 >= EXPT['F1_target'] else '[--] not achieved'}  "
          f"target={EXPT['F1_target']})")
    print(f"\n  Timing:")
    print(f"    stim_dur:          {bp['stim_dur']:.3f} s")
    print(f"    stim_min_isi:      {bp['stim_min_isi']:.3f} s")
    print(f"    pre_stim_quiet:    {pre_q:.3f} s")
    print(f"    active_window:     {active:.3f} s")
    print(f"  Pulse structure:")
    print(f"    n_pulses:          {bp['n_pulses']}")
    print(f"    pulse_period:      {pulse_period*1000:.1f} ms  ({1/pulse_period:.1f} Hz)")
    print(f"    pulse_width:       {pulse_width*1000:.1f} ms")
    print(f"    intensity:         {bp['intensity_start']:.2f} -> {bp['intensity_end']:.2f}")
    print(f"    shape:             {best.user_attrs.get('wv_desc','?')}")
    print(f"  Power & reps:")
    print(f"    illumination_power: {bp['illumination_power_mw']:.3f} mW/mm²"
          f"  (= {bp['illumination_power_mw']*BIO['opsin_sensitivity_hz_per_mw']:.0f} Hz"
          f"  at sensitivity={BIO['opsin_sensitivity_hz_per_mw']:.0f} Hz/mW/mm²)")
    print(f"    n_reps:            {n_reps}")
    print(f"    total_stims:       ~{N_pulses_typical * n_reps}")
    print(f"    total_time:        ~{tt:.0f} s ({tt/60:.1f} min)")
    print(f"  Search time:         {time.time()-t_total:.0f} s")

    if best_f1 < EXPT['F1_target']:
        print(f"\nNOTE: F1={EXPT['F1_target']:.2f} not achieved in "
              f"{EXPT['time_budget_s']/60:.1f} min.")
        print("Consider: increasing w_excit_mean, illumination_power upper "
              "bound, or time budget.")

    all_results['unified'] = dict(
        best_f1=best_f1, n_reps=n_reps, total_time=tt,
        params=bp, studies=studies, all_trials=all_trials)

    # ── Plot ──────────────────────────────────────────────────────────────────
    dark = '#121215'
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=dark)
    # Left: all trials scatter
    ax = axes[0]; ax.set_facecolor(dark)
    f1s = [1 - t.value for t in all_trials]
    best_so_far = np.maximum.accumulate(f1s)
    ax.scatter(range(1, len(f1s)+1), f1s, alpha=0.35, s=12, color='#5599ff')
    ax.plot(range(1, len(best_so_far)+1), best_so_far, '-', color='#ffaa22', lw=2)
    ax.axhline(EXPT['F1_target'], color='white', ls='--', lw=1)
    ax.set_xlabel('Trial', color='white'); ax.set_ylabel('F1', color='white')
    ax.set_title('All trials (merged)', color='white', fontsize=9)
    ax.tick_params(colors='white'); ax.set_ylim(0, 1.05)
    for sp in ax.spines.values(): sp.set_color('#444')
    # Right: per-study best curves
    ax = axes[1]; ax.set_facecolor(dark)
    colors = ['#ff6b6b','#51cf66','#74c0fc','#ffd43b','#cc5de8','#ff922b','#20c997','#f06595']
    for si, s in enumerate(studies):
        if not s: continue
        sf1 = [1-t.value for t in s.trials if t.value is not None]
        ax.plot(range(1, len(sf1)+1), np.maximum.accumulate(sf1),
                color=colors[si % len(colors)], lw=1.5, label=f'study {si+1}')
    ax.axhline(EXPT['F1_target'], color='white', ls='--', lw=1)
    ax.set_xlabel('Trial', color='white'); ax.set_ylabel('Best F1', color='white')
    ax.set_title('Per-study convergence', color='white', fontsize=9)
    ax.tick_params(colors='white'); ax.set_ylim(0, 1.05)
    ax.legend(facecolor=dark, labelcolor='white', fontsize=7, framealpha=0.4)
    for sp in ax.spines.values(): sp.set_color('#444')
    fig.suptitle(f'Unified search  |  {n_par} parallel studies  |  best F1={best_f1:.3f}',
                 color='white', fontsize=10)
    plt.tight_layout()
    plt.savefig('quickcheck_f1_curves.png', dpi=150, bbox_inches='tight', facecolor=dark)
    plt.show()
    print("\nSaved quickcheck_f1_curves.png")

    summary = {'best_f1': best_f1, 'params': bp, 'n_reps_est': n_reps,
               'total_time': tt, 'n_trials_total': len(all_trials)}
    with open('quickcheck_results.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print("Saved quickcheck_results.json")

    # ── Best waveform shape plot ───────────────────────────────────────────────
    wv_best = dict(
        n_pulses          = bp['n_pulses'],
        pulse_width_frac  = bp['pulse_width_frac'],
        intensity_start   = bp['intensity_start'],
        intensity_end     = bp['intensity_end'],
        pre_stim_quiet_s  = pre_q,
        post_stim_quiet_s = 0.0,
    )
    dt_plot  = BIO['dt']
    wv_vec   = make_stim_waveform(wv_best, bp['stim_dur'], dt_plot)
    power_mw = bp['illumination_power_mw']
    wv_scaled = wv_vec * power_mw   # mW/mm²

    # Build full trial trace: [pre-stim silence][waveform][post-stim silence]
    # Include enough pre-stim to show the early baseline window
    pre_show_s  = abs(CFG['n_early_start_s']) + 0.05   # show 50ms before early window
    pre_steps   = int(pre_show_s / dt_plot)
    isi_steps   = int(bp['stim_min_isi'] / dt_plot)

    # Time axis: negative = before stim onset, 0 = stim onset
    t_pre  = (np.arange(-pre_steps, 0)) * dt_plot * 1000           # ms, negative
    t_stim = np.arange(len(wv_vec)) * dt_plot * 1000               # ms, 0..stim_dur
    t_isi  = np.arange(1, isi_steps + 1) * dt_plot * 1000 + t_stim[-1]  # ms, after stim
    t_full = np.concatenate([t_pre, t_stim, t_isi])
    v_full = np.concatenate([np.zeros(pre_steps), wv_scaled, np.zeros(isi_steps)])

    fig2, axes2 = plt.subplots(2, 1, figsize=(12, 5), facecolor=dark,
                                gridspec_kw={'height_ratios': [3, 1]})
    # Top: waveform
    ax = axes2[0]; ax.set_facecolor(dark)
    ax.fill_between(t_full, v_full, alpha=0.4, color='#74c0fc')
    ax.plot(t_full, v_full, color='#74c0fc', lw=1.5)
    ax.axvline(0, color='#aaaaaa', ls=':', lw=1, alpha=0.7, label='stim onset')
    ax.axvline(bp['stim_dur']*1000, color='#ff6b6b', ls='--', lw=1, alpha=0.7,
               label='stim end')
    ax.set_ylabel('Power (mW/mm²)', color='white')
    ax.set_title(f"Best protocol waveform  |  F1={best_f1:.3f}  |  "
                 f"{best.user_attrs.get('wv_desc','?')}",
                 color='white', fontsize=9)
    ax.tick_params(colors='white')
    ax.legend(facecolor=dark, labelcolor='white', fontsize=8, framealpha=0.4)
    for sp in ax.spines.values(): sp.set_color('#444')

    # Bottom: analysis windows — x-axis matches top panel (ms, 0=stim onset)
    ax2 = axes2[1]; ax2.set_facecolor(dark)
    early_s = CFG['n_early_start_s'] * 1000   # negative ms
    early_e = CFG['n_early_end_s']   * 1000   # negative ms
    # Late window: clamped to after stim ends
    _stim_dur_ms = bp['stim_dur'] * 1000
    _post_buf_ms = CFG['n_late_post_stim'] * 1000
    late_s = max(CFG['n_late_start_s'] * 1000, _stim_dur_ms + _post_buf_ms)
    late_e = max(late_s + 200, CFG['n_late_end_s'] * 1000)
    ax2.axvspan(early_s, early_e, alpha=0.4, color='#ffd43b', label=f'baseline ({early_s:.0f} to {early_e:.0f}ms)')
    ax2.axvspan(late_s,  late_e,  alpha=0.4, color='#51cf66', label=f'response ({late_s:.0f} to {late_e:.0f}ms)')
    ax2.axvline(0,              color='#aaaaaa', ls=':', lw=1, alpha=0.7)
    ax2.axvline(_stim_dur_ms,   color='#ff6b6b', ls='--', lw=1, alpha=0.7)
    ax2.set_xlim(ax.get_xlim()); ax2.set_xlabel('Time (ms)', color='white')
    ax2.set_ylabel('Windows', color='white'); ax2.set_yticks([])
    ax2.tick_params(colors='white')
    ax2.legend(facecolor=dark, labelcolor='white', fontsize=8,
               framealpha=0.4, loc='upper right')
    for sp in ax2.spines.values(): sp.set_color('#444')

    plt.tight_layout()
    plt.savefig('quickcheck_best_waveform.png', dpi=150,
                bbox_inches='tight', facecolor=dark)
    plt.show()
    print("Saved quickcheck_best_waveform.png")

    return all_results



if __name__ == '__main__':
    plt.close('all')
    # On macOS/Windows, multiprocessing requires this guard
    multiprocessing.freeze_support()
    results = main()