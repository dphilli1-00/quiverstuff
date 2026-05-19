"""
htb/psp.py
──────────
PSP (postsynaptic potential) recovery from temporal calcium response traces.

Signal model
────────────
For a connection src → tgt, when src is stimulated with waveform s(t):

  ΔF/F_tgt(t) = C[src,tgt] × (s ∗ h_psp ∗ h_ca)(t)  +  noise

where:
  s(t)      known stimulation waveform (from StimProtocol.build_vector)
  h_psp(t)  PSP impulse response — WHAT WE RECOVER
  h_ca(t)   calcium indicator kernel — known from BioParams
  C[src,tgt] connection strength — from spatial Hadamard reconstruction
  ∗         convolution

h_psp is modelled as a bi-exponential:
  h_psp(t) = A × (e^{−t/τ_decay} − e^{−t/τ_rise}) × Θ(t)

Fitting finds A, τ_rise, τ_decay for each detected connection.

Usage
─────
  # 1. Run with trace storage
  result = sim.run(protocol, seed=7, max_reps=10, store_traces=True)
  C      = sim.reconstruct(result, n_reps=5)

  # 2. Extract temporal response windows
  from htb import extract_temporal_responses, fit_psps, plot_psps
  R_temporal = extract_temporal_responses(result, bio, window_s=1.5)

  # 3. Fit PSP models
  psps = fit_psps(C, R_temporal, result, bio, protocol, min_strength=0.05)
  summarise_psps(psps)
  plot_psps(psps, save_path='psp_fits.png')

Requirements
────────────
  store_traces=True in sim.run() — populates result.F_dff
  Sufficient reps per pattern — recommend max_reps ≥ 5 for PSP fitting
  Fast indicator preferred — jGCaMP8f gives much better PSP resolution
  than GCaMP6s because the Ca kernel is narrower relative to PSP width
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import fftconvolve

DARK = '#121215'


# ══════════════════════════════════════════════════════════════════════════════
# DATA CLASS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PSPFit:
    """
    Fitted PSP parameters for one synaptic connection.

    Attributes
    ──────────
    source_unit     : source unit index (row in C)
    target_unit     : target unit index (col in C)
    conn_strength   : C[src, tgt] from spatial reconstruction
    amplitude       : fitted PSP amplitude in ΔF/F units
    tau_rise_s      : PSP rise time constant (seconds)
    tau_decay_s     : PSP decay time constant (seconds)
    excitatory      : True if conn_strength > 0
    r_squared       : goodness of fit (1 = perfect, 0 = no better than mean)
    t               : time axis (seconds from stim onset)
    psp_trace       : normalised h_psp(t) shape
    response_trace  : observed mean ΔF/F response used for fitting
    model_trace     : predicted ΔF/F = C × (s ∗ h_psp ∗ h_ca)
    n_trials        : number of trials averaged
    """
    source_unit:    int
    target_unit:    int
    conn_strength:  float
    amplitude:      float
    tau_rise_s:     float
    tau_decay_s:    float
    excitatory:     bool
    r_squared:      float
    n_trials:       int
    t:              np.ndarray
    psp_trace:      np.ndarray
    response_trace: np.ndarray
    model_trace:    np.ndarray


# ══════════════════════════════════════════════════════════════════════════════
# KERNEL FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _biexp(t: np.ndarray, tau_rise: float, tau_decay: float) -> np.ndarray:
    """
    Normalised bi-exponential impulse response.
    h(t) = (e^{-t/tau_decay} - e^{-t/tau_rise}) * Θ(t),  normalised to peak=1.
    """
    h = np.where(t >= 0,
                 np.exp(-t / tau_decay) - np.exp(-t / tau_rise),
                 0.0)
    peak = h.max()
    return h / (peak + 1e-12)


def _forward_model(t: np.ndarray, stim_wave: np.ndarray, dt: float,
                   tau_ca_rise: float, tau_ca_decay: float,
                   tau_psp_rise: float, tau_psp_decay: float,
                   amplitude: float) -> np.ndarray:
    """
    Predicted ΔF/F for a given PSP model, normalised so that amplitude=1
    produces a response with unit peak.

    predicted(t) = amplitude × normalised[(s ∗ h_psp ∗ h_ca)(t)]

    Normalisation removes the dt² scale factor that arises from two discrete
    convolutions, which would otherwise require amplitude ≈ 1000× the
    observed response to compensate — making curve_fit unreliable.
    """
    n     = len(t)
    h_psp = _biexp(t, tau_psp_rise, tau_psp_decay)
    h_ca  = _biexp(t, tau_ca_rise,  tau_ca_decay)

    combined = fftconvolve(h_psp, h_ca)[:n] * dt

    s_full       = np.zeros(n)
    n_s          = min(len(stim_wave), n)
    s_full[:n_s] = stim_wave[:n_s]

    response = fftconvolve(s_full, combined)[:n] * dt

    # Normalise to unit peak so amplitude is in the same units as mean_resp
    peak = float(np.abs(response).max())
    if peak < 1e-12:
        return np.zeros(n)
    return amplitude * response / peak


# ══════════════════════════════════════════════════════════════════════════════
# SPATIAL AGGREGATION  (cell level → unit level)
# ══════════════════════════════════════════════════════════════════════════════

def _unit_weights(mask_result, N_cells: int) -> np.ndarray:
    """
    Build (n_units, N_cells) aggregation matrix W so that
    F_unit = W @ F_cell.

    Block-based masks: uniform average of cells in each occupied block.
    Cell-level masks (SingleCell, RandomSubset, Simplex): identity.
    """
    extras  = mask_result.extras
    n_units = mask_result.n_units

    def _from_block(cell_block, occ_blocks):
        W = np.zeros((len(occ_blocks), N_cells), dtype=np.float64)
        for ci in range(N_cells):
            b   = cell_block[ci]
            idx = int(np.searchsorted(occ_blocks, b))
            if idx < len(occ_blocks) and occ_blocks[idx] == b:
                W[idx, ci] += 1.0
        W /= W.sum(axis=1, keepdims=True).clip(1e-9)
        return W

    if 'scales' in extras:
        sc = extras['scales'][2]                     # finest scale
        return _from_block(sc['cell_block'], sc['occ_blocks'])
    elif 'cell_block' in extras:
        return _from_block(extras['cell_block'], extras['occ_blocks'])
    else:
        # Cell-level mask
        return np.eye(N_cells, dtype=np.float64)[:n_units]


def _unit_stim_indicator(mask_result, N_cells: int) -> np.ndarray:
    """
    Build (n_units, NP) binary indicator:
    sp_unit[j, p] = 1 if any cell in unit j was stimulated in pattern p.
    """
    sp      = mask_result.stim_profile    # (N_cells, NP)
    extras  = mask_result.extras
    n_units = mask_result.n_units
    NP      = sp.shape[1]

    def _from_block(cell_block, occ_blocks):
        sp_u = np.zeros((len(occ_blocks), NP), dtype=np.float32)
        for ci in range(N_cells):
            b   = cell_block[ci]
            idx = int(np.searchsorted(occ_blocks, b))
            if idx < len(occ_blocks) and occ_blocks[idx] == b:
                sp_u[idx] = np.maximum(sp_u[idx], sp[ci])
        return sp_u

    if 'scales' in extras:
        sc = extras['scales'][2]
        return _from_block(sc['cell_block'], sc['occ_blocks'])
    elif 'cell_block' in extras:
        return _from_block(extras['cell_block'], extras['occ_blocks'])
    else:
        return sp[:n_units].copy()


# ══════════════════════════════════════════════════════════════════════════════
# TEMPORAL RESPONSE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_temporal_responses(result, bio, window_s: float = 1.5,
                                baseline_s: float = 0.15) -> np.ndarray:
    """
    Extract windowed temporal response traces for every trial.

    For each trial, applies the same spatial aggregation as the mask's
    extract_responses() but returns the full temporal window instead of
    a scalar mean.  Stimulated units are zeroed in each trial.

    Parameters
    ──────────
    result     : SimResult — must have result.F_dff populated.
                 Run sim.run(..., store_traces=True).
    bio        : BioParams
    window_s   : response window length in seconds after stim onset
    baseline_s : pre-stim baseline window length (seconds, before onset)

    Returns
    ───────
    R_temporal : (n_trials, n_units, n_window) float32
      Baseline-subtracted ΔF/F at unit level.
      Stimulated units are zeroed in each trial.
    """
    if result.F_dff is None:
        raise ValueError(
            "result.F_dff is None — run sim.run(..., store_traces=True).")

    F_dff    = result.F_dff                  # (N_cells, N_t)
    N_cells  = F_dff.shape[0]
    N_t      = F_dff.shape[1]
    dt       = bio.dt
    n_window = int(round(window_s   / dt))
    n_base   = int(round(baseline_s / dt))
    n_trials = len(result.pattern_seq)
    n_units  = result.n_units

    # Unit-level aggregation
    W      = _unit_weights(result.mask_result, N_cells)    # (n_units, N_cells)
    F_unit = W @ F_dff                                      # (n_units, N_t)

    # Unit stim indicator
    sp_unit = _unit_stim_indicator(result.mask_result, N_cells)  # (n_units, NP)

    R_temporal = np.zeros((n_trials, n_units, n_window), dtype=np.float32)

    for k in range(n_trials):
        t0 = int(round(result.stim_onsets[k] / dt))

        # Baseline window (pre-stim)
        b_s = max(0, t0 - n_base)
        b_e = t0
        if b_e <= b_s: continue
        baseline = F_unit[:, b_s:b_e].mean(axis=1)        # (n_units,)

        # Response window
        w_e = min(N_t, t0 + n_window)
        if w_e <= t0: continue
        wlen = w_e - t0

        resp = F_unit[:, t0:w_e] - baseline[:, None]       # (n_units, wlen)

        # Zero out stimulated units
        pp        = result.pattern_seq[k]
        stim_mask = sp_unit[:, pp] > 0
        resp[stim_mask, :] = 0.0

        R_temporal[k, :, :wlen] = resp.astype(np.float32)

    return R_temporal


# ══════════════════════════════════════════════════════════════════════════════
# PSP FITTING
# ══════════════════════════════════════════════════════════════════════════════

def fit_psps(C: np.ndarray,
             R_temporal: np.ndarray,
             result,
             bio,
             protocol,
             min_strength: float = 0.02,
             window_s: float = 1.5,
             min_trials: int = 3) -> List[PSPFit]:
    """
    Fit PSP model to temporal responses for every detected connection.

    For each connection (src→tgt) in C above threshold:
      1. Select trials where src was ON and tgt was OFF
      2. Average temporal responses → mean_response(t)
      3. Fit bi-exponential PSP convolved with stim waveform and Ca kernel
      4. Return PSP parameters and fit quality

    Parameters
    ──────────
    C            : (n_units, n_units) connectivity from sim.reconstruct()
    R_temporal   : (n_trials, n_units, n_window) from extract_temporal_responses()
    result       : SimResult
    bio          : BioParams
    protocol     : StimProtocol used in the experiment
    min_strength : connections below this fraction of |C|.max() are skipped
    window_s     : must match the value used in extract_temporal_responses()
    min_trials   : skip connections with fewer than this many valid trials

    Returns
    ───────
    List of PSPFit, sorted by |conn_strength| descending.
    """
    dt        = bio.dt
    n_window  = R_temporal.shape[2]          # derive from data, not window_s parameter
    t         = np.arange(n_window) * dt
    stim_wave = protocol.build_vector(dt)
    n_units   = C.shape[0]
    NP        = result.N_patterns
    N_cells   = result.mask_result.stim_profile.shape[0]

    sp_unit   = _unit_stim_indicator(result.mask_result, N_cells)  # (n_units, NP)
    ps        = result.pattern_seq

    np.fill_diagonal(C, 0)
    thresh = min_strength * np.abs(C).max()
    pairs  = list(zip(*np.where(np.abs(C) > thresh)))

    fits = []
    for (src, tgt) in pairs:
        if src == tgt: continue

        # Trials where src was ON, tgt was OFF
        good = [k for k in range(len(ps))
                if sp_unit[src, ps[k]] > 0 and sp_unit[tgt, ps[k]] == 0]
        if len(good) < min_trials: continue

        mean_resp = R_temporal[good, tgt, :].mean(axis=0)   # (n_window,)

        fit = _fit_single_psp(
            mean_resp, t, stim_wave, dt,
            bio.tau_ca_rise, bio.tau_ca_decay,
            C[src, tgt], len(good))

        if fit is not None:
            fit.source_unit = src
            fit.target_unit = tgt
            fits.append(fit)

    fits.sort(key=lambda f: abs(f.conn_strength), reverse=True)
    return fits


def _fit_single_psp(mean_resp, t, stim_wave, dt,
                     tau_ca_rise, tau_ca_decay,
                     conn_strength, n_trials) -> Optional[PSPFit]:
    """
    Fit bi-exponential PSP model to one mean response trace.

    Free parameters: amplitude, tau_psp_rise, tau_psp_decay.
    Fixed:           tau_ca_rise, tau_ca_decay (from indicator spec).
    """
    # With the normalised forward model, amplitude is in the same units as
    # mean_resp (dF/F).  Bounds: allow up to 10× the observed peak, allow
    # sign flip for inhibitory connections.
    resp_scale = float(np.abs(mean_resp).max()) or 1e-3
    signed_amp = float(mean_resp[mean_resp != 0].mean()) if (mean_resp != 0).any() else 0.0
    amp0   = resp_scale * (1.0 if signed_amp >= 0 else -1.0)
    p0     = [amp0,      0.010, 0.150]
    bounds = ([-resp_scale * 20, 0.002, 0.010],
              [ resp_scale * 20, 0.300, 3.000])

    def model_fn(_, amplitude, tau_rise, tau_decay):
        return _forward_model(t, stim_wave, dt,
                               tau_ca_rise, tau_ca_decay,
                               tau_rise, tau_decay, amplitude)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            popt, _ = curve_fit(model_fn, t, mean_resp,
                                p0=p0, bounds=bounds, maxfev=5000)
        amplitude, tau_rise, tau_decay = popt

        # Force tau_rise < tau_decay (swap if needed)
        if tau_rise > tau_decay:
            tau_rise, tau_decay = tau_decay, tau_rise

        # Reject if bi-exponential collapsed — two time constants indistinguishable
        if tau_decay < tau_rise * 2.0:
            return None

        predicted = model_fn(t, amplitude, tau_rise, tau_decay)
        ss_res = float(np.sum((mean_resp - predicted) ** 2))
        ss_tot = float(np.sum((mean_resp - mean_resp.mean()) ** 2))
        r2     = 1.0 - ss_res / (ss_tot + 1e-12)

        # Reject only if tau parameters hit their bounds — indicates
        # the PSP timescale is outside the searchable range, not a real fit.
        # Amplitude hitting bounds is less diagnostic (weak connections legitimately
        # sit near the noise floor).
        tol = 1e-4
        hit_tau = (abs(tau_rise  - bounds[0][1]) < tol or
                   abs(tau_decay - bounds[0][2]) < tol or
                   abs(tau_rise  - bounds[1][1]) < tol or
                   abs(tau_decay - bounds[1][2]) < tol)
        if hit_tau:
            return None

        return PSPFit(
            source_unit    = -1,
            target_unit    = -1,
            conn_strength  = float(conn_strength),
            amplitude      = float(amplitude),
            tau_rise_s     = float(tau_rise),
            tau_decay_s    = float(tau_decay),
            excitatory     = conn_strength > 0,
            r_squared      = float(r2),
            n_trials       = n_trials,
            t              = t,
            psp_trace      = _biexp(t, tau_rise, tau_decay),
            response_trace = mean_resp.copy(),
            model_trace    = predicted,
        )
    except (RuntimeError, ValueError):
        return None


# ══════════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def summarise_psps(fits: List[PSPFit], n_top: int = 20):
    """Print a summary table of fitted PSPs."""
    print(f"\n{'='*72}")
    print(f"  PSP Fits  ({len(fits)} connections fitted)")
    print(f"{'='*72}")
    print(f"  {'src→tgt':<10}  {'C[i,j]':>8}  {'E/I':>4}  "
          f"{'τ_rise':>8}  {'τ_decay':>9}  {'R²':>6}  {'n_trials':>8}")
    print(f"  {'─'*68}")
    for f in fits[:n_top]:
        kind = 'E' if f.excitatory else 'I'
        print(f"  {f.source_unit}→{f.target_unit:<7}  "
              f"{f.conn_strength:>8.3f}  "
              f"{kind:>4}  "
              f"{f.tau_rise_s*1000:>6.1f}ms  "
              f"{f.tau_decay_s*1000:>7.1f}ms  "
              f"{f.r_squared:>6.3f}  "
              f"{f.n_trials:>8}")
    if len(fits) > n_top:
        print(f"  ... and {len(fits) - n_top} more")
    print()


def plot_psps(fits: List[PSPFit], n_top: int = 6,
              save_path: str = None):
    """
    Plot observed vs model response and fitted PSP shape for top connections.

    Top row: observed ΔF/F trace vs model fit (teal=E, coral=I)
    Bottom row: recovered h_psp(t) shape with τ_rise and τ_decay labelled
    """
    PAL_E = '#02C39A'
    PAL_I = '#FF6B6B'

    n = min(n_top, len(fits))
    if n == 0:
        print("No PSP fits to plot.")
        return

    fig, axes = plt.subplots(2, n, figsize=(n * 3.8, 8), facecolor=DARK)
    if n == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle(f'PSP Recovery  —  top {n} connections by |C|',
                 color='white', fontsize=14, y=0.98)

    for ci, f in enumerate(fits[:n]):
        c    = PAL_E if f.excitatory else PAL_I
        t_ms = f.t * 1000

        # ── Row 0: observed response vs model ────────────────────────────────
        ax = axes[0, ci]
        ax.set_facecolor(DARK)
        ax.plot(t_ms, f.response_trace, color='#888', lw=1.5,
                alpha=0.9, label='observed')
        ax.plot(t_ms, f.model_trace,    color=c,      lw=2.5,
                label='model')
        ax.axvline(0, color='#aaa', lw=0.8, ls=':')
        ax.axhline(0, color='#444', lw=0.5)
        ax.set_title(
            f'{f.source_unit}→{f.target_unit}  '
            f'{"E" if f.excitatory else "I"}\n'
            f'C={f.conn_strength:.2f}  R²={f.r_squared:.2f}',
            color=c, fontsize=11)
        ax.set_xlabel('Time (ms)', color='white', fontsize=10)
        if ci == 0:
            ax.set_ylabel('ΔF/F', color='white', fontsize=10)
            ax.legend(facecolor=DARK, labelcolor='white',
                      fontsize=9, framealpha=0.5)
        ax.tick_params(colors='white', labelsize=9)
        for sp in ax.spines.values(): sp.set_color('#555')

        # ── Row 1: fitted PSP shape ───────────────────────────────────────────
        ax2 = axes[1, ci]
        ax2.set_facecolor(DARK)
        ax2.fill_between(t_ms, f.psp_trace, alpha=0.25, color=c)
        ax2.plot(t_ms, f.psp_trace, color=c, lw=2.5)
        ax2.axvline(0, color='#aaa', lw=0.8, ls=':')
        ax2.axhline(0, color='#444', lw=0.5)

        tr_ms = f.tau_rise_s  * 1000
        td_ms = f.tau_decay_s * 1000
        ax2.axvline(tr_ms, color='#ffd43b', lw=1.2, ls='--', alpha=0.8)
        ax2.axvline(td_ms, color='#74c0fc', lw=1.2, ls='--', alpha=0.8)
        ax2.set_title(
            f'τ_rise={tr_ms:.0f}ms  τ_decay={td_ms:.0f}ms\n'
            f'A={f.amplitude:.3f}  n={f.n_trials} trials',
            color='white', fontsize=11)
        ax2.set_xlabel('Time (ms)', color='white', fontsize=10)
        if ci == 0:
            ax2.set_ylabel('PSP (norm)', color='white', fontsize=10)
        ax2.tick_params(colors='white', labelsize=9)
        ax2.set_xlim(t_ms[0], min(t_ms[-1], 600))
        for sp in ax2.spines.values(): sp.set_color('#555')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.show()
    if save_path:
        print(f"Saved {save_path}")
