"""
hadamard/simulator.py
─────────────────────
SimResult  — typed container returned by Simulator.run()
Simulator  — network physics; delegates all mask logic to a StimMask

Also contains the JIT kernels (_sim_kernel, _build_r_light) — kept here
so numba can cache them at the module level between runs.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np

from htb.params   import BioParams, AnalysisConfig
from htb.protocol import StimProtocol
from htb.masks    import StimMask, MaskResult

warnings.filterwarnings('ignore')

try:
    from numba import njit
    _NUMBA = True
except ImportError:
    _NUMBA = False
    print("WARNING: numba not installed — simulation will be slow.")


# ── JIT kernels ───────────────────────────────────────────────────────────────

if _NUMBA:
    @njit(cache=True, fastmath=True)
    def _sim_kernel(r_light, pre_e, post_e, w_e, del_e,
                    af, as_, ay, dt, r_spont, F_baseline, dF_F_max,
                    noise_sigma, rand_spike, rand_noise, N, N_t, max_delay):
        F_traces  = np.empty((N, N_t), dtype=np.float32)
        Ca_fast   = np.zeros(N, dtype=np.float32)
        Ca_slow   = np.zeros(N, dtype=np.float32)
        syn_in    = np.zeros(N, dtype=np.float32)
        spike_buf = np.zeros((N, max_delay), dtype=np.bool_)
        n_edges   = len(pre_e)
        for ti in range(N_t):
            if n_edges > 0:
                syn_drive = np.zeros(N, dtype=np.float32)
                for ei in range(n_edges):
                    if spike_buf[pre_e[ei], (ti-del_e[ei]-1)%max_delay]:
                        syn_drive[post_e[ei]] += w_e[ei]
                syn_in = syn_in * ay + syn_drive
            for ci in range(N):
                r_tot = r_spont + r_light[ci, ti] + syn_in[ci]
                prob  = min(0.95, max(0.0, 1.0 - np.exp(-r_tot * dt)))
                fired = rand_spike[ci, ti] < prob
                spike_buf[ci, ti % max_delay] = fired
                Ca_fast[ci] = Ca_fast[ci] * af + fired
                Ca_slow[ci] = Ca_slow[ci] * as_ + fired
                Ca = max(Ca_slow[ci] - Ca_fast[ci], 0.0)
                F_traces[ci, ti] = (F_baseline + dF_F_max*Ca +
                                    noise_sigma*rand_noise[ci, ti])
        return F_traces

    @njit(cache=True, fastmath=True)
    def _build_r_light(r_light, onset_idx, pattern_seq, stim_profile,
                       stim_wave, r_stim_max, N, N_t, n_wave, n_trials):
        for k in range(n_trials):
            i0 = onset_idx[k]; i1 = min(i0+n_wave, N_t); pp = pattern_seq[k]
            for ti in range(i0, i1):
                amp = stim_wave[ti-i0] * r_stim_max
                if amp > 0.0:
                    for ci in range(N):
                        r_light[ci, ti] += stim_profile[ci, pp] * amp
else:
    def _sim_kernel(r_light, pre_e, post_e, w_e, del_e,
                    af, as_, ay, dt, r_spont, F_baseline, dF_F_max,
                    noise_sigma, rand_spike, rand_noise, N, N_t, max_delay):
        F_traces  = np.zeros((N, N_t), dtype=np.float32)
        Ca_fast   = np.zeros(N, dtype=np.float32)
        Ca_slow   = np.zeros(N, dtype=np.float32)
        syn_in    = np.zeros(N, dtype=np.float32)
        spike_buf = np.zeros((N, max_delay), dtype=np.bool_)
        n_edges   = len(pre_e)
        for ti in range(N_t):
            if n_edges > 0:
                buf_idx   = (ti - del_e - 1) % max_delay
                syn_drive = np.zeros(N, dtype=np.float32)
                np.add.at(syn_drive, post_e, w_e * spike_buf[pre_e, buf_idx])
                syn_in = syn_in * ay + syn_drive
            r_tot = r_spont + r_light[:, ti] + syn_in
            fired = rand_spike[:, ti] < np.clip(1-np.exp(-r_tot*dt), 0, 0.95)
            spike_buf[:, ti % max_delay] = fired
            Ca_fast = Ca_fast*af + fired; Ca_slow = Ca_slow*as_ + fired
            Ca = np.maximum(Ca_slow - Ca_fast, 0.0)
            F_traces[:, ti] = (F_baseline + dF_F_max*Ca +
                                noise_sigma*rand_noise[:, ti])
        return F_traces

    def _build_r_light(r_light, onset_idx, pattern_seq, stim_profile,
                       stim_wave, r_stim_max, N, N_t, n_wave, n_trials):
        for k in range(n_trials):
            i0 = onset_idx[k]; i1 = min(i0+n_wave, N_t)
            if i1 > i0:
                r_light[:, i0:i1] += r_stim_max * np.outer(
                    stim_profile[:, pattern_seq[k]].astype(np.float32),
                    stim_wave[:i1-i0])


_WARMED = False
def _warmup():
    global _WARMED
    if not _NUMBA or _WARMED: return
    print("Warming up Numba JIT (~10s)...", flush=True)
    N_w = 5; N_t_w = 100
    rl = np.zeros((N_w, N_t_w), dtype=np.float32)
    _sim_kernel(rl,
                np.array([0], dtype=np.int64), np.array([1], dtype=np.int64),
                np.array([0.1], dtype=np.float32), np.array([2], dtype=np.int64),
                np.float32(0.9), np.float32(0.9), np.float32(0.9), 0.002,
                0.0, 1.0, 2.5, 0.03,
                np.random.rand(N_w, N_t_w).astype(np.float32),
                np.random.randn(N_w, N_t_w).astype(np.float32), N_w, N_t_w, 5)
    _build_r_light(rl,
                   np.array([5, 20, 35], dtype=np.int64),
                   np.array([0, 1, 2],   dtype=np.int64),
                   np.ones((N_w, 4),     dtype=np.float32),
                   np.ones(10,           dtype=np.float32),
                   100.0, N_w, N_t_w, 10, 3)
    _WARMED = True; print("Numba ready.\n", flush=True)


# ── SimResult ─────────────────────────────────────────────────────────────────

@dataclass
class SimResult:
    """Generic container returned by Simulator.run(). Mask-agnostic."""
    R_unit_trials: np.ndarray          # (n_trials, n_units)
    pattern_seq:   np.ndarray          # (n_trials,)
    N_patterns:    int
    W_unit_true:   np.ndarray          # (n_units, n_units) bool — any connection
    W_unit_weights: np.ndarray         # (n_units, n_units) float — mean block weights
    n_units:       int
    mask_result:   MaskResult
    # Cell-level state — needed for multi-scale and PSP analysis
    cx:            np.ndarray          # (N_cells,) x positions (pixels)
    cy:            np.ndarray          # (N_cells,) y positions (pixels)
    W_cell:        np.ndarray          # (N_cells, N_cells) float
    stim_onsets:   np.ndarray          # (n_trials,) seconds — always stored
    stim_dur:      float               # stimulus duration (s) — always stored
    # Optional — only populated when store_traces=True
    F_dff:         np.ndarray = None   # (N_cells, N_t) — full dF/F traces


# ── Simulator ─────────────────────────────────────────────────────────────────

class Simulator:
    """
    Owns the neural network physics. Delegates all mask logic to a StimMask.

    Responsibilities:
      - Build a random E/I network from BioParams
      - Drive cells through the mask's stim_profile
      - Run the biophysical simulation (JIT if numba available)
      - Apply neuropil contamination
      - Call mask.extract_responses() and mask.ground_truth()

    Not responsible for:
      - How cells are grouped / stimulated   → StimMask
      - How connectivity is recovered        → StimMask
      - Protocol search                      → ProtocolOptimizer
      - Statistics across preps              → PrepVariability etc.
    """

    def __init__(self, bio: BioParams, mask: StimMask,
                 analysis: Optional[AnalysisConfig] = None):
        self.bio      = bio
        self.mask     = mask
        self.analysis = analysis or AnalysisConfig.from_bio(bio)
        _warmup()

    def __repr__(self) -> str:
        return (f"Simulator(N_cells={self.bio.N_cells}  mask={self.mask}  "
                f"analysis=[{self.analysis.early_start_s:.2f},"
                f"{self.analysis.early_end_s:.2f}]s)")

    def run(self, protocol: StimProtocol, seed: int, max_reps: int,
            store_traces: bool = False) -> SimResult:
        """
        Build network → ask mask for patterns → simulate → ask mask for responses.
        """
        bio = self.bio; dt = bio.dt; N = bio.N_cells

        # ── Network ──────────────────────────────────────────────────────────
        rng = np.random.default_rng(seed)
        cx  = rng.uniform(0, bio.N_px_x, N)
        cy  = rng.uniform(0, bio.N_px_y, N)
        is_excit = rng.random(N) < bio.frac_excit

        W = np.zeros((N, N), dtype=np.float32)
        conn_mask = rng.random((N, N)) < bio.conn_prob
        np.fill_diagonal(conn_mask, False)
        exc_m = conn_mask & is_excit[:, None]
        inh_m = conn_mask & ~is_excit[:, None]
        W[exc_m] = (bio.w_excit_mean *
            (1 + bio.w_std_frac * rng.standard_normal(exc_m.sum()))
            ).clip(0).astype(np.float32)
        W[inh_m] = (-bio.w_inhib_mean *
            (1 + bio.w_std_frac * rng.standard_normal(inh_m.sum()))
            ).clip(None, 0).astype(np.float32)

        if not np.any(W != 0):
            raise ValueError("No synaptic edges — check conn_prob and N_cells")

        pre_e, post_e = np.where(W != 0)
        w_e   = W[pre_e, post_e]
        D_st  = np.round(
            rng.uniform(bio.syn_delay_min, bio.syn_delay_max, (N, N)) / dt
        ).astype(int)
        D_st[W == 0] = 0
        del_e = D_st[pre_e, post_e]

        # ── Mask: unit assignment + pattern matrix ────────────────────────────
        mask_result  = self.mask.build(cx, cy, bio, rng)
        stim_profile = mask_result.stim_profile

        # ── Trial sequence ────────────────────────────────────────────────────
        NP   = mask_result.N_patterns
        rng2 = np.random.default_rng(seed + 1)
        pattern_seq = np.concatenate(
            [rng2.permutation(NP) for _ in range(max_reps)])
        n_trials    = len(pattern_seq)
        stim_onsets = np.arange(1, n_trials+1) * protocol.stim_min_isi
        T           = stim_onsets[-1] + protocol.stim_dur + 2.0
        N_t         = int(round(T / dt)) + 1
        onset_idx   = np.round(stim_onsets / dt).astype(np.int64)

        # ── Light drive ───────────────────────────────────────────────────────
        stim_wave  = protocol.build_vector(dt)
        r_stim_max = protocol.illumination_power_mw * bio.opsin_sensitivity_hz_per_mw
        r_light    = np.zeros((N, N_t), dtype=np.float32)
        _build_r_light(r_light, onset_idx, pattern_seq.astype(np.int64),
                       stim_profile.astype(np.float32), stim_wave,
                       float(r_stim_max), N, N_t, len(stim_wave), n_trials)

        # ── Neural simulation ─────────────────────────────────────────────────
        af  = np.float32(np.exp(-dt / bio.tau_ca_rise))
        as_ = np.float32(np.exp(-dt / bio.tau_ca_decay))
        ay  = np.float32(np.exp(-dt / bio.tau_syn))
        max_delay  = int(del_e.max()) + 2 if len(del_e) > 0 else 2
        rng3       = np.random.default_rng(seed + 2)
        rand_spike = rng3.random((N, N_t), dtype=np.float32)
        rand_noise = rng3.standard_normal((N, N_t)).astype(np.float32)
        F_traces = _sim_kernel(
            r_light,
            pre_e.astype(np.int64), post_e.astype(np.int64),
            w_e.astype(np.float32), del_e.astype(np.int64),
            af, as_, ay, dt,
            float(bio.r_spont), float(bio.F_baseline),
            float(bio.dF_F_max), float(bio.noise_sigma),
            rand_spike, rand_noise, N, N_t, max_delay)

        # ── Neuropil contamination ────────────────────────────────────────────
        if bio.neuropil_r > 0:
            dx   = cx[:, None] - cx[None, :]
            dy   = cy[:, None] - cy[None, :]
            W_np = np.exp(-(dx**2 + dy**2) / (2 * bio.neuropil_radius_px**2))
            np.fill_diagonal(W_np, 0)
            W_np /= W_np.sum(axis=1, keepdims=True).clip(1e-9)
            F_neuropil = W_np @ F_traces.astype(np.float64)
            F_traces   = (F_traces.astype(np.float64) +
                          bio.neuropil_r * F_neuropil).astype(np.float32)

        F_dff = (F_traces.astype(np.float64) - bio.F_baseline) / bio.F_baseline

        # ── Mask: responses + ground truth ────────────────────────────────────
        R_unit_trials = self.mask.extract_responses(
            F_dff, stim_onsets, pattern_seq, protocol.stim_dur,
            mask_result, self.analysis, dt)

        W_unit_true    = self.mask.ground_truth(W, cx, cy, mask_result)
        W_unit_weights = self.mask.ground_truth_weights(W, cx, cy, mask_result)

        return SimResult(R_unit_trials=R_unit_trials,
                         pattern_seq=pattern_seq,
                         N_patterns=NP,
                         W_unit_true=W_unit_true,
                         W_unit_weights=W_unit_weights,
                         n_units=mask_result.n_units,
                         mask_result=mask_result,
                         cx=cx, cy=cy,
                         W_cell=W,
                         stim_onsets=stim_onsets,
                         stim_dur=protocol.stim_dur,
                         F_dff=F_dff if store_traces else None)

    def reconstruct(self, result: SimResult, n_reps: int) -> np.ndarray:
        return self.mask.reconstruct(result.R_unit_trials,
                                     result.pattern_seq,
                                     result.mask_result, n_reps)

    def compute_f1(self, result: SimResult, n_reps: int) -> float:
        C = self.reconstruct(result, n_reps)
        return self.mask.compute_f1(C, result.W_unit_true)

    def compute_score(self, result: SimResult, n_reps: int) -> dict:
        """
        Compute composite weight-correlation + E/I F1 score.
        Returns the full score dict from StimMask.compute_score().
        """
        C = self.reconstruct(result, n_reps)
        return self.mask.compute_score(C, result.W_unit_weights)

    def evaluate(self, protocol: StimProtocol, seed: int,
                 time_budget_s: float) -> dict:
        """
        Run one simulation and return the composite score dict.
        Returns {'score': 0.0, ...} on failure.
        """
        try:
            td  = protocol.stim_dur + protocol.stim_min_isi
            est = self.mask.n_patterns_estimate(self.bio.N_cells)
            mrx = max(1, int(time_budget_s / (est * td)))
            res = self.run(protocol, seed, mrx)
            nr  = max(1, min(mrx, int(time_budget_s / (res.N_patterns * td))))
            return self.compute_score(res, nr)
        except Exception:
            return dict(score=0.0, weight_corr=0.0,
                        E_f1=0.0, E_precision=0.0, E_recall=0.0,
                        I_f1=0.0, I_precision=0.0, I_recall=0.0,
                        true_E=0, true_I=0)
