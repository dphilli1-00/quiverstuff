"""
htb/pipeline.py
───────────────
Two-stage pipeline: network recovery → prior-informed PSP measurement.

Stage 1 — Network recovery
──────────────────────────
Run a Hadamard sweep optimised purely for F1.  Output: connectivity
matrix C (n_units × n_units) and the unit spatial layout.

Stage 2 — Prior-informed PSP measurement
─────────────────────────────────────────
Use the sparsity structure of C from Stage 1 to design efficient
stimulation patterns for PSP recovery.

Key insight: Stage 1 tells you which entries of C are zero.  For a given
target unit j, only stimulate its known incoming sources — the k units
where C[i, j] != 0.  Design a small k-pattern experiment over those k
sources (simplex or single-source depending on k), then fit PSP models
by regressing the target response against the known source drive.

Speedup vs naive single-source:
  Naive:  n_units trials per target × n_targets → O(n²) trials
  Prior:  k patterns per target × n_targets     → O(k·n) trials
  For k=3, n=20:  60 vs 400 trials (6.7×)

Why two separate protocols?
  Network recovery: long stim_dur → strong Ca signal → high F1
  PSP recovery:     stim_dur ≪ τ_ca_rise → PSP shape not smeared
  These are incompatible.  Separate protocols, separate runs.

Usage
─────
  from htb import (BioParams, MultiScaleHadamardMask, Simulator,
                   PipelineConfig, ConnectivityPipeline,
                   recommended_block_sizes)

  bio    = BioParams(...)
  scales = recommended_block_sizes(bio)
  mask   = MultiScaleHadamardMask(bio.N_px_x, bio.N_px_y, block_sizes=scales)
  sim    = Simulator(bio, mask)

  cfg    = PipelineConfig(total_time_budget_s=600)
  pipe   = ConnectivityPipeline(sim)
  result = pipe.run(cfg, seed=42)

  print(f"F1={result['f1']:.3f}  PSP fits={len(result['psps'])}")
  from htb import summarise_psps, plot_psps
  summarise_psps(result['psps'])
  plot_psps(result['psps'])
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import matplotlib.pyplot as plt

from htb.params    import BioParams
from htb.protocol  import StimProtocol
from htb.simulator import (Simulator, _sim_kernel, _build_r_light, _warmup)
from htb.analysis  import ProtocolOptimizer, OptimizeConfig
from htb.psp       import (PSPFit, _biexp, _forward_model, _unit_weights,
                            fit_psps, summarise_psps, plot_psps)

warnings.filterwarnings('ignore')

DARK = '#121215'


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PipelineConfig:
    """
    Parameters
    ──────────
    total_time_budget_s  : total experiment time across both stages (seconds)
    stage1_fraction      : fraction of budget for network recovery (default 0.6)
    f1_target            : F1 target for stage-1 optimiser
    min_conn_strength    : |C[i,j]| / max(|C|) threshold — connections below
                           this are treated as zero (not measured in stage 2)
    psp_reps             : stimulus repetitions per pattern in stage 2
    psp_stim_dur_s       : stage-2 stim duration. None → 0.5 × tau_ca_rise
    psp_stim_power_mw    : stage-2 illumination power. None → stage-1 power
    psp_isi_s            : stage-2 ISI. None → 5 × tau_ca_decay (full recovery)
    psp_window_s         : temporal response window for PSP fitting (seconds)
    n_optuna_trials      : Bayesian trials per study in stage-1 optimiser
    n_parallel_studies   : parallel studies in stage-1 optimiser
    n_jobs               : CPU threads
    """
    total_time_budget_s : float = 600.0
    stage1_fraction     : float = 0.60
    f1_target           : float = 0.85
    min_conn_strength   : float = 0.10
    psp_reps            : int   = 20
    psp_stim_dur_s      : Optional[float] = None
    psp_stim_power_mw   : Optional[float] = None
    psp_isi_s           : Optional[float] = None
    psp_window_s        : float = 1.5
    n_optuna_trials     : int   = 25
    n_parallel_studies  : int   = 4
    n_jobs              : int   = 8

    def stage1_budget(self) -> float:
        return self.total_time_budget_s * self.stage1_fraction

    def stage2_budget(self) -> float:
        return self.total_time_budget_s * (1.0 - self.stage1_fraction)

    def resolve_psp_protocol(self, bio: BioParams,
                              stage1_proto: StimProtocol) -> StimProtocol:
        """Build the Stage-2 PSP protocol from config + bio + stage-1 result."""
        dur = self.psp_stim_dur_s  or (0.5 * bio.tau_ca_rise)
        pwr = self.psp_stim_power_mw or stage1_proto.illumination_power_mw
        isi = self.psp_isi_s       or (5.0 * bio.tau_ca_decay)
        return StimProtocol(
            stim_dur              = dur,
            stim_min_isi          = isi,
            illumination_power_mw = pwr,
            n_pulses              = 1,
            pulse_width_frac      = 1.0,
            intensity_start       = 1.0,
            intensity_end         = 1.0,
            pre_stim_quiet_s      = 0.0,
        )


# ══════════════════════════════════════════════════════════════════════════════
# UNIT → CELL MAPPING  (works for all mask types)
# ══════════════════════════════════════════════════════════════════════════════

def _cells_in_unit(unit_idx: int, mask_result, N_cells: int) -> List[int]:
    """Return cell indices belonging to a given unit (block or cell-level)."""
    extras = mask_result.extras

    if 'scales' in extras:
        sc        = extras['scales'][2]
        occ       = sc['occ_blocks']
        cell_blk  = sc['cell_block']
        target_b  = occ[unit_idx]
        return [ci for ci in range(N_cells) if cell_blk[ci] == target_b]

    if 'cell_block' in extras:
        occ       = extras['occ_blocks']
        cell_blk  = extras['cell_block']
        target_b  = occ[unit_idx]
        return [ci for ci in range(N_cells) if cell_blk[ci] == target_b]

    # Cell-level mask
    return [unit_idx]


# ══════════════════════════════════════════════════════════════════════════════
# STAGE-2 SIMULATION  (prior-informed targeted stimulation)
# ══════════════════════════════════════════════════════════════════════════════

def _run_targeted_sim(bio: BioParams,
                       cx: np.ndarray, cy: np.ndarray,
                       W: np.ndarray,
                       mask_result,
                       source_units: List[int],
                       protocol: StimProtocol,
                       n_reps: int,
                       seed: int):
    """
    Run a targeted stimulation experiment over a specific set of source units.

    Patterns are designed over source_units only — a small simplex design
    that keeps each source OFF in roughly half the patterns.  This allows
    PSP fitting by regressing the target's response against the known source
    drive patterns.

    Parameters
    ──────────
    source_units : list of unit indices to stimulate (from Stage-1 C matrix)
    n_reps       : repetitions of each pattern

    Returns
    ───────
    F_dff        : (N_cells, N_t) full fluorescence traces
    stim_onsets  : (n_trials,) stimulus onset times (s)
    pattern_seq  : (n_trials,) pattern index per trial
    sp_units     : (len(source_units), n_patterns) binary stim indicator
    """
    _warmup()
    N  = len(cx)
    dt = bio.dt
    k  = len(source_units)

    # ── Pattern design ────────────────────────────────────────────────────────
    # For k=1: single pattern (source ON every trial — direct measurement)
    # For k≥2: simplex design over k sources — k+1 patterns, each source OFF
    #          in ~half the patterns.  Balanced, minimal pattern count.
    if k == 1:
        # Single source — one pattern, all trials identical
        n_patterns = 1
        sp_units   = np.ones((1, 1), dtype=np.float32)   # (k, NP)
    else:
        # Simplex over k sources: k+1 patterns
        n_patterns = k + 1
        rng_d      = np.random.default_rng(seed + 99)
        G          = rng_d.standard_normal((k, n_patterns))
        Q, _       = np.linalg.qr(G) if n_patterns <= k else \
                     (np.linalg.qr(G[:, :k])[0], None)
        V          = np.empty((k, n_patterns))
        V[:, :min(k, n_patterns)] = Q[:, :min(k, n_patterns)]
        if n_patterns > k:
            for j in range(k, n_patterns):
                v        = rng_d.standard_normal(k)
                V[:, j]  = v / (np.linalg.norm(v) + 1e-12)
        V         -= V.mean(axis=1, keepdims=True)
        half       = max(1, k // 2)
        sp_units   = np.zeros((k, n_patterns), dtype=np.float32)
        for p in range(n_patterns):
            col    = V[:, p] + rng_d.standard_normal(k) * 1e-9
            top    = np.argpartition(col, -half)[-half:]
            sp_units[top, p] = 1.0

    # ── Cell-level stim profile  (N_cells, n_patterns) ───────────────────────
    stim_profile = np.zeros((N, n_patterns), dtype=np.float32)
    for ui, unit in enumerate(source_units):
        cells = _cells_in_unit(unit, mask_result, N)
        for ci in cells:
            stim_profile[ci, :] = np.maximum(stim_profile[ci, :],
                                              sp_units[ui, :])

    # ── Trial sequence ────────────────────────────────────────────────────────
    rng2        = np.random.default_rng(seed + 1)
    pattern_seq = np.concatenate(
        [rng2.permutation(n_patterns) for _ in range(n_reps)])
    n_trials    = len(pattern_seq)
    stim_onsets = np.arange(1, n_trials + 1) * protocol.stim_min_isi
    T           = stim_onsets[-1] + protocol.stim_dur + 2.0
    N_t         = int(round(T / dt)) + 1
    onset_idx   = np.round(stim_onsets / dt).astype(np.int64)

    # ── Light drive ───────────────────────────────────────────────────────────
    stim_wave  = protocol.build_vector(dt)
    r_stim_max = protocol.illumination_power_mw * bio.opsin_sensitivity_hz_per_mw
    r_light    = np.zeros((N, N_t), dtype=np.float32)
    _build_r_light(r_light, onset_idx, pattern_seq.astype(np.int64),
                   stim_profile, stim_wave,
                   float(r_stim_max), N, N_t, len(stim_wave), n_trials)

    # ── Network edges ─────────────────────────────────────────────────────────
    pre_e, post_e = np.where(W != 0)
    w_e           = W[pre_e, post_e]
    D_st = np.round(
        np.random.default_rng(seed + 5).uniform(
            bio.syn_delay_min, bio.syn_delay_max, (N, N)) / dt
    ).astype(int)
    D_st[W == 0] = 0
    del_e = D_st[pre_e, post_e]

    af  = np.float32(np.exp(-dt / bio.tau_ca_rise))
    as_ = np.float32(np.exp(-dt / bio.tau_ca_decay))
    ay  = np.float32(np.exp(-dt / bio.tau_syn))
    max_delay = int(del_e.max()) + 2 if len(del_e) > 0 else 2

    rng3       = np.random.default_rng(seed + 7)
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

    # ── Neuropil ──────────────────────────────────────────────────────────────
    if bio.neuropil_r > 0:
        dx   = cx[:, None] - cx[None, :]
        dy   = cy[:, None] - cy[None, :]
        W_np = np.exp(-(dx**2 + dy**2) / (2 * bio.neuropil_radius_px**2))
        np.fill_diagonal(W_np, 0)
        W_np /= W_np.sum(axis=1, keepdims=True).clip(1e-9)
        F_neuropil = W_np @ F_traces.astype(np.float64)
        F_traces   = (F_traces + bio.neuropil_r * F_neuropil).astype(np.float32)

    F_dff = (F_traces.astype(np.float64) - bio.F_baseline) / bio.F_baseline
    return F_dff, stim_onsets, pattern_seq.astype(np.int64), sp_units


# ══════════════════════════════════════════════════════════════════════════════
# STAGE-2 PSP FITTING  (per-target, prior-informed)
# ══════════════════════════════════════════════════════════════════════════════

def _fit_psp_targeted(tgt_unit: int, src_unit: int,
                       conn_strength: float,
                       F_dff: np.ndarray,
                       stim_onsets: np.ndarray,
                       pattern_seq: np.ndarray,
                       sp_units: np.ndarray,   # (k, n_patterns)
                       src_idx_in_group: int,   # index of src within sp_units
                       mask_result,
                       bio: BioParams,
                       protocol: StimProtocol,
                       window_s: float) -> Optional[PSPFit]:
    """
    Fit a single PSP for src_unit → tgt_unit using targeted stimulation data.

    For each trial where src was ON and tgt was OFF (from prior):
      - Extract tgt temporal response in [0, window_s] after stim onset
      - Average across trials
      - Fit forward model

    The tgt signal is the aggregate of cells in tgt_unit (unit average).
    """
    import warnings
    from scipy.optimize import curve_fit

    N     = F_dff.shape[0]
    dt    = bio.dt
    N_t   = F_dff.shape[1]
    n_win = int(round(window_s / dt))
    n_bas = int(round(0.15 / dt))
    t     = np.arange(n_win) * dt

    # Target unit fluorescence: average of cells in tgt block
    tgt_cells = _cells_in_unit(tgt_unit, mask_result, N)
    if not tgt_cells:
        return None
    F_tgt = F_dff[tgt_cells, :].mean(axis=0)   # (N_t,)

    # Trials where src was ON and tgt block had no cells illuminated
    # tgt was OFF in trial k iff sp_units[:, pattern_seq[k]] has no cell
    # in tgt_unit set to 1.  Since we designed patterns over source_units
    # only, tgt is always OFF — every trial is usable.
    # Filter to trials where src was ON (sp_units[src_idx, pattern] == 1).
    good = [k for k in range(len(pattern_seq))
            if sp_units[src_idx_in_group, pattern_seq[k]] > 0]
    if len(good) < 3:
        return None

    # Extract and baseline-subtract response windows
    windows = []
    for k in good:
        t0  = int(round(stim_onsets[k] / dt))
        b_s = max(0, t0 - n_bas); b_e = t0
        w_e = min(N_t, t0 + n_win)
        if b_e <= b_s or w_e <= t0: continue
        baseline = F_tgt[b_s:b_e].mean()
        w        = F_tgt[t0:w_e] - baseline
        pad      = np.zeros(n_win)
        pad[:len(w)] = w
        windows.append(pad)

    if len(windows) < 3:
        return None
    mean_resp = np.array(windows).mean(axis=0)

    # Forward model fit
    stim_wave  = protocol.build_vector(dt)
    resp_scale = float(np.abs(mean_resp).max()) or 1e-3
    amp0       = resp_scale * (1.0 if mean_resp.mean() >= 0 else -1.0)
    p0         = [amp0,            0.010, 0.150]
    bounds     = ([-resp_scale*20, 0.002, 0.010],
                  [ resp_scale*20, 0.300, 3.000])

    def model_fn(_, amplitude, tau_rise, tau_decay):
        return _forward_model(t, stim_wave, dt,
                               bio.tau_ca_rise, bio.tau_ca_decay,
                               tau_rise, tau_decay, amplitude)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            popt, _ = curve_fit(model_fn, t, mean_resp, p0=p0,
                                bounds=bounds, maxfev=5000)
        amplitude, tau_rise, tau_decay = popt
        if tau_rise > tau_decay:
            tau_rise, tau_decay = tau_decay, tau_rise

        # Reject if bi-exponential collapsed (tau_rise ≈ tau_decay)
        # — means the two time constants are indistinguishable in the data
        if tau_decay < tau_rise * 2.0:
            return None

        predicted = model_fn(t, amplitude, tau_rise, tau_decay)
        ss_res = float(np.sum((mean_resp - predicted)**2))
        ss_tot = float(np.sum((mean_resp - mean_resp.mean())**2))
        r2     = 1.0 - ss_res / (ss_tot + 1e-12)

        tol      = 1e-4
        hit_tau  = (abs(tau_rise  - bounds[0][1]) < tol or
                    abs(tau_decay - bounds[0][2]) < tol or
                    abs(tau_rise  - bounds[1][1]) < tol or
                    abs(tau_decay - bounds[1][2]) < tol)
        if hit_tau:
            return None

        return PSPFit(
            source_unit    = src_unit,
            target_unit    = tgt_unit,
            conn_strength  = float(conn_strength),
            amplitude      = float(amplitude),
            tau_rise_s     = float(tau_rise),
            tau_decay_s    = float(tau_decay),
            excitatory     = conn_strength > 0,
            r_squared      = float(r2),
            n_trials       = len(windows),
            t              = t,
            psp_trace      = _biexp(t, tau_rise, tau_decay),
            response_trace = mean_resp.copy(),
            model_trace    = predicted,
        )
    except (RuntimeError, ValueError):
        return None


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class ConnectivityPipeline:
    """
    Two-stage pipeline: network recovery → prior-informed PSP measurement.
    """

    def __init__(self, sim: Simulator):
        self.sim = sim

    def run(self, cfg: PipelineConfig, seed: int = 42) -> dict:
        """
        Run both stages and return a unified result dict.

        Returns
        ───────
        dict with keys:
          C                  (n_units, n_units) connectivity matrix
          f1                 Stage-1 F1
          psps               list of PSPFit, sorted by |conn_strength|
          stage1_protocol    best StimProtocol from Stage 1
          stage2_protocol    PSP StimProtocol used in Stage 2
          stage1_result      SimResult from Stage 1
          time_stage1_s      wall time for Stage 1
          time_stage2_s      wall time for Stage 2
          n_connections      number of connections above threshold
          n_psp_fitted       number of PSPFit with R² > 0
        """
        bio = self.sim.bio

        # ── Stage 1 ───────────────────────────────────────────────────────────
        print(f"\n{'═'*68}")
        print(f"  STAGE 1 — Network recovery")
        print(f"  Budget: {cfg.stage1_budget():.0f}s of {cfg.total_time_budget_s:.0f}s total")
        print(f"{'═'*68}\n")

        t0_s1 = time.time()
        opt1  = ProtocolOptimizer(self.sim)
        opt1_cfg = OptimizeConfig(
            time_budget_s      = cfg.stage1_budget(),
            F1_target          = cfg.f1_target,
            n_optuna_trials    = cfg.n_optuna_trials,
            n_parallel_studies = cfg.n_parallel_studies,
            n_jobs             = cfg.n_jobs,
        )
        s1_out       = opt1.run(opt1_cfg)
        stage1_proto = s1_out['best_protocol']
        wall_s1      = time.time() - t0_s1

        # Run final simulation with trace storage to get cx, cy, W
        n_reps_s1 = max(2, int(cfg.stage1_budget() /
                                (stage1_proto.stim_min_isi *
                                 self.sim.mask.n_patterns_estimate(bio.N_cells))))
        s1_result = self.sim.run(stage1_proto, seed=seed,
                                  max_reps=n_reps_s1, store_traces=False)
        C  = self.sim.reconstruct(s1_result, n_reps=n_reps_s1)
        f1 = self.sim.compute_f1(s1_result, n_reps=n_reps_s1)
        np.fill_diagonal(C, 0)

        print(f"\nStage 1 complete: F1={f1:.3f}  wall={wall_s1:.0f}s")

        # ── Identify connections above threshold ───────────────────────────────
        thresh       = cfg.min_conn_strength * np.abs(C).max()
        conn_pairs   = [(int(i), int(j)) for i, j in zip(*np.where(np.abs(C) > thresh))
                        if i != j]
        n_connections = len(conn_pairs)

        print(f"\nDetected {n_connections} connections above "
              f"threshold ({cfg.min_conn_strength:.0%} of max)")

        # ── Stage 2 ───────────────────────────────────────────────────────────
        print(f"\n{'═'*68}")
        print(f"  STAGE 2 — Prior-informed PSP measurement")
        print(f"  Budget: {cfg.stage2_budget():.0f}s")
        print(f"{'═'*68}\n")

        stage2_proto = cfg.resolve_psp_protocol(bio, stage1_proto)
        print(f"PSP protocol: stim_dur={stage2_proto.stim_dur*1000:.1f}ms  "
              f"isi={stage2_proto.stim_min_isi:.2f}s  "
              f"power={stage2_proto.illumination_power_mw:.1f}mW/mm²")
        print(f"  (stim_dur = {stage2_proto.stim_dur/bio.tau_ca_rise:.1f}× τ_ca_rise — "
              f"{'good' if stage2_proto.stim_dur <= bio.tau_ca_rise else 'WARNING: long for PSP'})\n")

        # Group connections by target: target → [sources]
        target_to_sources: dict[int, list[int]] = {}
        for (src, tgt) in conn_pairs:
            target_to_sources.setdefault(tgt, []).append(src)

        # Estimate time per target group
        isi        = stage2_proto.stim_min_isi
        time_per_tgt = lambda srcs: (len(srcs) + 1) * cfg.psp_reps * isi
        total_est  = sum(time_per_tgt(srcs) for srcs in target_to_sources.values())

        print(f"Targets: {len(target_to_sources)}  "
              f"Estimated Stage-2 time: {total_est:.0f}s  "
              f"Budget: {cfg.stage2_budget():.0f}s")

        if total_est > cfg.stage2_budget() * 1.2:
            # Scale down reps to fit budget
            scale = cfg.stage2_budget() / total_est
            adj_reps = max(3, int(cfg.psp_reps * scale))
            print(f"  → Reducing reps {cfg.psp_reps} → {adj_reps} to fit budget")
        else:
            adj_reps = cfg.psp_reps

        # ── Run targeted simulations ───────────────────────────────────────────
        cx   = s1_result.cx
        cy   = s1_result.cy
        W    = s1_result.W_cell.astype(np.float32)
        mr   = s1_result.mask_result
        psps = []
        t0_s2 = time.time()

        for tgt, sources in sorted(target_to_sources.items()):
            print(f"  tgt={tgt:3d}  sources={sources}  "
                  f"patterns={len(sources)+1}  reps={adj_reps}", flush=True)

            F_dff, onsets, pseq, sp_u = _run_targeted_sim(
                bio, cx, cy, W, mr,
                source_units = sources,
                protocol     = stage2_proto,
                n_reps       = adj_reps,
                seed         = seed + tgt,
            )

            for src_idx, src in enumerate(sources):
                fit = _fit_psp_targeted(
                    tgt_unit         = tgt,
                    src_unit         = src,
                    conn_strength    = float(C[src, tgt]),
                    F_dff            = F_dff,
                    stim_onsets      = onsets,
                    pattern_seq      = pseq,
                    sp_units         = sp_u,
                    src_idx_in_group = src_idx,
                    mask_result      = mr,
                    bio              = bio,
                    protocol         = stage2_proto,
                    window_s         = cfg.psp_window_s,
                )
                if fit is not None:
                    psps.append(fit)

        wall_s2 = time.time() - t0_s2
        psps.sort(key=lambda p: abs(p.conn_strength), reverse=True)

        # ── Summary ───────────────────────────────────────────────────────────
        good_psps = [p for p in psps if p.r_squared > 0.3]
        print(f"\nStage 2 complete: {len(psps)} fits attempted  "
              f"{len(good_psps)} good (R²>0.3)  wall={wall_s2:.0f}s")

        self._print_summary(f1, C, psps, cfg, wall_s1, wall_s2)

        return dict(
            C                = C,
            f1               = f1,
            psps             = psps,
            stage1_protocol  = stage1_proto,
            stage2_protocol  = stage2_proto,
            stage1_result    = s1_result,
            time_stage1_s    = wall_s1,
            time_stage2_s    = wall_s2,
            n_connections    = n_connections,
            n_psp_fitted     = len(psps),
        )

    def _print_summary(self, f1, C, psps, cfg, wall_s1, wall_s2):
        good = [p for p in psps if p.r_squared > 0.3]
        print(f"\n{'═'*68}")
        print(f"  PIPELINE RESULT")
        print(f"{'═'*68}")
        print(f"  Stage 1  F1:          {f1:.3f}  "
              f"({'OK' if f1 >= cfg.f1_target else '--'})  "
              f"wall={wall_s1:.0f}s")
        print(f"  Stage 2  PSP fits:    {len(psps)} total  "
        
              f"{len(good)} good (R²>0.3)  wall={wall_s2:.0f}s")
        print(f"  Total wall time:      {wall_s1+wall_s2:.0f}s  "
              f"budget={cfg.total_time_budget_s:.0f}s")
        if good:
            r2s = [p.r_squared for p in good]
            trs = [p.tau_rise_s  * 1000 for p in good]
            tds = [p.tau_decay_s * 1000 for p in good]
            print(f"\n  PSP summary (R²>0.3):")
            print(f"    R²:      mean={np.mean(r2s):.3f}  "
                  f"min={np.min(r2s):.3f}  max={np.max(r2s):.3f}")
            print(f"    τ_rise:  mean={np.mean(trs):.1f}ms  "
                  f"range=[{np.min(trs):.1f}, {np.max(trs):.1f}]ms")
            print(f"    τ_decay: mean={np.mean(tds):.1f}ms  "
                  f"range=[{np.min(tds):.1f}, {np.max(tds):.1f}]ms")
        print(f"{'═'*68}\n")
        
