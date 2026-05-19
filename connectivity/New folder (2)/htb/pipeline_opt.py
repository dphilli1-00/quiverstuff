"""
htb/pipeline_opt.py
────────────────────
Joint optimisation of the two-stage connectivity + PSP pipeline.

Finds the combination of Stage-1 and Stage-2 protocols, and the time
split between them, that maximises:

  score = f1_weight × F1  +  psp_weight × psp_score

where psp_score accounts for both temporal resolution (stim_dur vs τ_ca_rise)
and SNR (power, reps, ISI).

Why not optimise Stage 2 by simulation?
────────────────────────────────────────
Running the full two-stage pipeline for each Optuna trial would take hours.
Instead we evaluate Stage 1 by simulation (fast, same as ProtocolOptimizer)
and compute Stage 2 quality analytically from a signal model:

  temporal_res  = exp(-(stim_dur_s2 / τ_ca_rise)²)
                    → 1 when stim_dur ≪ τ_ca_rise  (PSP shape preserved)
                    → 0 when stim_dur ≫ τ_ca_rise  (PSP smeared)

  snr_per_rep   = power_s2 × stim_dur_s2 × opsin_sensitivity / noise_sigma
                    → more light = more spikes = more Ca signal

  n_reps        = time_s2 / (isi_s2 × (k̄ + 1))
                    → k̄ = mean detected incoming connections per target

  snr_total     = snr_per_rep × √n_reps      (averaging improves SNR as √N)

  psp_score     = clip(snr_total / snr_target, 0, 1) × temporal_res

The SNR model is intentionally approximate — it captures the key tradeoffs
without needing to run Stage 2 in each trial.  The final pipeline run uses
the real simulator for both stages.

Optimised variables
───────────────────
  Stage 1:  stim_dur, isi, power, n_pulses, pulse_width_frac,
            intensity_start, intensity_end, pre_stim_quiet_s
  Split:    time_s1_fraction  (→ time_s2 = total - time_s1)
  Stage 2:  psp_stim_dur, psp_isi, psp_power, psp_reps

Usage
─────
  from htb import (BioParams, MultiScaleHadamardMask, Simulator,
                   PipelineOptConfig, PipelineOptimizer,
                   recommended_block_sizes)

  bio    = BioParams(...)
  mask   = MultiScaleHadamardMask(...)
  sim    = Simulator(bio, mask)

  cfg    = PipelineOptConfig(total_time_budget_s=600)
  opt    = PipelineOptimizer(sim)
  result = opt.run(cfg)

  # Execute the best pipeline
  best   = opt.execute_best(result, seed=42)
  # best['C'], best['psps'], best['f1']
"""

from __future__ import annotations

import copy
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import optuna
from dataclasses import asdict

from htb.params    import BioParams
from htb.protocol  import StimProtocol
from htb.simulator import Simulator
from htb.pipeline  import PipelineConfig, ConnectivityPipeline
from htb.analysis  import ProtocolOptimizer      # for _print helpers

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

DARK = '#121215'


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PipelineOptConfig:
    """
    Configuration for joint pipeline optimisation.

    Objective
    ─────────
    score = f1_weight × F1  +  psp_weight × psp_score

    Time constraint
    ───────────────
    total_time_budget_s is a hard constraint.  The optimizer searches over
    time_s1_fraction ∈ [time_s1_min_fraction, time_s1_max_fraction].

    Parameters
    ──────────
    total_time_budget_s     : total experiment time (seconds)
    f1_weight               : weight for F1 in joint score (0–1)
    psp_weight              : weight for PSP score (0–1)
    f1_target               : F1 threshold printed in summary
    snr_target              : PSP SNR at which psp_score component = 1.0
                              (before temporal resolution penalty)
    min_conn_strength       : |C[i,j]|/max threshold for PSP measurement
    time_s1_min_fraction    : minimum fraction of budget for Stage 1
    time_s1_max_fraction    : maximum fraction of budget for Stage 1
    n_optuna_trials         : Bayesian trials per parallel study
    n_parallel_studies      : independent searches
    n_jobs                  : CPU threads
    rng_seeds               : evaluation seeds
    """
    total_time_budget_s  : float = 600.0
    f1_weight            : float = 0.50
    psp_weight           : float = 0.50
    f1_target            : float = 0.85
    snr_target           : float = 3.0    # achievable SNR target
    min_conn_strength    : float = 0.25
    time_s1_min_fraction : float = 0.30
    time_s1_max_fraction : float = 0.80
    n_optuna_trials      : int   = 30
    n_parallel_studies   : int   = 4
    n_jobs               : int   = 8
    rng_seeds: List[int] = field(
        default_factory=lambda: [7, 42, 123, 17, 99, 256])

    def __post_init__(self):
        total = self.f1_weight + self.psp_weight
        if abs(total - 1.0) > 0.01:
            self.f1_weight  /= total
            self.psp_weight /= total


# ══════════════════════════════════════════════════════════════════════════════
# PSP QUALITY PROXY  (analytical — no Stage-2 simulation needed per trial)
# ══════════════════════════════════════════════════════════════════════════════

def _psp_score_analytical(bio: BioParams,
                           psp_stim_dur: float,
                           psp_isi:      float,
                           psp_power:    float,
                           psp_reps:     int,
                           time_s2:      float,
                           k_mean:       float,
                           snr_target:   float) -> float:
    """
    Analytical PSP quality score given Stage-2 protocol parameters.

    Models the key physics without running a simulation:

      temporal_res  = exp(-(stim_dur / tau_ca_rise)²)
      drive_per_rep = power × opsin_sensitivity × stim_dur   (spikes/rep)
      snr_per_rep   = drive_per_rep / noise_sigma
      n_reps_fit    = time_s2 / (isi × (k_mean + 1))        (reps available)
      snr_avg       = snr_per_rep × sqrt(n_reps_fit)         (√N averaging)
      psp_score     = clip(snr_avg / snr_target, 0, 1) × temporal_res

    Parameters
    ──────────
    k_mean    : mean number of incoming connections per target (from Stage-1 C)
                If no Stage-1 result yet, use a prior estimate.
    time_s2   : time budget for Stage 2 (seconds)
    """
    # Temporal resolution penalty
    temporal_res = float(np.exp(-(psp_stim_dur / bio.tau_ca_rise) ** 2))

    # Drive per rep: spikes induced → Ca signal
    drive_per_rep = (psp_power * bio.opsin_sensitivity_hz_per_mw
                     * psp_stim_dur)              # Hz × s = spikes/rep

    # SNR per rep (relative to noise floor)
    snr_per_rep   = drive_per_rep * bio.dF_F_max / (bio.noise_sigma + 1e-9)

    # Reps available in Stage-2 budget
    # Each target needs (k_mean + 1) patterns, each pattern takes psp_isi seconds
    patterns_per_tgt = max(1.0, k_mean + 1.0)
    n_reps_avail     = time_s2 / (psp_isi * patterns_per_tgt)
    n_reps_avail     = max(1.0, min(float(psp_reps), n_reps_avail))

    # SNR after averaging (improves as √n_reps)
    snr_avg   = snr_per_rep * float(np.sqrt(n_reps_avail))
    snr_score = float(np.clip(snr_avg / snr_target, 0.0, 1.0))

    return snr_score * temporal_res


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════

class PipelineOptimizer:
    """
    Joint Bayesian optimisation of Stage-1 and Stage-2 protocols.
    """

    def __init__(self, sim: Simulator):
        self.sim = sim

    # ── Evaluation ────────────────────────────────────────────────────────────

    def _evaluate(self, s1_proto: StimProtocol,
                  time_s1: float, time_s2: float,
                  psp_stim_dur: float, psp_isi: float,
                  psp_power: float, psp_reps: int,
                  seed: int, cfg: PipelineOptConfig) -> tuple[float, float, float, dict]:
        """
        Returns (composite_score, psp_score, k_mean, score_dict).
        Stage 1 evaluated by simulation with compute_score().
        Stage 2 evaluated analytically.
        """
        bio    = self.sim.bio
        n_reps = max(1, int(time_s1 / (s1_proto.stim_min_isi *
                             self.sim.mask.n_patterns_estimate(bio.N_cells))))
        result     = self.sim.run(s1_proto, seed, max_reps=n_reps)
        score_dict = self.sim.compute_score(result, n_reps=n_reps)

        # k_mean from C for PSP time estimate
        C = self.sim.reconstruct(result, n_reps=n_reps)
        np.fill_diagonal(C, 0)
        thresh = cfg.min_conn_strength * np.abs(C).max() if np.abs(C).max() > 0 else 0
        in_deg = (np.abs(C) > thresh).sum(axis=0)
        k_mean = float(in_deg.mean()) if in_deg.sum() > 0 else 1.0

        psp_score = _psp_score_analytical(
            bio, psp_stim_dur, psp_isi, psp_power, psp_reps,
            time_s2, k_mean, cfg.snr_target)

        # Joint score: network recovery + PSP
        net_score = score_dict['score']   # weight_corr + E_f1 + I_f1 composite
        joint     = cfg.f1_weight * net_score + cfg.psp_weight * psp_score

        return joint, psp_score, k_mean, score_dict

    # ── Main search ───────────────────────────────────────────────────────────

    def run(self, cfg: PipelineOptConfig) -> dict:
        """
        Run the joint optimisation.

        Returns a result dict with:
          best_score           float
          best_f1              float
          best_psp_score       float
          best_s1_protocol     StimProtocol
          best_s1_time         float  (seconds)
          best_s2_time         float  (seconds)
          best_psp_stim_dur    float  (seconds)
          best_psp_isi         float  (seconds)
          best_psp_power       float  (mW/mm²)
          best_psp_reps        int
          all_trials           list
          studies              list
        """
        sim      = self.sim
        bio      = sim.bio
        analysis = sim.analysis
        budget   = cfg.total_time_budget_s

        # Stage-1 ISI bounds (must fit within the allocated time)
        pre_margin = abs(analysis.early_start_s) + 0.05
        min_isi_s1 = (0.005 + analysis.late_post_buf_s +
                      analysis.late_min_width_s + pre_margin)
        max_isi_s1 = budget * 0.8 / 31   # generous upper bound

        # Stage-2 stim_dur hard cap: must be ≤ 3 × tau_ca_rise for PSP
        psp_dur_max = min(0.200, 3.0 * bio.tau_ca_rise)
        psp_dur_min = max(0.002, bio.dt * 5)

        n_par = cfg.n_parallel_studies
        n_tr  = cfg.n_optuna_trials

        print(f"Pipeline optimisation:")
        print(f"  f1_weight={cfg.f1_weight:.2f}  psp_weight={cfg.psp_weight:.2f}")
        print(f"  budget={budget:.0f}s  "
              f"s1_fraction=[{cfg.time_s1_min_fraction:.2f}, "
              f"{cfg.time_s1_max_fraction:.2f}]")
        print(f"  PSP stim_dur=[{psp_dur_min*1000:.0f}, {psp_dur_max*1000:.0f}]ms  "
              f"(τ_ca_rise={bio.tau_ca_rise*1000:.0f}ms)")
        print(f"  {n_par} parallel studies × {n_tr} trials\n")

        t0      = time.time()
        studies = [None] * n_par
        best_global = [0.0]

        def one_study(idx):
            seed_r = cfg.rng_seeds[idx % len(cfg.rng_seeds)]
            study  = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(
                    n_startup_trials=12, seed=42 + idx * 97))
            best_local = [0.0]
            t_s = [time.time()]

            def objective(trial):
                # ── Stage-1 protocol ─────────────────────────────────────────
                sd  = trial.suggest_float('s1_stim_dur', 0.02, 2.0, log=True)
                isi = trial.suggest_float('s1_isi', max(0.3, min_isi_s1),
                                           max(max_isi_s1, min_isi_s1+0.1),
                                           log=True)
                pre = trial.suggest_float('s1_pre', 0.0, 0.3)
                np_ = trial.suggest_int  ('s1_n_pulses', 1, 20)
                pwf = trial.suggest_float('s1_pulse_frac', 0.05, 0.8)
                i0  = trial.suggest_float('s1_int_start', 0.0, 1.0)
                i1  = trial.suggest_float('s1_int_end',   0.0, 1.0)
                pw  = trial.suggest_float('s1_power', 0.1, 10.0, log=True)

                pre = min(pre, sd - max(0.05, bio.dt * 10))
                isi = max(isi, sd + analysis.late_post_buf_s +
                          analysis.late_min_width_s + pre_margin)

                s1_proto = StimProtocol(
                    stim_dur              = sd,
                    stim_min_isi          = isi,
                    illumination_power_mw = pw,
                    n_pulses              = np_,
                    pulse_width_frac      = pwf,
                    intensity_start       = i0,
                    intensity_end         = i1,
                    pre_stim_quiet_s      = pre)

                # ── Time split ────────────────────────────────────────────────
                frac  = trial.suggest_float('time_s1_frac',
                                             cfg.time_s1_min_fraction,
                                             cfg.time_s1_max_fraction)
                t_s1  = budget * frac
                t_s2  = budget * (1.0 - frac)

                # ── Stage-2 protocol params ───────────────────────────────────
                p_dur = trial.suggest_float('psp_dur',   psp_dur_min,
                                             psp_dur_max, log=True)
                p_isi = trial.suggest_float('psp_isi',
                                             max(0.3, 3.0 * bio.tau_ca_decay),
                                             max(8.0, 6.0 * bio.tau_ca_decay),
                                             log=True)
                p_pwr = trial.suggest_float('psp_power', 0.5, 15.0, log=True)
                p_rep = trial.suggest_int  ('psp_reps',  5, 50)

                # ── Evaluate ──────────────────────────────────────────────────
                joint, psp_sc, k_mean, sd = self._evaluate(
                    s1_proto, t_s1, t_s2,
                    p_dur, p_isi, p_pwr, p_rep,
                    seed_r, cfg)

                improved = joint > best_local[0]
                if improved: best_local[0] = joint
                wall = time.time() - t_s[0]
                n    = trial.number + 1
                print(f"  [s{idx+1}] t{n:3d}/{n_tr}  "
                      f"score={joint:.3f}  "
                      f"wcorr={sd['weight_corr']:.3f}  "
                      f"E_f1={sd['E_f1']:.3f}  "
                      f"I_f1={sd['I_f1']:.3f}  "
                      f"PSP={psp_sc:.3f}"
                      f"{'★' if improved else ' '}  "
                      f"s1={t_s1:.0f}s/{t_s2:.0f}s  "
                      f"psp_dur={p_dur*1000:.1f}ms  "
                      f"k̄={k_mean:.1f}  "
                      f"wall={wall:.0f}s", flush=True)

                for k, v in [('joint', joint), ('psp_sc', psp_sc),
                              ('score', joint), ('k_mean', k_mean),
                              ('weight_corr', sd['weight_corr']),
                              ('E_f1', sd['E_f1']), ('I_f1', sd['I_f1']),
                              ('E_precision', sd['E_precision']),
                              ('E_recall', sd['E_recall']),
                              ('t_s1', t_s1), ('t_s2', t_s2),
                              ('psp_dur', p_dur), ('psp_isi', p_isi),
                              ('psp_power', p_pwr), ('psp_reps', p_rep),
                              ('s1_proto', asdict(s1_proto))]:
                    trial.set_user_attr(k, v)
                return 1.0 - joint

            study.optimize(objective, n_trials=n_tr, n_jobs=1,
                           show_progress_bar=False)
            return idx, study

        with ThreadPoolExecutor(max_workers=n_par) as ex:
            futs = {ex.submit(one_study, i): i for i in range(n_par)}
            for fut in as_completed(futs):
                idx, study = fut.result()
                studies[idx] = study
                bs = study.best_trial.user_attrs['score']
                best_global[0] = max(best_global[0], bs)
                print(f"\n  study {idx+1}/{n_par} done  "
                      f"score={bs:.3f}  global={best_global[0]:.3f}  "
                      f"wall={time.time()-t0:.0f}s\n", flush=True)

        all_trials = sorted(
            [t for s in studies if s
             for t in s.trials if t.value is not None],
            key=lambda t: t.value)

        bt  = all_trials[0]
        out = dict(
            best_score        = bt.user_attrs['score'],
            best_f1           = bt.user_attrs.get('E_f1', 0.0),
            best_psp_score    = bt.user_attrs['psp_sc'],
            best_weight_corr  = bt.user_attrs.get('weight_corr', 0.0),
            best_E_f1         = bt.user_attrs.get('E_f1', 0.0),
            best_I_f1         = bt.user_attrs.get('I_f1', 0.0),
            best_k_mean       = bt.user_attrs['k_mean'],
            best_s1_protocol  = StimProtocol(**bt.user_attrs['s1_proto']),
            best_s1_time      = bt.user_attrs['t_s1'],
            best_s2_time      = bt.user_attrs['t_s2'],
            best_psp_stim_dur = bt.user_attrs['psp_dur'],
            best_psp_isi      = bt.user_attrs['psp_isi'],
            best_psp_power    = bt.user_attrs['psp_power'],
            best_psp_reps     = int(bt.user_attrs['psp_reps']),
            min_conn_strength = cfg.min_conn_strength,
            all_trials        = all_trials,
            studies           = studies,
        )

        self._print_result(out, cfg, len(all_trials), time.time() - t0)
        self._plot(all_trials, cfg)
        return out

    # ── Execute best pipeline ─────────────────────────────────────────────────

    def execute_best(self, opt_result: dict,
                     seed: int = 42,
                     verbose: bool = True) -> dict:
        """
        Run the full two-stage pipeline using the best found protocols.

        Parameters
        ──────────
        opt_result : dict returned by run()
        seed       : random seed for both stages

        Returns
        ───────
        Full pipeline result dict (same as ConnectivityPipeline.run())
        """
        bio = self.sim.bio

        cfg = PipelineConfig(
            total_time_budget_s = (opt_result['best_s1_time'] +
                                   opt_result['best_s2_time']),
            stage1_fraction     = (opt_result['best_s1_time'] /
                                   (opt_result['best_s1_time'] +
                                    opt_result['best_s2_time'])),
            psp_stim_dur_s      = min(opt_result['best_psp_stim_dur'],
                                      bio.tau_ca_rise),  # enforce ≤ τ_ca_rise
            psp_isi_s           = opt_result['best_psp_isi'],
            psp_stim_power_mw   = opt_result['best_psp_power'],
            psp_reps            = opt_result['best_psp_reps'],
            min_conn_strength   = opt_result.get('min_conn_strength', 0.25),
        )

        if verbose:
            print(f"\nExecuting best pipeline:")
            print(f"  Stage 1: {opt_result['best_s1_time']:.0f}s  "
                  f"{opt_result['best_s1_protocol'].describe()}")
            print(f"  Stage 2: {opt_result['best_s2_time']:.0f}s  "
                  f"psp_dur={opt_result['best_psp_stim_dur']*1000:.1f}ms  "
                  f"isi={opt_result['best_psp_isi']:.2f}s  "
                  f"power={opt_result['best_psp_power']:.1f}mW  "
                  f"reps={opt_result['best_psp_reps']}\n")

        # Override Stage-1 protocol in pipeline via a fixed-protocol wrapper
        pipe = ConnectivityPipeline(self.sim)

        # Monkey-patch the optimizer to use our best Stage-1 protocol directly
        # rather than re-searching (saves time)
        _best_proto = opt_result['best_s1_protocol']
        _orig_run   = pipe.run

        def _patched_run(cfg_p, seed_p=42):
            # Run Stage 1 with the known best protocol — skip re-optimising
            bio_p    = self.sim.bio
            n_reps_s1 = max(2, int(cfg_p.stage1_budget() /
                                    (_best_proto.stim_min_isi *
                                     self.sim.mask.n_patterns_estimate(bio_p.N_cells))))
            s1_result = self.sim.run(_best_proto, seed=seed_p,
                                      max_reps=n_reps_s1, store_traces=False)
            C  = self.sim.reconstruct(s1_result, n_reps=n_reps_s1)
            sd = self.sim.compute_score(s1_result, n_reps=n_reps_s1)
            np.fill_diagonal(C, 0)

            print(f"Stage 1: wcorr={sd['weight_corr']:.3f}  "
                  f"E_f1={sd['E_f1']:.3f}  I_f1={sd['I_f1']:.3f}")

            # Hand off to Stage 2 using the rest of _orig_run's Stage-2 logic
            # by constructing a partial result and calling the stage-2 path
            from htb.pipeline import (_run_targeted_sim, _fit_psp_targeted,
                                       _cells_in_unit)
            import time as _time

            thresh = cfg_p.min_conn_strength * np.abs(C).max() if np.abs(C).max() > 0 else 0
            conn_pairs = [(int(i), int(j))
                          for i, j in zip(*np.where(np.abs(C) > thresh))
                          if i != j]
            n_connections = len(conn_pairs)
            print(f"Connections above threshold: {n_connections}")

            stage2_proto = cfg_p.resolve_psp_protocol(bio_p, _best_proto)
            print(f"Stage 2: stim_dur={stage2_proto.stim_dur*1000:.1f}ms  "
                  f"isi={stage2_proto.stim_min_isi:.2f}s  "
                  f"power={stage2_proto.illumination_power_mw:.1f}mW/mm²\n")

            tgt_to_srcs: dict = {}
            for (src, tgt) in conn_pairs:
                tgt_to_srcs.setdefault(tgt, []).append(src)

            isi       = stage2_proto.stim_min_isi
            total_est = sum((len(s)+1)*cfg_p.psp_reps*isi
                            for s in tgt_to_srcs.values())
            adj_reps  = (cfg_p.psp_reps
                         if total_est <= cfg_p.stage2_budget() * 1.2
                         else max(3, int(cfg_p.psp_reps *
                                         cfg_p.stage2_budget() / total_est)))

            cx = s1_result.cx; cy = s1_result.cy
            W  = s1_result.W_cell.astype(np.float32)
            mr = s1_result.mask_result
            psps = []
            t0_s2 = _time.time()
            for tgt, sources in sorted(tgt_to_srcs.items()):
                print(f"  tgt={tgt:3d}  sources={sources}  reps={adj_reps}",
                      flush=True)
                F_dff, onsets, pseq, sp_u = _run_targeted_sim(
                    bio_p, cx, cy, W, mr, sources,
                    stage2_proto, adj_reps, seed_p + tgt)
                for si, src in enumerate(sources):
                    fit = _fit_psp_targeted(
                        tgt, src, float(C[src, tgt]),
                        F_dff, onsets, pseq, sp_u, si,
                        mr, bio_p, stage2_proto, cfg_p.psp_window_s)
                    if fit is not None:
                        psps.append(fit)
            wall_s2 = _time.time() - t0_s2
            psps.sort(key=lambda p: abs(p.conn_strength), reverse=True)

            from htb.pipeline import ConnectivityPipeline as _CP
            pipe2 = _CP(self.sim)
            #self, f1, C, psps, cfg, wall_s1, wall_s2
            pipe2._print_summary(sd['E_f1'], C, psps, cfg_p, 0, wall_s2)

            return dict(C=C, f1=sd['E_f1'], score_dict=sd, psps=psps,
                        stage1_protocol=_best_proto,
                        stage2_protocol=stage2_proto,
                        stage1_result=s1_result,
                        time_stage1_s=0,
                        time_stage2_s=wall_s2,
                        n_connections=n_connections,
                        n_psp_fitted=len(psps))

        return _patched_run(cfg, seed_p=seed)

    # ── Blind evaluation ──────────────────────────────────────────────────────

    def blind_eval(self, opt_result: dict,
                   seeds: list = None,
                   min_conn_strength: float = 0.25,
                   psp_window_s: float = 1.0,
                   verbose: bool = True) -> dict:
        """
        Evaluate the optimised protocols on entirely new networks.

        Reports per-seed: weight_corr, E_f1, I_f1, good PSP fits (R²>0.3),
        mean R², PSP τ_rise/τ_decay distributions.
        """
        from htb.pipeline import (_run_targeted_sim, _fit_psp_targeted)

        if seeds is None:
            seeds = [1000, 1001, 1002, 1003, 1004]

        bio       = self.sim.bio
        s1_proto  = opt_result['best_s1_protocol']
        t_s1      = opt_result['best_s1_time']
        t_s2      = opt_result['best_s2_time']
        psp_dur   = opt_result['best_psp_stim_dur']
        psp_isi   = opt_result['best_psp_isi']
        psp_power = opt_result['best_psp_power']
        psp_reps  = opt_result['best_psp_reps']

        # Enforce PSP stim_dur ≤ τ_ca_rise
        psp_dur = min(psp_dur, bio.tau_ca_rise)

        s2_proto = StimProtocol(
            stim_dur              = psp_dur,
            stim_min_isi          = psp_isi,
            illumination_power_mw = psp_power,
            n_pulses=1, pulse_width_frac=1.0,
            intensity_start=1.0, intensity_end=1.0,
            pre_stim_quiet_s=0.0)

        n_reps_s1 = max(2, int(t_s1 / (s1_proto.stim_min_isi *
                                self.sim.mask.n_patterns_estimate(bio.N_cells))))

        print(f"\n{'═'*72}")
        print(f"  BLIND EVALUATION  ({len(seeds)} new networks)")
        print(f"  Stage 1: {s1_proto.describe()}")
        print(f"  Stage 2: dur={psp_dur*1000:.1f}ms  "
              f"isi={psp_isi:.2f}s  power={psp_power:.1f}mW  "
              f"reps={psp_reps}  min_conn={min_conn_strength:.2f}")
        print(f"{'═'*72}\n")

        wcorrs, e_f1s, i_f1s, psp_counts, r2s, tau_rises, tau_decays = \
            [], [], [], [], [], [], []
        per_seed = []

        for seed in seeds:
            print(f"  Seed {seed} ...", end=' ', flush=True)
            t0 = time.time()

            # Stage 1
            s1_result = self.sim.run(s1_proto, seed=seed,
                                      max_reps=n_reps_s1, store_traces=False)
            C  = self.sim.reconstruct(s1_result, n_reps=n_reps_s1)
            sd = self.sim.compute_score(s1_result, n_reps=n_reps_s1)
            np.fill_diagonal(C, 0)

            # Stage 2: targeted PSP
            thresh     = min_conn_strength * np.abs(C).max() \
                         if np.abs(C).max() > 0 else 0
            conn_pairs = [(int(i), int(j))
                          for i, j in zip(*np.where(np.abs(C) > thresh))
                          if i != j]

            tgt_to_srcs: dict = {}
            for (src, tgt) in conn_pairs:
                tgt_to_srcs.setdefault(tgt, []).append(src)

            isi       = s2_proto.stim_min_isi
            total_est = sum((len(s)+1) * psp_reps * isi
                            for s in tgt_to_srcs.values())
            adj_reps  = (psp_reps if total_est <= t_s2 * 1.2
                         else max(3, int(psp_reps * t_s2 / total_est)))

            cx = s1_result.cx; cy = s1_result.cy
            W  = s1_result.W_cell.astype(np.float32)
            mr = s1_result.mask_result
            psps = []

            for tgt, sources in sorted(tgt_to_srcs.items()):
                F_dff, onsets, pseq, sp_u = _run_targeted_sim(
                    bio, cx, cy, W, mr, sources,
                    s2_proto, adj_reps, seed + tgt * 37)
                for si, src in enumerate(sources):
                    fit = _fit_psp_targeted(
                        tgt, src, float(C[src, tgt]),
                        F_dff, onsets, pseq, sp_u, si,
                        mr, bio, s2_proto, psp_window_s)
                    if fit is not None:
                        psps.append(fit)

            psps.sort(key=lambda p: abs(p.conn_strength), reverse=True)
            good    = [p for p in psps if p.r_squared > 0.3]
            r2_mean = float(np.mean([p.r_squared for p in good])) if good else 0.0
            wall    = time.time() - t0

            wcorrs.append(sd['weight_corr'])
            e_f1s.append(sd['E_f1'])
            i_f1s.append(sd['I_f1'])
            psp_counts.append(len(good))
            r2s.append(r2_mean)
            if good:
                tau_rises.extend([p.tau_rise_s  * 1000 for p in good])
                tau_decays.extend([p.tau_decay_s * 1000 for p in good])
            per_seed.append(dict(seed=seed, score_dict=sd, psps=psps,
                                  good_psps=good, C=C,
                                  stage1_result=s1_result))

            print(f"wcorr={sd['weight_corr']:.3f}  "
                  f"E_f1={sd['E_f1']:.3f}  I_f1={sd['I_f1']:.3f}  "
                  f"good_PSPs={len(good)}  mean_R²={r2_mean:.3f}  "
                  f"k̄={len(conn_pairs)/max(1,len(tgt_to_srcs)):.1f}  "
                  f"wall={wall:.0f}s")

        wc  = np.array(wcorrs); ef = np.array(e_f1s)
        inf = np.array(i_f1s);  cn = np.array(psp_counts)
        r2  = np.array(r2s)

        print(f"\n{'─'*72}")
        print(f"  BLIND EVAL SUMMARY  ({len(seeds)} networks)")
        print(f"  weight_corr: mean={wc.mean():.3f}  std={wc.std():.3f}")
        print(f"  E F1:        mean={ef.mean():.3f}  std={ef.std():.3f}  "
              f"range=[{ef.min():.3f}, {ef.max():.3f}]")
        print(f"  I F1:        mean={inf.mean():.3f}  std={inf.std():.3f}  "
              f"range=[{inf.min():.3f}, {inf.max():.3f}]")
        print(f"  Good PSPs:   mean={cn.mean():.1f}  std={cn.std():.1f}  "
              f"range=[{cn.min()}, {cn.max()}]")
        print(f"  Mean R²:     mean={r2.mean():.3f}  std={r2.std():.3f}")
        if tau_rises:
            print(f"  τ_rise:      mean={np.mean(tau_rises):.1f}ms  "
                  f"range=[{np.min(tau_rises):.1f}, {np.max(tau_rises):.1f}]ms")
            print(f"  τ_decay:     mean={np.mean(tau_decays):.1f}ms  "
                  f"range=[{np.min(tau_decays):.1f}, {np.max(tau_decays):.1f}]ms")
        print(f"{'─'*72}\n")

        return dict(
            seeds          = seeds,
            wcorr_scores   = wc,
            e_f1_scores    = ef,
            i_f1_scores    = inf,
            psp_counts     = cn,
            psp_r2_means   = r2,
            wcorr_mean     = float(wc.mean()),
            e_f1_mean      = float(ef.mean()),
            e_f1_std       = float(ef.std()),
            i_f1_mean      = float(inf.mean()),
            i_f1_std       = float(inf.std()),
            psp_count_mean = float(cn.mean()),
            psp_count_std  = float(cn.std()),
            psp_r2_mean    = float(r2.mean()),
            per_seed       = per_seed,
        )



    def _print_result(self, out, cfg, n_trials, elapsed):
        bio = self.sim.bio
        print(f"\n{'═'*72}")
        print(f"  PIPELINE OPTIMISATION RESULT  "
              f"({cfg.total_time_budget_s:.0f}s budget  |  "
              f"{n_trials} trials  |  {elapsed:.0f}s search)")
        print(f"{'═'*72}")
        f1_ok  = 'OK' if out['best_f1']       >= cfg.f1_target else '--'
        print(f"  Joint score  : {out['best_score']:.3f}  "
              f"(net_w={cfg.f1_weight:.2f} × {out['best_weight_corr']:.3f}  +  "
              f"psp_w={cfg.psp_weight:.2f} × {out['best_psp_score']:.3f})")
        print(f"  Weight corr  : {out['best_weight_corr']:.3f}")
        print(f"  E F1         : {out['best_E_f1']:.3f}")
        print(f"  I F1         : {out['best_I_f1']:.3f}")
        print(f"  PSP score    : {out['best_psp_score']:.3f}")
        print(f"\n  Time split   : Stage1={out['best_s1_time']:.0f}s  "
              f"Stage2={out['best_s2_time']:.0f}s  "
              f"total={out['best_s1_time']+out['best_s2_time']:.0f}s")
        print(f"  Stage 1      : {out['best_s1_protocol'].describe()}")
        print(f"  Stage 2      : "
              f"dur={out['best_psp_stim_dur']*1000:.1f}ms  "
              f"isi={out['best_psp_isi']:.2f}s  "
              f"power={out['best_psp_power']:.1f}mW/mm²  "
              f"reps={out['best_psp_reps']}")
        print(f"  Mean k̄       : {out['best_k_mean']:.1f} sources/target")
        print(f"  Indicator    : τ_rise={bio.tau_ca_rise*1000:.0f}ms  "
              f"stim/τ={out['best_psp_stim_dur']/bio.tau_ca_rise:.2f}×")
        print(f"{'═'*72}\n")

    def _plot(self, all_trials, cfg):
        pal = ['#02C39A', '#FF6B6B', '#74C0FC', '#FFD43B']
        fig, axes = plt.subplots(1, 4, figsize=(24, 5), facecolor=DARK)
        for ax in axes: ax.set_facecolor(DARK)

        scores = [1 - t.value for t in all_trials]
        f1s    = [t.user_attrs.get('E_f1', 0.0)   for t in all_trials]
        pscs   = [t.user_attrs.get('psp_sc', 0.0) for t in all_trials]
        durs   = [t.user_attrs.get('psp_dur', 0.02)*1000 for t in all_trials]
        fracs  = [t.user_attrs.get('t_s1', 45) /
                  max(t.user_attrs.get('t_s1', 45) +
                      t.user_attrs.get('t_s2', 45), 1)
                  for t in all_trials]

        ax = axes[0]
        ax.scatter(range(len(scores)), scores, s=12, alpha=0.4, color=pal[0])
        ax.plot(range(len(scores)), np.maximum.accumulate(scores),
                color=pal[0], lw=2.5, label='best so far')
        ax.set_xlabel('Trial', color='white', fontsize=12)
        ax.set_ylabel('Joint score', color='white', fontsize=12)
        ax.set_title('Convergence', color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=10, framealpha=0.4)
        for sp in ax.spines.values(): sp.set_color('#444')

        ax = axes[1]
        e_f1s  = [t.user_attrs.get('E_f1', 0.0) for t in all_trials]
        i_f1s  = [t.user_attrs.get('I_f1', 0.0) for t in all_trials]
        sc = ax.scatter(e_f1s, pscs, c=i_f1s, cmap='RdYlGn', s=18,
                        alpha=0.7, vmin=0, vmax=0.5)
        cb = plt.colorbar(sc, ax=ax)
        cb.ax.tick_params(colors='white', labelsize=10)
        cb.set_label('I F1', color='white', fontsize=11)
        ax.axvline(cfg.f1_target, color='#74C0FC', lw=1.2, ls='--',
                   alpha=0.7, label=f'E F1={cfg.f1_target}')
        ax.set_xlabel('E F1',      color='white', fontsize=12)
        ax.set_ylabel('PSP score', color='white', fontsize=12)
        ax.set_title('E F1 vs PSP\n(colour = I F1)', color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=10, framealpha=0.4)
        for sp in ax.spines.values(): sp.set_color('#444')

        ax = axes[2]
        sc2 = ax.scatter(durs, scores, c=fracs, cmap='viridis', s=18, alpha=0.7)
        cb2 = plt.colorbar(sc2, ax=ax)
        cb2.ax.tick_params(colors='white', labelsize=10)
        cb2.set_label('S1 fraction', color='white', fontsize=11)
        ax.set_xlabel('PSP stim_dur (ms)', color='white', fontsize=12)
        ax.set_ylabel('Joint score',       color='white', fontsize=12)
        ax.set_title('PSP duration vs score', color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        for sp in ax.spines.values(): sp.set_color('#444')

        ax = axes[3]
        sc3 = ax.scatter(e_f1s, i_f1s, c=scores, cmap='plasma', s=18, alpha=0.7)
        cb3 = plt.colorbar(sc3, ax=ax)
        cb3.ax.tick_params(colors='white', labelsize=10)
        cb3.set_label('Joint score', color='white', fontsize=11)
        ax.set_xlabel('E F1', color='white', fontsize=12)
        ax.set_ylabel('I F1', color='white', fontsize=12)
        ax.set_title('E vs I F1', color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        for sp in ax.spines.values(): sp.set_color('#444')

        plt.tight_layout()
        plt.savefig('pipeline_opt_convergence.png', dpi=150,
                    bbox_inches='tight', facecolor=DARK)
        plt.show()
        print("Saved pipeline_opt_convergence.png")