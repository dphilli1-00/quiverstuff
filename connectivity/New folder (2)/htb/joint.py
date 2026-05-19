"""
htb/joint.py
────────────
Single-pass joint optimisation for connectivity + PSP recovery.
See SinglePassConfig and SinglePassOptimizer.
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
from htb.psp       import (extract_temporal_responses, fit_psps,
                            summarise_psps, plot_psps,
                            _unit_stim_indicator)

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

DARK = '#121215'


@dataclass
class SinglePassConfig:
    """
    Configuration for single-pass joint optimisation.

    Objective: score = net_weight × net_score + psp_weight × psp_score

    net_score   = 0.50×weight_corr + 0.35×E_f1 + 0.15×I_f1
    psp_score   = clip(mean_SNR / snr_target, 0, 1) × temporal_resolution
                  measured from actual traces stored during Stage 1

    stim_dur is hard-capped at τ_ca_rise — PSP shapes are unrecoverable
    for longer stimuli because the Ca response plateau hides the kinetics.

    Parameters
    ──────────
    time_budget_s     : total experiment time (seconds). Target: 60.
    net_weight        : weight for network score (0–1)
    psp_weight        : weight for PSP score (0–1)
    snr_target        : PSP SNR at which psp component = 1.0
    min_conn_strength : |C|/max threshold for PSP evaluation
    n_optuna_trials   : Bayesian trials per parallel study
    n_parallel_studies
    n_jobs
    psp_window_s      : temporal window for PSP extraction (s)
    isi_min_factor    : ISI ≥ isi_min_factor × τ_ca_decay
    isi_max_s         : hard upper bound on ISI (s)
    rng_seeds         : evaluation seeds for each parallel study
    """
    time_budget_s     : float = 60.0
    net_weight        : float = 0.50
    psp_weight        : float = 0.50
    snr_target        : float = 3.0
    min_conn_strength : float = 0.20
    n_optuna_trials   : int   = 40
    n_parallel_studies: int   = 4
    n_jobs            : int   = 8
    psp_window_s      : float = 1.0
    isi_min_factor    : float = 2.0
    isi_max_s         : float = 4.0
    rng_seeds: List[int] = field(
        default_factory=lambda: [7, 42, 123, 17, 99, 256])

    def __post_init__(self):
        total = self.net_weight + self.psp_weight
        if abs(total - 1.0) > 0.01:
            self.net_weight /= total
            self.psp_weight /= total


def _psp_snr_from_traces(result, sim: Simulator,
                          cfg: SinglePassConfig) -> float:
    """
    Compute PSP quality score from stored fluorescence traces.

    For each detected connection above threshold, selects trials where
    src was ON and tgt was OFF, averages the temporal response, and
    measures SNR = peak / baseline_noise.  Multiplied by temporal
    resolution penalty exp(-(stim_dur/tau_ca_rise)^2).

    Returns psp_score in [0, 1].
    """
    if result.F_dff is None:
        return 0.0

    bio    = sim.bio
    n_reps = max(1, result.R_unit_trials.shape[0] // result.N_patterns)
    C      = sim.reconstruct(result, n_reps=n_reps)
    np.fill_diagonal(C, 0)
    if np.abs(C).max() == 0:
        return 0.0

    thresh = cfg.min_conn_strength * np.abs(C).max()
    pairs  = [(int(i), int(j))
              for i, j in zip(*np.where(np.abs(C) > thresh)) if i != j]
    if not pairs:
        return 0.0

    R_t        = extract_temporal_responses(result, bio,
                                             window_s=cfg.psp_window_s)
    dt         = bio.dt
    n_baseline = int(round(0.10 / dt))
    N_cells    = result.mask_result.stim_profile.shape[0]
    sp_unit    = _unit_stim_indicator(result.mask_result, N_cells)
    ps         = result.pattern_seq

    snrs = []
    for (src, tgt) in pairs[:30]:
        if src == tgt: continue
        good = [k for k in range(len(ps))
                if sp_unit[src, ps[k]] > 0 and sp_unit[tgt, ps[k]] == 0]
        if len(good) < 2: continue
        traces    = R_t[good, tgt, :]
        mean_resp = traces.mean(axis=0)
        noise     = traces[:, :n_baseline].std() + 1e-9
        snrs.append(float(np.abs(mean_resp).max()) / noise)

    if not snrs:
        return 0.0

    snr_score    = float(np.clip(np.mean(snrs) / cfg.snr_target, 0.0, 1.0))
    temporal_res = float(np.exp(-(result.stim_dur / bio.tau_ca_rise) ** 2))
    return snr_score * temporal_res


class SinglePassOptimizer:
    """
    Single-pass joint optimisation: connectivity + PSP from one experiment.

    Uses store_traces=True so both objectives are evaluated from the
    same simulation run — no separate Stage 2 needed.
    """

    def __init__(self, sim: Simulator):
        self.sim = sim

    def _evaluate(self, protocol: StimProtocol,
                  seed: int, cfg: SinglePassConfig) -> dict:
        bio    = self.sim.bio
        NP     = self.sim.mask.n_patterns_estimate(bio.N_cells)
        n_reps = max(1, int(cfg.time_budget_s /
                             (NP * protocol.stim_min_isi)))
        result = self.sim.run(protocol, seed, max_reps=n_reps,
                               store_traces=True)
        sd        = self.sim.compute_score(result, n_reps=n_reps)
        psp_score = _psp_snr_from_traces(result, self.sim, cfg)
        net_score = sd['score']

        # Soft reps bonus: more reps → better SNR for both connectivity and PSP.
        # clip(n_reps / 3, 0, 1) — full bonus at ≥3 reps, zero penalty at 1 rep,
        # gentle encouragement to find protocols that fit multiple reps.
        reps_bonus = float(np.clip(n_reps / 3.0, 0.0, 1.0))
        joint = (cfg.net_weight * net_score +
                 cfg.psp_weight * psp_score * reps_bonus)

        return dict(joint=joint, net_score=net_score, psp_score=psp_score,
                    weight_corr=sd['weight_corr'], E_f1=sd['E_f1'],
                    I_f1=sd['I_f1'], E_precision=sd['E_precision'],
                    E_recall=sd['E_recall'], n_reps=n_reps)

    def run(self, cfg: SinglePassConfig) -> dict:
        bio      = self.sim.bio
        analysis = self.sim.analysis
        budget   = cfg.time_budget_s

        dur_max = bio.tau_ca_rise
        dur_min = min(0.005, dur_max * 0.25)   # 5ms or 25% of τ_ca_rise, whichever smaller
        isi_min = max(cfg.isi_min_factor * bio.tau_ca_decay,
                      dur_max + analysis.late_post_buf_s +
                      analysis.late_min_width_s +
                      abs(analysis.early_start_s) + 0.05)
        isi_max = max(cfg.isi_max_s, isi_min + 0.01)

        NP_est = self.sim.mask.n_patterns_estimate(bio.N_cells)
        min_exp_time = NP_est * isi_min
        if min_exp_time > budget * 1.5:
            print(f"  WARNING: {NP_est} patterns × {isi_min:.2f}s ISI = "
                  f"{min_exp_time:.0f}s — cannot fit even 1 rep in {budget:.0f}s.")
            print(f"  Consider larger blocks (fewer patterns) or longer budget.")
            print(f"  Current: recommended_block_sizes → {NP_est} patterns.")
            print(f"  For 60s: need ≤ {int(budget/isi_min)} patterns "
                  f"(e.g. block_sizes 2× larger).\n")

        n_par = cfg.n_parallel_studies
        n_tr  = cfg.n_optuna_trials

        print(f"Single-pass optimisation:")
        print(f"  net={cfg.net_weight:.2f}  psp={cfg.psp_weight:.2f}  "
              f"budget={budget:.0f}s")
        print(f"  stim_dur=[{dur_min*1000:.0f}, {dur_max*1000:.0f}]ms  "
              f"(cap=τ_ca_rise={bio.tau_ca_rise*1000:.0f}ms)")
        print(f"  ISI=[{isi_min:.2f}, {isi_max:.2f}]s")
        print(f"  {n_par} studies × {n_tr} trials\n")

        t0 = time.time(); studies = [None]*n_par; best_global = [0.0]

        def one_study(idx):
            seed_r = cfg.rng_seeds[idx % len(cfg.rng_seeds)]
            study  = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(
                    n_startup_trials=12, seed=42+idx*97))
            best_local = [0.0]; t_s = [time.time()]

            def objective(trial):
                sd  = trial.suggest_float('stim_dur',  dur_min, dur_max, log=True)
                isi = trial.suggest_float('stim_min_isi', isi_min, isi_max, log=True)
                pre = trial.suggest_float('pre_stim_quiet_s', 0.0, 0.2)
                np_ = trial.suggest_int  ('n_pulses', 1, 10)
                pwf = trial.suggest_float('pulse_width_frac', 0.1, 0.9)
                i0  = trial.suggest_float('intensity_start', 0.0, 1.0)
                i1  = trial.suggest_float('intensity_end',   0.0, 1.0)
                pw  = trial.suggest_float('illumination_power_mw', 0.5, 15.0, log=True)
                pre = min(pre, sd * 0.5)

                proto = StimProtocol(
                    stim_dur=sd, stim_min_isi=isi, illumination_power_mw=pw,
                    n_pulses=np_, pulse_width_frac=pwf,
                    intensity_start=i0, intensity_end=i1,
                    pre_stim_quiet_s=pre)
                try:
                    ev = self._evaluate(proto, seed_r, cfg)
                except Exception:
                    return 1.0

                joint    = ev['joint']
                improved = joint > best_local[0]
                if improved: best_local[0] = joint
                wall = time.time() - t_s[0]; n = trial.number + 1
                NP   = self.sim.mask.n_patterns_estimate(bio.N_cells)
                reps = max(1, int(budget/(NP*isi)))
                print(f"  [s{idx+1}] t{n:3d}/{n_tr}  "
                      f"score={joint:.3f}  "
                      f"net={ev['net_score']:.3f}  "
                      f"wcorr={ev['weight_corr']:.3f}  "
                      f"E_f1={ev['E_f1']:.3f}  "
                      f"I_f1={ev['I_f1']:.3f}  "
                      f"psp={ev['psp_score']:.3f}"
                      f"{'★' if improved else ' '}  "
                      f"dur={sd*1000:.0f}ms  isi={isi:.2f}s  "
                      f"reps={reps}  wall={wall:.0f}s", flush=True)

                for k, v in [('joint',ev['joint']),('net_score',ev['net_score']),
                              ('psp_score',ev['psp_score']),
                              ('weight_corr',ev['weight_corr']),
                              ('E_f1',ev['E_f1']),('I_f1',ev['I_f1']),
                              ('E_precision',ev['E_precision']),
                              ('E_recall',ev['E_recall']),
                              ('n_reps',ev['n_reps']),
                              ('proto',asdict(proto))]:
                    trial.set_user_attr(k, v)
                return 1.0 - joint

            study.optimize(objective, n_trials=n_tr, n_jobs=1,
                           show_progress_bar=False)
            return idx, study

        with ThreadPoolExecutor(max_workers=n_par) as ex:
            futs = {ex.submit(one_study, i): i for i in range(n_par)}
            for fut in as_completed(futs):
                idx, study = fut.result(); studies[idx] = study
                bs = study.best_trial.user_attrs['joint']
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
            best_score       = bt.user_attrs['joint'],
            best_net_score   = bt.user_attrs['net_score'],
            best_psp_score   = bt.user_attrs['psp_score'],
            best_weight_corr = bt.user_attrs['weight_corr'],
            best_E_f1        = bt.user_attrs['E_f1'],
            best_I_f1        = bt.user_attrs['I_f1'],
            best_n_reps      = bt.user_attrs['n_reps'],
            best_protocol    = StimProtocol(**bt.user_attrs['proto']),
            all_trials       = all_trials,
            studies          = studies,
        )
        self._print_result(out, cfg, len(all_trials), time.time()-t0)
        self._plot(all_trials, cfg)
        return out

    def fit_best(self, opt_result: dict, seed: int = 7,
                 psp_window_s: float = 1.0) -> list:
        bio   = self.sim.bio
        proto = opt_result['best_protocol']
        reps  = opt_result['best_n_reps']
        NP    = self.sim.mask.n_patterns_estimate(bio.N_cells)
        print(f"\nFinal: {reps} reps × {NP} patterns  "
              f"({reps*NP*proto.stim_min_isi:.0f}s)  seed={seed}")
        result = self.sim.run(proto, seed=seed, max_reps=reps,
                               store_traces=True)
        sd = self.sim.compute_score(result, n_reps=reps)
        C  = self.sim.reconstruct(result, n_reps=reps)
        np.fill_diagonal(C, 0)
        print(f"  wcorr={sd['weight_corr']:.3f}  "
              f"E_f1={sd['E_f1']:.3f}  I_f1={sd['I_f1']:.3f}")
        print(f"  |C| range: {np.abs(C[C!=0]).min():.3f} – {np.abs(C).max():.3f}"
              if (C != 0).any() else "  C is all zeros")

        # Low min_strength — 128px blocks produce smaller C magnitudes than 64px
        min_str = 0.02
        n_pairs = int((np.abs(C) > min_str * np.abs(C).max()).sum() - C.shape[0])
        print(f"  Pairs above min_strength={min_str}: {n_pairs}")

        R_t  = extract_temporal_responses(result, bio, window_s=psp_window_s)
        psps = fit_psps(C, R_t, result, bio, proto,
                        min_strength=min_str, window_s=psp_window_s)
        summarise_psps(psps)
        if psps:
            plot_psps(psps, save_path='joint_psp_fits.png')
        return psps

    def _print_result(self, out, cfg, n_trials, elapsed):
        bio = self.sim.bio; p = out['best_protocol']
        NP  = self.sim.mask.n_patterns_estimate(bio.N_cells)
        print(f"\n{'═'*72}")
        print(f"  SINGLE-PASS RESULT  ({cfg.time_budget_s:.0f}s  |  "
              f"{n_trials} trials  |  {elapsed:.0f}s search)")
        print(f"{'═'*72}")
        print(f"  Joint score  : {out['best_score']:.3f}  "
              f"(net×{cfg.net_weight:.2f}={out['best_net_score']:.3f}  "
              f"psp×{cfg.psp_weight:.2f}={out['best_psp_score']:.3f})")
        print(f"  Weight corr  : {out['best_weight_corr']:.3f}")
        print(f"  E F1         : {out['best_E_f1']:.3f}")
        print(f"  I F1         : {out['best_I_f1']:.3f}")
        print(f"  PSP score    : {out['best_psp_score']:.3f}")
        print(f"\n  Protocol     : {p.describe()}")
        print(f"  stim_dur     : {p.stim_dur*1000:.1f}ms  "
              f"({p.stim_dur/bio.tau_ca_rise:.2f}×τ_ca_rise)")
        print(f"  ISI          : {p.stim_min_isi:.2f}s  "
              f"({p.stim_min_isi/bio.tau_ca_decay:.1f}×τ_ca_decay)")
        print(f"  Reps         : {out['best_n_reps']}  "
              f"({out['best_n_reps']*NP*p.stim_min_isi:.0f}s total)")
        print(f"{'═'*72}\n")

    def _plot(self, all_trials, cfg):
        TEAL = '#02C39A'; CORAL = '#FF6B6B'
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=DARK)
        for ax in axes: ax.set_facecolor(DARK)
        scores = [1-t.value for t in all_trials]
        nets   = [t.user_attrs.get('net_score', 0)  for t in all_trials]
        psps   = [t.user_attrs.get('psp_score', 0)  for t in all_trials]
        durs   = [t.user_attrs['proto']['stim_dur']*1000 for t in all_trials]
        e_f1s  = [t.user_attrs.get('E_f1', 0)       for t in all_trials]

        ax = axes[0]
        ax.scatter(range(len(scores)), scores, s=10, alpha=0.35, color=TEAL)
        ax.plot(range(len(scores)), np.maximum.accumulate(scores),
                color=TEAL, lw=2.5, label='best')
        ax.set_xlabel('Trial',       color='white', fontsize=12)
        ax.set_ylabel('Joint score', color='white', fontsize=12)
        ax.set_title('Convergence',  color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=10, framealpha=0.4)
        for sp in ax.spines.values(): sp.set_color('#444')

        ax = axes[1]
        sc = ax.scatter(nets, psps, c=scores, cmap='plasma', s=15, alpha=0.7)
        cb = plt.colorbar(sc, ax=ax)
        cb.ax.tick_params(colors='white', labelsize=10)
        cb.set_label('Joint score', color='white', fontsize=11)
        ax.set_xlabel('Network score', color='white', fontsize=12)
        ax.set_ylabel('PSP score',     color='white', fontsize=12)
        ax.set_title('Network vs PSP', color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        for sp in ax.spines.values(): sp.set_color('#444')

        ax = axes[2]
        sc2 = ax.scatter(durs, scores, c=e_f1s, cmap='viridis', s=15, alpha=0.7)
        cb2 = plt.colorbar(sc2, ax=ax)
        cb2.ax.tick_params(colors='white', labelsize=10)
        cb2.set_label('E F1', color='white', fontsize=11)
        ax.axvline(self.sim.bio.tau_ca_rise*1000, color=CORAL,
                   lw=1.5, ls='--', alpha=0.8,
                   label=f'τ_ca_rise={self.sim.bio.tau_ca_rise*1000:.0f}ms')
        ax.set_xlabel('stim_dur (ms)', color='white', fontsize=12)
        ax.set_ylabel('Joint score',   color='white', fontsize=12)
        ax.set_title('Duration vs score\n(colour=E F1)',
                     color='white', fontsize=13)
        ax.tick_params(colors='white', labelsize=11)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=10, framealpha=0.4)
        for sp in ax.spines.values(): sp.set_color('#444')

        plt.tight_layout()
        plt.savefig('joint_convergence.png', dpi=150,
                    bbox_inches='tight', facecolor=DARK)
        plt.show()
        print("Saved joint_convergence.png")
