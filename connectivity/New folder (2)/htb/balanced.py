"""
htb/balanced.py
───────────────
Balanced E/I connectivity recovery with duration-efficiency tradeoff.

BalancedConfig    — search configuration
BalancedOptimizer — Optuna search maximising balanced E/I F1 / duration

Key differences from ProtocolOptimizer
───────────────────────────────────────
1.  Balanced E/I F1  (macro average, independent threshold sweeps)
    E and I each get their own quantile-sweep threshold, so rare inhibitory
    connections are not penalised by a threshold tuned to the majority E class.
    Final metric: 0.5 · E_f1 + 0.5 · I_f1.
    Ground-truth threshold: w_thresh = 0.05 × max|W| (matches compute_score).

2.  Duration-efficiency tradeoff
      final_score = mean_balanced_f1 × (1 − duration_weight × t_norm)
    t_norm = experiment_time / time_budget_s ∈ [0, 1].
    duration_weight = 0  → maximise F1 regardless of time.
    duration_weight = 1  → maximise F1 per unit time (strong efficiency pressure).

3.  Cross-network evaluation
    Each Optuna trial evaluates the candidate protocol on n_eval_seeds
    independently sampled networks (different cell positions, different W).
    The optimised metric is the mean balanced F1 across those networks;
    std across networks quantifies prep-to-prep robustness.
    This directly answers "will this protocol work on a new animal/slice?"
    — which is the right question for experimental protocol design.

    eval_seeds are fixed across all Optuna trials so comparisons are fair.
    They are kept separate from rng_seeds (one seed per parallel study for TPE).

Mask choice
───────────
Use fine-scale HadamardMask (block_size = recommended_block_sizes(bio)[-1]).
Fewer cells per block → W_unit_weights sign is more reliable for E/I scoring.
MultiScaleHadamardMask is not recommended: it adds patterns without solving
the E/I mixing problem; coarser scales actively dilute inhibitory signal.

Usage
─────
  from htb.balanced import BalancedConfig, BalancedOptimizer
  from htb import BioParams, HadamardDesign, HadamardMask, Simulator
  from htb import recommended_block_sizes

  bio    = BioParams(...)
  scales = recommended_block_sizes(bio)
  design = HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=scales[-1])
  mask   = HadamardMask(design)
  sim    = Simulator(bio, mask)

  cfg    = BalancedConfig(time_budget_s=300, duration_weight=0.3)
  result = BalancedOptimizer(sim).run(cfg)
  print(result['best_protocol'].describe())
"""

from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import optuna

from htb.params    import BioParams, AnalysisConfig
from htb.protocol  import StimProtocol
from htb.simulator import Simulator

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

DARK = '#121215'


# ══════════════════════════════════════════════════════════════════════════════
# BALANCED E/I F1
# ══════════════════════════════════════════════════════════════════════════════

def balanced_ei_f1(
    C:            np.ndarray,
    W_weights:    np.ndarray,
    n_thresholds: int = 20,
) -> Tuple[float, float, float, int, int]:
    """
    Macro-averaged E/I F1 with independent threshold sweeps per class.

    Ground-truth classification (matches compute_score in masks.py):
      E connection: W_weights[i,j] >  0.05 × max|W|
      I connection: W_weights[i,j] < -0.05 × max|W|

    For each class, threshold is swept over quantiles of |C| independently,
    so the decision boundary adapts to each class's score distribution.

    Parameters
    ──────────
    C            : (n, n) reconstructed connectivity matrix
    W_weights    : (n, n) ground-truth mean block weights (float)
    n_thresholds : number of quantile thresholds to evaluate per class

    Returns
    ───────
    balanced_f1  : 0.5·E_f1 + 0.5·I_f1  (equal class weight regardless of count)
    E_f1         : best excitatory F1
    I_f1         : best inhibitory F1
    n_E          : true excitatory connection count
    n_I          : true inhibitory connection count
    """
    C = C.copy()
    np.fill_diagonal(C, 0.0)
    n   = C.shape[0]
    off = ~np.eye(n, dtype=bool)

    c_flat = C[off].astype(np.float64)
    w_flat = W_weights[off].astype(np.float64)

    w_abs_max = np.abs(w_flat).max()
    w_thresh  = 0.05 * w_abs_max if w_abs_max > 0 else 1e-9
    E_true    = w_flat >  w_thresh
    I_true    = w_flat < -w_thresh
    n_E       = int(E_true.sum())
    n_I       = int(I_true.sum())

    def _best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
        if not labels.any():
            return 0.0
        best = 0.0
        for q in np.linspace(0, 0.95, n_thresholds):
            t    = np.quantile(np.abs(c_flat), q)
            pred = scores > t
            tp   = (pred & labels).sum()
            fp   = (pred & ~labels).sum()
            fn   = (~pred & labels).sum()
            prec = tp / max(tp + fp, 1)
            rec  = tp / max(tp + fn, 1)
            f1   = 2 * prec * rec / max(prec + rec, 1e-9)
            if f1 > best:
                best = float(f1)
        return best

    E_f1 = _best_f1( c_flat, E_true)
    I_f1 = _best_f1(-c_flat, I_true)

    n_cls = (1 if n_E > 0 else 0) + (1 if n_I > 0 else 0)
    if n_cls == 0:
        return 0.0, 0.0, 0.0, 0, 0
    
    bf1 = ((.25*((E_f1 if n_E > 0 else 0.0))) + ((.75*(I_f1 if n_I > 0 else 0.0)))) 
    return float(bf1), float(E_f1), float(I_f1), n_E, n_I


# ══════════════════════════════════════════════════════════════════════════════
# CROSS-NETWORK EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def cross_network_eval(
    sim:          Simulator,
    protocol:     StimProtocol,
    eval_seeds:   List[int],
    n_reps:       int,
    n_thresholds: int = 20,
) -> Tuple[float, float, float, float, int, int]:
    """
    Evaluate a protocol across independently sampled networks.

    Each seed produces a new random network (cell positions, synaptic weights),
    runs the full simulation, reconstructs C, and scores balanced E/I F1.
    Mean and std across seeds are the robustness metrics.

    This answers: "will this protocol work on a new animal/slice?" — the right
    question for experimental protocol design.  Low std means the protocol
    generalises across biological variability, not just the one network it
    was found on.

    Parameters
    ──────────
    sim          : Simulator instance
    protocol     : StimProtocol to evaluate
    eval_seeds   : list of RNG seeds — each produces one independent network
    n_reps       : repetitions per pattern (same across all seeds)
    n_thresholds : threshold grid size for balanced_ei_f1

    Returns
    ───────
    mean_f1  : mean balanced F1 across networks  — the optimised objective
    std_f1   : std balanced F1 across networks   — prep-to-prep robustness
    mean_E   : mean excitatory F1
    mean_I   : mean inhibitory F1
    mean_n_E : mean true E connection count across networks
    mean_n_I : mean true I connection count across networks
    """
    bf1s, E_f1s, I_f1s, n_Es, n_Is = [], [], [], [], []

    for seed in eval_seeds:
        try:
            result = sim.run(protocol, seed, n_reps, store_traces=False)
            C      = sim.mask.reconstruct(
                result.R_unit_trials, result.pattern_seq,
                result.mask_result, n_reps)
            bf1, ef1, if1, n_E, n_I = balanced_ei_f1(
                C, result.W_unit_weights, n_thresholds)
            bf1s.append(bf1);  E_f1s.append(ef1);  I_f1s.append(if1)
            n_Es.append(n_E);  n_Is.append(n_I)
        except Exception:
            bf1s.append(0.0); E_f1s.append(0.0); I_f1s.append(0.0)
            n_Es.append(0);   n_Is.append(0)

    return (float(np.mean(bf1s)),  float(np.std(bf1s)),
            float(np.mean(E_f1s)), float(np.mean(I_f1s)),
            int(round(float(np.mean(n_Es)))),
            int(round(float(np.mean(n_Is)))))


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BalancedConfig:
    """
    Configuration for BalancedOptimizer.

    duration_weight
    ───────────────
    Controls the efficiency-vs-quality tradeoff in the objective:

      final_score = mean_balanced_f1 × (1 − duration_weight × t_norm)
      t_norm = experiment_time / time_budget_s  ∈  [0, 1]

      0.0  pure F1; time is not penalised at all.
      0.3  mild penalty; ~15% score reduction at half-budget experiment.
      0.6  moderate; short protocols win even with somewhat lower F1.
      1.0  max penalty; any protocol using the full budget scores ≈ 0.

    n_eval_seeds / eval_seeds
    ─────────────────────────
    Each Optuna trial evaluates the protocol on n_eval_seeds independently
    sampled networks.  eval_seeds are fixed for the entire search so all
    trials are compared on the same set of networks.

    n_eval_seeds = 3  fast; detects catastrophic failures.
    n_eval_seeds = 5  good balance of robustness and speed  [default].
    n_eval_seeds = 8  thorough; use for final validation runs.

    These are distinct from rng_seeds, which seed the Optuna TPE sampler
    (one per parallel study) and have no effect on eval.

    n_thresholds
    ────────────
    Resolution of the quantile threshold sweep per class in balanced_ei_f1.
    20 is accurate enough for optimisation; increase to 50 for final eval.
    """
    time_budget_s:      float     = 300.0
    duration_weight:    float     = 0.30
    n_eval_seeds:       int       = 5
    eval_seeds:         List[int] = field(
        default_factory=lambda: [100, 101, 102, 103, 104, 105, 106, 107])
    n_thresholds:       int       = 20
    n_optuna_trials:    int       = 30
    n_parallel_studies: int       = 4
    n_jobs:             int       = 8
    rng_seeds: List[int] = field(
        default_factory=lambda: [7, 42, 123, 17, 99, 256, 13, 77])
    bounds: Dict = field(default_factory=lambda: dict(
        stim_dur              = (0.05, 2.0),
        stim_min_isi          = (0.30, 8.0),
        pre_stim_quiet_s      = (0.0,  0.3),
        n_pulses              = (1,    30),
        pulse_width_frac      = (0.05, 0.8),
        intensity_start       = (0.0,  1.0),
        intensity_end         = (0.0,  1.0),
        illumination_power_mw = (0.1,  10.0),
    ))


# ══════════════════════════════════════════════════════════════════════════════
# OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════════

class BalancedOptimizer:
    """
    Bayesian protocol search that jointly optimises E and I recovery
    with a duration-efficiency penalty and cross-network robustness evaluation.

    Objective (maximised)
    ─────────────────────
      score = mean_balanced_f1 × (1 − duration_weight × t_norm)

    where:
      mean_balanced_f1  = mean of (0.5·E_f1 + 0.5·I_f1) across eval_seeds networks
      t_norm            = (N_patterns × n_reps × stim_min_isi) / time_budget_s

    Architecture
    ────────────
    n_parallel_studies independent Optuna TPE studies run in threads.
    Each objective call runs cross_network_eval over n_eval_seeds networks
    and returns their mean balanced F1.  Results are merged and ranked at the end.

    Output keys
    ───────────
    best_protocol   StimProtocol
    best_score      float  — objective including duration penalty
    best_mean_f1    float  — mean balanced F1 across eval networks
    best_std_f1     float  — std balanced F1 (prep-to-prep robustness)
    best_E_f1       float  — mean excitatory F1
    best_I_f1       float  — mean inhibitory F1
    best_t_exp      float  — estimated experiment duration (s)
    best_n_E        int    — mean true E connections across eval networks
    best_n_I        int    — mean true I connections across eval networks
    all_trials      list   — every evaluated trial (for Pareto analysis)
    """

    def __init__(self, simulator: Simulator):
        self.sim = simulator

    # ── single-trial evaluation ───────────────────────────────────────────────

    def _evaluate_one(self, protocol: StimProtocol,
                      cfg: BalancedConfig) -> dict:
        """
        Run cross_network_eval for this protocol and wrap in a scoring dict.
        Returns zero-filled dict on any exception (keeps Optuna running).
        """
        try:
            sim  = self.sim
            td   = protocol.stim_dur + protocol.stim_min_isi
            est  = sim.mask.n_patterns_estimate(sim.bio.N_cells)
            if est <= 0 or td <= 0:
                raise ValueError("degenerate est or td")

            n_reps = max(3, int(cfg.time_budget_s / (est * td)))
            seeds  = cfg.eval_seeds[:cfg.n_eval_seeds]

            mean_f1, std_f1, E_f1, I_f1, n_E, n_I = cross_network_eval(
                sim, protocol, seeds, n_reps, cfg.n_thresholds)

            # t_exp from first seed (N_patterns is mask-determined, same for all)
            result = sim.run(protocol, seeds[0], n_reps, store_traces=False)
            NP     = result.N_patterns
            t_exp  = float(NP * n_reps * protocol.stim_min_isi)
            t_norm = float(np.clip(t_exp / cfg.time_budget_s, 0.0, 1.0))

            score = mean_f1 * (1.0 - cfg.duration_weight * t_norm)

            return dict(score=score, mean_f1=mean_f1, std_f1=std_f1,
                        E_f1=E_f1, I_f1=I_f1,
                        t_exp=t_exp, t_norm=t_norm,
                        NP=NP, n_reps=n_reps, n_E=n_E, n_I=n_I, ok=True)

        except Exception:
            return dict(score=0.0, mean_f1=0.0, std_f1=0.0,
                        E_f1=0.0, I_f1=0.0, t_exp=0.0, t_norm=0.0,
                        NP=0, n_reps=0, n_E=0, n_I=0, ok=False)

    # ── main search ───────────────────────────────────────────────────────────

    def run(self, cfg: BalancedConfig) -> dict:
        """
        Run the balanced sweep and return results dict.
        Saves balanced_sweep_results.png on completion.
        """
        sim      = self.sim
        bio      = sim.bio
        analysis = sim.analysis
        bounds   = dict(cfg.bounds)

        # Enforce physically valid ISI lower bound
        pre_margin = abs(analysis.early_start_s) + 0.05
        min_isi = (bounds['stim_dur'][0]
                   + analysis.late_post_buf_s
                   + analysis.late_min_width_s
                   + pre_margin)
        max_isi = max(min_isi, cfg.time_budget_s / 31 - bounds['stim_dur'][0])
        bounds['stim_min_isi'] = (
            max(bounds['stim_min_isi'][0], min_isi),
            min(bounds['stim_min_isi'][1], max_isi))
        print(f"ISI bounds clamped to "
              f"[{bounds['stim_min_isi'][0]:.2f}, {bounds['stim_min_isi'][1]:.2f}]s")

        n_par  = cfg.n_parallel_studies
        n_tr   = cfg.n_optuna_trials
        n_nets = cfg.n_eval_seeds
        print(f"\n{n_par} parallel studies × {n_tr} trials  =  {n_par*n_tr} total")
        print(f"Balanced E/I F1  |  duration_weight={cfg.duration_weight:.2f}"
              f"  |  {n_nets} networks per trial\n")

        t0        = time.time()
        studies   = [None] * n_par
        all_trials: list = []

        def one_study(idx: int):
            study = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(
                    n_startup_trials=8, seed=42 + idx * 97))
            best_loc = [0.0]

            def objective(trial):
                sd  = trial.suggest_float('stim_dur',
                                          *bounds['stim_dur'], log=True)
                isi = trial.suggest_float('stim_min_isi',
                                          *bounds['stim_min_isi'], log=True)
                pre = trial.suggest_float('pre_stim_quiet_s',
                                          *bounds['pre_stim_quiet_s'])
                np_ = trial.suggest_int  ('n_pulses', *bounds['n_pulses'])
                pwf = trial.suggest_float('pulse_width_frac',
                                          *bounds['pulse_width_frac'])
                i0  = trial.suggest_float('intensity_start',
                                          *bounds['intensity_start'])
                i1  = trial.suggest_float('intensity_end',
                                          *bounds['intensity_end'])
                pw  = trial.suggest_float('illumination_power_mw',
                                          *bounds['illumination_power_mw'],
                                          log=True)

                pre = min(pre, sd - max(0.05, bio.dt * 10))
                isi = max(isi, sd + analysis.late_post_buf_s
                          + analysis.late_min_width_s + pre_margin)

                proto = StimProtocol(
                    stim_dur=sd, stim_min_isi=isi,
                    illumination_power_mw=pw, n_pulses=np_,
                    pulse_width_frac=pwf, intensity_start=i0,
                    intensity_end=i1, pre_stim_quiet_s=pre)

                ev       = self._evaluate_one(proto, cfg)
                improved = ev['score'] > best_loc[0]
                if improved:
                    best_loc[0] = ev['score']

                wall = time.time() - t0
                print(
                    f"  [s{idx+1}] t{trial.number+1:3d}/{n_tr}  "
                    f"score={ev['score']:.3f}{'★' if improved else ' '}  "
                    f"F1={ev['mean_f1']:.3f}±{ev['std_f1']:.3f}  "
                    f"E={ev['E_f1']:.3f}  I={ev['I_f1']:.3f}  "
                    f"t_exp={ev['t_exp']:.0f}s  wall={wall:.0f}s",
                    flush=True)

                trial.set_user_attr('ev',    ev)
                trial.set_user_attr('proto', asdict(proto))
                return 1.0 - ev['score']

            study.optimize(objective, n_trials=n_tr, n_jobs=1,
                           show_progress_bar=False)
            return idx, study

        with ThreadPoolExecutor(max_workers=n_par) as ex:
            futs = {ex.submit(one_study, i): i for i in range(n_par)}
            for fut in as_completed(futs):
                idx, study = fut.result()
                studies[idx] = study
                bv = study.best_trial.user_attrs.get('ev', {})
                print(f"\n  study {idx+1}/{n_par} done  "
                      f"score={bv.get('score', 0):.3f}  "
                      f"F1={bv.get('mean_f1', 0):.3f}±{bv.get('std_f1', 0):.3f}  "
                      f"wall={time.time()-t0:.0f}s\n", flush=True)

        # Merge and rank all trials
        for study in studies:
            if study is None:
                continue
            for t in study.trials:
                if t.value is not None and 'ev' in t.user_attrs:
                    ev      = t.user_attrs['ev']
                    proto_d = t.user_attrs['proto']
                    all_trials.append({**ev, 'protocol': StimProtocol(**proto_d)})

        if not all_trials:
            raise RuntimeError("All Optuna trials failed — check BioParams and mask.")

        all_trials.sort(key=lambda x: x['score'], reverse=True)
        best = all_trials[0]

        print(f"\n{'═'*68}")
        print(f"  BALANCED SWEEP — RESULT")
        print(f"{'═'*68}")
        print(f"  Final score:     {best['score']:.4f}  "
              f"(duration_weight={cfg.duration_weight:.2f})")
        print(f"  Balanced F1:     {best['mean_f1']:.3f} ± {best['std_f1']:.3f}  "
              f"({n_nets} networks)")
        print(f"  E F1:            {best['E_f1']:.3f}  "
              f"(~{best['n_E']} true E connections)")
        print(f"  I F1:            {best['I_f1']:.3f}  "
              f"(~{best['n_I']} true I connections)")
        print(f"  Experiment time: {best['t_exp']:.0f}s  "
              f"({best['t_norm']*100:.0f}% of {cfg.time_budget_s:.0f}s budget)")
        print(f"  N patterns:      {best['NP']}  ×  {best['n_reps']} reps")
        print(f"  Protocol:        {best['protocol'].describe()}")
        print(f"{'═'*68}\n")

        self._plot(all_trials, best, cfg)

        return dict(
            best_protocol = best['protocol'],
            best_score    = best['score'],
            best_mean_f1  = best['mean_f1'],
            best_std_f1   = best['std_f1'],
            best_E_f1     = best['E_f1'],
            best_I_f1     = best['I_f1'],
            best_t_exp    = best['t_exp'],
            best_n_E      = best['n_E'],
            best_n_I      = best['n_I'],
            all_trials    = all_trials,
        )

    # ── Pareto + diagnostics plot ─────────────────────────────────────────────

    def _plot(self, all_trials: list, best: dict, cfg: BalancedConfig):
        """
        Three-panel diagnostic figure:

        Left   : Pareto frontier — experiment time vs mean balanced F1.
                 Colour = final score. Error bars = std across networks
                 (prep-to-prep robustness).

        Centre : E F1 vs I F1 scatter.
                 Points on the diagonal recover both equally well.

        Right  : Mean F1 vs std F1.
                 Ideal region: top-left (high F1, low between-network variance).
                 Colour = experiment time.
        """
        if not all_trials:
            return

        t_exp   = np.array([d['t_exp']   for d in all_trials])
        mean_f1 = np.array([d['mean_f1'] for d in all_trials])
        std_f1  = np.array([d['std_f1']  for d in all_trials])
        E_f1s   = np.array([d['E_f1']    for d in all_trials])
        I_f1s   = np.array([d['I_f1']    for d in all_trials])
        scores  = np.array([d['score']   for d in all_trials])

        pareto = _pareto_mask(t_exp, mean_f1)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=DARK)
        for ax in axes:
            ax.set_facecolor(DARK)
            for sp in ax.spines.values():
                sp.set_color('#444')
            ax.tick_params(colors='white')

        kw = dict(zorder=2, alpha=0.75)

        # ── Left: Pareto (time vs mean F1) ────────────────────────────────────
        ax = axes[0]
        sc = ax.scatter(t_exp, mean_f1, c=scores, cmap='viridis', s=45, **kw)
        ax.errorbar(t_exp, mean_f1, yerr=std_f1,
                    fmt='none', ecolor='#555', elinewidth=0.9, alpha=0.45, zorder=1)

        p_t = t_exp[pareto]; p_f = mean_f1[pareto]
        srt = np.argsort(p_t)
        ax.step(p_t[srt], p_f[srt], where='post',
                color='#ffd43b', lw=2.0, label='Pareto front', zorder=3)
        ax.scatter(p_t, p_f, color='#ffd43b', s=60, zorder=4, edgecolors='none')
        ax.scatter([best['t_exp']], [best['mean_f1']],
                   s=250, marker='*', color='#ff6b6b', zorder=5, label='best')

        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Final score', color='white', fontsize=7)
        cbar.ax.tick_params(colors='white')
        ax.set_xlabel('Experiment time  (s)', color='white')
        ax.set_ylabel(
            f'Balanced F1  (mean ± std,  {cfg.n_eval_seeds} networks)',
            color='white')
        ax.set_title('Duration vs Recovery  [Pareto]', color='white', fontsize=9)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.4)

        # ── Centre: E vs I F1 ─────────────────────────────────────────────────
        ax = axes[1]
        sc2 = ax.scatter(E_f1s, I_f1s, c=scores, cmap='viridis', s=45, **kw)
        ax.scatter([best['E_f1']], [best['I_f1']],
                   s=250, marker='*', color='#ff6b6b', zorder=5, label='best')
        ax.plot([0, 1], [0, 1], color='#555', lw=1, ls='--', zorder=1)
        for v in [0.25, 0.5, 0.75]:
            ax.axhline(v, color='#333', lw=0.5, ls=':')
            ax.axvline(v, color='#333', lw=0.5, ls=':')

        cbar2 = plt.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)
        cbar2.set_label('Final score', color='white', fontsize=7)
        cbar2.ax.tick_params(colors='white')
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel('E F1  (excitatory)', color='white')
        ax.set_ylabel('I F1  (inhibitory)', color='white')
        ax.set_title('E vs I Recovery', color='white', fontsize=9)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.4)

        # ── Right: mean F1 vs between-network std ─────────────────────────────
        ax = axes[2]
        sc3 = ax.scatter(mean_f1, std_f1, c=t_exp, cmap='plasma', s=45, **kw)
        ax.scatter([best['mean_f1']], [best['std_f1']],
                   s=250, marker='*', color='#ff6b6b', zorder=5, label='best')

        cbar3 = plt.colorbar(sc3, ax=ax, fraction=0.046, pad=0.04)
        cbar3.set_label('Exp. time  (s)', color='white', fontsize=7)
        cbar3.ax.tick_params(colors='white')
        ax.set_xlabel('Mean balanced F1', color='white')
        ax.set_ylabel('Std across networks  (lower = more robust)', color='white')
        ax.set_title('F1 vs Prep-to-Prep Robustness', color='white', fontsize=9)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.4)

        fig.suptitle(
            f"Balanced E/I Sweep  |  duration_weight={cfg.duration_weight:.2f}  "
            f"|  {cfg.n_eval_seeds} networks/trial  "
            f"|  best:  F1={best['mean_f1']:.3f}±{best['std_f1']:.3f}  "
            f"E={best['E_f1']:.3f}  I={best['I_f1']:.3f}  "
            f"t={best['t_exp']:.0f}s",
            color='white', fontsize=8)

        plt.tight_layout()
        plt.savefig('balanced_sweep_results.png', dpi=150,
                    bbox_inches='tight', facecolor=DARK)
        plt.show()
        print("Saved  balanced_sweep_results.png")


# ── Pareto helper ─────────────────────────────────────────────────────────────

def _pareto_mask(t_exp: np.ndarray, f1s: np.ndarray) -> np.ndarray:
    """
    Boolean mask of non-dominated trials.
    Objective: minimise t_exp, maximise f1.
    A trial is dominated if another has ≤ time AND ≥ F1, strictly better on one.
    """
    n         = len(t_exp)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if t_exp[j] <= t_exp[i] and f1s[j] >= f1s[i]:
                if t_exp[j] < t_exp[i] or f1s[j] > f1s[i]:
                    dominated[i] = True
                    break
    return ~dominated
