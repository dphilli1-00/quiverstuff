"""
hadamard/analysis.py
────────────────────
ProtocolOptimizer   — Bayesian search for best StimProtocol
PrepVariability     — F1 distribution across random preps + power analysis
SensitivityAnalyzer — sweep each BioParam → sensitivity ranking
DrugScreenSimulator — control vs perturbed BioParams

DEFAULT_PARAM_SWEEPS — standard BioParam sweep ranges
DEFAULT_TREATMENTS   — standard drug screen perturbations
"""

from __future__ import annotations

import copy
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import optuna
from joblib import Parallel, delayed
from scipy import stats
from dataclasses import asdict

from htb.params    import BioParams, AnalysisConfig
from htb.protocol  import StimProtocol
from htb.simulator import Simulator

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

DARK = '#121215'

DEFAULT_PARAM_SWEEPS = {
    'w_excit_mean':  (0.1,  2.0,  True,  'Excitatory weight',      'Hz/spike'),
    'conn_prob':     (0.05, 0.40, False, 'Connection probability', ''),
    'r_spont':       (0.1,  5.0,  True,  'Spontaneous rate',       'Hz'),
    'dF_F_max':      (0.5,  5.0,  False, 'Peak dF/F',              ''),
    'tau_ca_rise':   (0.02, 0.20, True,  'Ca rise τ',              's'),
    'tau_ca_decay':  (0.20, 2.00, True,  'Ca decay τ',             's'),
    'noise_sigma':   (0.01, 0.15, True,  'Noise σ',                'dF/F'),
    'N_cells':       (50,   200,  False, 'Cells in FOV',           ''),
    'neuropil_r':    (0.0,  1.0,  False, 'Neuropil contamination', ''),
}

DEFAULT_TREATMENTS = {
    'synaptic_blockade_50pct': {'w_excit_mean': 0.50},
    'synaptic_blockade_25pct': {'w_excit_mean': 0.75},
    'synapse_loss_30pct':      {'conn_prob':    0.70},
    'activity_suppression':    {'r_spont':      0.30},
    'mixed_insult':            {'w_excit_mean': 0.70, 'conn_prob': 0.80},
}


# ── Protocol Optimizer ────────────────────────────────────────────────────────

@dataclass
class OptimizeConfig:
    time_budget_s:      float = 300.0
    F1_target:          float = 0.90
    n_optuna_trials:    int   = 25
    n_parallel_studies: int   = 4
    n_jobs:             int   = 8
    rng_seeds: List[int] = field(
        default_factory=lambda: [7, 42, 123, 17, 99, 256, 13, 77])
    bounds: Dict = field(default_factory=lambda: dict(
        stim_dur              = (0.05, 2.0),
        stim_min_isi          = (0.3,  8.0),
        pre_stim_quiet_s      = (0.0,  0.3),
        n_pulses              = (1,    30),
        pulse_width_frac      = (0.05, 0.8),
        intensity_start       = (0.0,  1.0),
        intensity_end         = (0.0,  1.0),
        illumination_power_mw = (0.1,  10.0),
    ))


class ProtocolOptimizer:
    """
    Bayesian search for the best StimProtocol within a time budget.
    Runs n_parallel_studies independent optuna studies simultaneously.
    """

    def __init__(self, simulator: Simulator):
        self.sim = simulator

    def run(self, cfg: OptimizeConfig) -> dict:
        sim = self.sim; bio = sim.bio; analysis = sim.analysis
        bounds = copy.deepcopy(cfg.bounds)

        pre_margin = abs(analysis.early_start_s) + 0.05
        min_isi    = (bounds['stim_dur'][0] + analysis.late_post_buf_s +
                      analysis.late_min_width_s + pre_margin)
        max_isi    = max(min_isi, cfg.time_budget_s/31 - bounds['stim_dur'][0])
        bounds['stim_min_isi'] = (max(bounds['stim_min_isi'][0], min_isi),
                                  min(bounds['stim_min_isi'][1], max_isi))
        print(f"ISI bounds: [{bounds['stim_min_isi'][0]:.2f}, {bounds['stim_min_isi'][1]:.2f}]s")

        n_par = cfg.n_parallel_studies; n_tr = cfg.n_optuna_trials
        print(f"\n{n_par} parallel studies × {n_tr} trials = {n_par*n_tr} total\n")

        t0 = time.time(); studies = [None]*n_par; best_global = [0.0]

        def one_study(idx):
            rng_seed = cfg.rng_seeds[idx % len(cfg.rng_seeds)]
            study    = optuna.create_study(
                direction='minimize',
                sampler=optuna.samplers.TPESampler(n_startup_trials=8,
                                                   seed=42+idx*97))
            best_local = [0.0]; t_s = [time.time()]

            def objective(trial):
                sd  = trial.suggest_float('stim_dur',         *bounds['stim_dur'],         log=True)
                isi = trial.suggest_float('stim_min_isi',     *bounds['stim_min_isi'],      log=True)
                pre = trial.suggest_float('pre_stim_quiet_s', *bounds['pre_stim_quiet_s'])
                np_ = trial.suggest_int  ('n_pulses',         *bounds['n_pulses'])
                pwf = trial.suggest_float('pulse_width_frac', *bounds['pulse_width_frac'])
                i0_ = trial.suggest_float('intensity_start',  *bounds['intensity_start'])
                i1_ = trial.suggest_float('intensity_end',    *bounds['intensity_end'])
                pw  = trial.suggest_float('illumination_power_mw',
                                          *bounds['illumination_power_mw'], log=True)
                pre = min(pre, sd - max(0.05, bio.dt*10))
                isi = max(isi, sd + analysis.late_post_buf_s +
                          analysis.late_min_width_s + pre_margin)
                proto = StimProtocol(stim_dur=sd, stim_min_isi=isi,
                                     illumination_power_mw=pw, n_pulses=np_,
                                     pulse_width_frac=pwf, intensity_start=i0_,
                                     intensity_end=i1_, pre_stim_quiet_s=pre)
                f1 = sim.evaluate(proto, rng_seed, cfg.time_budget_s)
                improved = f1 > best_local[0]
                if improved: best_local[0] = f1
                wall = time.time()-t_s[0]; n = trial.number+1
                print(f"  [s{idx+1}] t{n:3d}/{n_tr}  F1={f1:.3f}"
                      f"{'★' if improved else ' '}  "
                      f"{proto.describe()[:55]}  wall={wall:.0f}s", flush=True)
                trial.set_user_attr('f1', f1)
                trial.set_user_attr('proto', asdict(proto))
                return 1.0 - f1

            study.optimize(objective, n_trials=n_tr, n_jobs=1,
                           show_progress_bar=False)
            return idx, study

        with ThreadPoolExecutor(max_workers=n_par) as ex:
            for fut in as_completed({ex.submit(one_study, i): i
                                     for i in range(n_par)}):
                idx, study = fut.result()
                studies[idx] = study
                bf1 = study.best_trial.user_attrs['f1']
                best_global[0] = max(best_global[0], bf1)
                print(f"\n  study {idx+1}/{n_par} done  F1={bf1:.3f}  "
                      f"global_best={best_global[0]:.3f}  "
                      f"wall={time.time()-t0:.0f}s\n", flush=True)

        all_trials = sorted(
            [t for s in studies if s for t in s.trials if t.value is not None],
            key=lambda t: t.value)
        best_f1    = all_trials[0].user_attrs['f1']
        best_proto = StimProtocol(**all_trials[0].user_attrs['proto'])

        self._print_result(best_f1, best_proto, cfg, len(all_trials), time.time()-t0)
        self._plot_convergence(studies, all_trials, best_f1, cfg.F1_target, n_par)
        best_proto.plot(bio, sim.analysis, f1=best_f1, save_path='sweep_best_waveform.png')
        return dict(best_f1=best_f1, best_protocol=best_proto,
                    all_trials=all_trials, studies=studies)

    def _print_result(self, best_f1, proto, cfg, n_trials, elapsed):
        bio = self.sim.bio; a = self.sim.analysis
        late_s = max(a.late_start_s, proto.stim_dur + a.late_post_buf_s)
        print(f"\n{'='*70}")
        print(f"RESULT  ({cfg.time_budget_s}s = {cfg.time_budget_s/60:.1f}min  "
              f"|  {n_trials} trials  |  {elapsed:.0f}s search)")
        print(f"{'='*70}")
        ok = '[OK] ACHIEVED' if best_f1 >= cfg.F1_target else '[--] not achieved'
        print(f"Best F1: {best_f1:.3f}  ({ok}  target={cfg.F1_target})")
        print(f"\n  {proto.describe()}")
        print(f"  active_window:  {proto.active_window_s:.3f}s")
        print(f"  late_window:    {late_s:.3f}–"
              f"{max(late_s+a.late_min_width_s, a.late_end_s):.3f}s")
        print(f"  neural drive:   "
              f"{proto.illumination_power_mw*bio.opsin_sensitivity_hz_per_mw:.0f}Hz")
        print(f"  mask:           {self.sim.mask}")

    def _plot_convergence(self, studies, all_trials, best_f1, target, n_par):
        pal = ['#ff6b6b','#51cf66','#74c0fc','#ffd43b',
               '#cc5de8','#ff922b','#20c997','#f06595']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), facecolor=DARK)
        for ax in (ax1, ax2): ax.set_facecolor(DARK)
        f1s = [1-t.value for t in all_trials]
        ax1.scatter(range(1,len(f1s)+1), f1s, s=12, alpha=0.35, color='#5599ff')
        ax1.plot(range(1,len(f1s)+1), np.maximum.accumulate(f1s), color='#ffaa22', lw=2)
        ax1.axhline(target, color='white', ls='--', lw=1)
        ax1.set_xlabel('Trial', color='white'); ax1.set_ylabel('F1', color='white')
        ax1.set_title('All trials (merged)', color='white', fontsize=9)
        ax1.tick_params(colors='white'); ax1.set_ylim(0, 1.05)
        for sp in ax1.spines.values(): sp.set_color('#444')
        for si, s in enumerate(studies):
            if not s: continue
            sf1 = [1-t.value for t in s.trials if t.value is not None]
            ax2.plot(range(1,len(sf1)+1), np.maximum.accumulate(sf1),
                     color=pal[si%len(pal)], lw=1.5, label=f's{si+1}')
        ax2.axhline(target, color='white', ls='--', lw=1)
        ax2.set_xlabel('Trial', color='white'); ax2.set_ylabel('Best F1', color='white')
        ax2.set_title('Per-study convergence', color='white', fontsize=9)
        ax2.tick_params(colors='white'); ax2.set_ylim(0, 1.05)
        ax2.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.4)
        for sp in ax2.spines.values(): sp.set_color('#444')
        fig.suptitle(f'{n_par} studies  |  best F1={best_f1:.3f}  |  {self.sim.mask}',
                     color='white', fontsize=10)
        plt.tight_layout()
        plt.savefig('sweep_f1_curves.png', dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show(); print("Saved sweep_f1_curves.png")


# ── Prep Variability ──────────────────────────────────────────────────────────

class PrepVariability:
    """F1 distribution across N random network seeds + power analysis."""

    def __init__(self, simulator: Simulator):
        self.sim = simulator

    def run(self, protocol: StimProtocol, n_preps: int = 50,
            time_budget_s: float = 300.0, n_jobs: int = 8) -> dict:
        sim = self.sim
        print(f"\n{'='*60}\nPREP VARIABILITY  ({sim.mask})\n{'='*60}")
        print(f"{protocol.describe()}\n{n_preps} preps  |  {time_budget_s}s budget\n")
        t0  = time.time()
        f1s = np.array(Parallel(n_jobs=n_jobs, prefer='threads')(
            delayed(sim.evaluate)(protocol, s, time_budget_s)
            for s in range(n_preps)))
        mf = f1s.mean(); sf = f1s.std()
        p10, p90 = np.percentile(f1s, [10, 90])
        frac_08  = (f1s >= 0.8).mean()
        print(f"Done in {time.time()-t0:.0f}s")
        print(f"  Mean±SD:  {mf:.3f} ± {sf:.3f}  |  P10–P90: {p10:.3f}–{p90:.3f}")
        print(f"  Frac≥0.8: {frac_08:.1%}")
        print(f"\n  Power (α=0.05, 80%):")
        for d in [0.05, 0.10, 0.15, 0.20]:
            print(f"    ΔF1={d:.2f}: {self._power_n(sf, d)} preps/condition")
        result = dict(f1_vals=f1s, mean_f1=mf, std_f1=sf,
                      frac_08=float(frac_08), n_preps=n_preps)
        self._plot(result)
        with open('variability_results.json', 'w') as f:
            json.dump({**result, 'f1_vals': f1s.tolist()}, f, indent=2)
        print("Saved variability_results.json")
        return result

    @staticmethod
    def _power_n(sigma, delta, alpha=0.05, power=0.80):
        from scipy.stats import norm
        z = norm.ppf(1-alpha/2) + norm.ppf(power)
        return int(np.ceil((z * sigma / delta)**2))

    def _plot(self, r):
        f1s = r['f1_vals']; mf = r['mean_f1']; sf = r['std_f1']
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor=DARK)
        ax = axes[0]; ax.set_facecolor(DARK)
        ax.hist(f1s, bins=np.linspace(0,1,21), color='#5599ff', alpha=0.8)
        ax.axvline(mf, color='#ffaa22', lw=2, label=f'mean={mf:.3f}')
        ax.axvline(np.median(f1s), color='#51cf66', lw=1.5, ls='--')
        ax.axvline(0.8, color='white', lw=1, ls=':')
        ax.set_xlabel('F1', color='white'); ax.set_ylabel('Count', color='white')
        ax.set_title(f'F1 distribution ({r["n_preps"]} preps)', color='white', fontsize=9)
        ax.tick_params(colors='white'); ax.set_xlim(0,1)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.5)
        for sp in ax.spines.values(): sp.set_color('#444')
        ax = axes[1]; ax.set_facecolor(DARK)
        sf_ = np.sort(f1s); cdf = np.arange(1,len(sf_)+1)/len(sf_)
        ax.plot(sf_, cdf, color='#5599ff', lw=2)
        ax.axvline(0.8, color='white', lw=1, ls=':')
        ax.axhline(r['frac_08'], color='#ffaa22', lw=1, ls='--',
                   label=f'{r["frac_08"]:.0%} ≥ 0.8')
        ax.set_xlabel('F1', color='white'); ax.set_ylabel('CDF', color='white')
        ax.set_title('CDF', color='white', fontsize=9)
        ax.tick_params(colors='white'); ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.5)
        for sp in ax.spines.values(): sp.set_color('#444')
        ax = axes[2]; ax.set_facecolor(DARK)
        deltas = np.linspace(0.02, 0.30, 30)
        ax.plot(deltas, [self._power_n(sf, d) for d in deltas], color='#ff6b6b', lw=2)
        ax.axhline(5,  color='#51cf66', lw=1, ls='--', label='n=5')
        ax.axhline(10, color='#ffaa22', lw=1, ls='--', label='n=10')
        ax.set_xlabel('Detectable ΔF1', color='white')
        ax.set_ylabel('Preps/condition', color='white')
        ax.set_title('Power (α=0.05, 80%)', color='white', fontsize=9)
        ax.tick_params(colors='white'); ax.set_ylim(0, 50)
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=7, framealpha=0.5)
        for sp in ax.spines.values(): sp.set_color('#444')
        fig.suptitle(f'Prep variability  |  F1={mf:.3f}±{sf:.3f}',
                     color='white', fontsize=10)
        plt.tight_layout()
        plt.savefig('variability_results.png', dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show(); print("Saved variability_results.png")


# ── Sensitivity Analyzer ──────────────────────────────────────────────────────

class SensitivityAnalyzer:
    """Sweep each BioParam to rank their impact on F1."""

    def __init__(self, simulator: Simulator):
        self.sim = simulator

    def run(self, protocol: StimProtocol,
            param_sweeps: dict = None,
            n_values: int = 8, n_seeds: int = 10,
            time_budget_s: float = 300.0, n_jobs: int = 8) -> dict:
        sim = self.sim; sweeps = param_sweeps or DEFAULT_PARAM_SWEEPS
        print(f"\n{'='*60}\nSENSITIVITY ANALYSIS  ({sim.mask})\n{'='*60}")
        baseline = float(np.mean([sim.evaluate(protocol, s, time_budget_s)
                                  for s in range(n_seeds)]))
        print(f"Baseline F1 = {baseline:.3f}\n")
        results = {}
        for name, (lo, hi, log_, label, units) in sweeps.items():
            vals = (np.geomspace if log_ else np.linspace)(lo, hi, n_values)
            print(f"  {label}...", flush=True)
            means, stds = [], []
            for v in vals:
                sim2 = Simulator(sim.bio.copy_with(**{name: v}),
                                 sim.mask, sim.analysis)
                f1s  = Parallel(n_jobs=min(n_seeds, n_jobs), prefer='threads')(
                    delayed(sim2.evaluate)(protocol, s, time_budget_s)
                    for s in range(n_seeds))
                means.append(float(np.mean(f1s)))
                stds.append(float(np.std(f1s)))
            results[name] = dict(values=vals.tolist(), means=means, stds=stds,
                                 label=label, units=units, log_scale=log_, lo=lo, hi=hi)
        scores = {n: max(r['means'])-min(r['means']) for n, r in results.items()}
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        print(f"\n{'─'*50}\nSensitivity ranking:")
        for name, score in ranked:
            print(f"  {results[name]['label']:<30}  ΔF1={score:.3f}  "
                  f"{'█'*int(score*40)}")
        print(f"\n  Prioritise: "
              f"{', '.join(results[n]['label'] for n,_ in ranked[:3])}")
        self._plot(results, scores, baseline, sim.bio)
        with open('sensitivity_results.json', 'w') as f:
            json.dump(dict(baseline_f1=baseline, scores=scores,
                           ranked=[n for n,_ in ranked], results=results), f, indent=2)
        print("Saved sensitivity_results.json")
        return dict(results=results, scores=scores, baseline_f1=baseline)

    def _plot(self, results, scores, baseline, bio):
        n_p = len(results); n_cols = 4
        n_rows = int(np.ceil(n_p/n_cols)) + 1
        fig = plt.figure(figsize=(n_cols*3.5, n_rows*3), facecolor=DARK)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        ax = fig.add_subplot(n_rows, 1, 1); ax.set_facecolor(DARK)
        names = [results[n]['label'] for n,_ in ranked]
        vals_ = [s for _,s in ranked]
        cols  = ['#ff6b6b' if s>0.1 else '#74c0fc' if s>0.05 else '#555' for s in vals_]
        ax.barh(range(len(names)), vals_, color=cols, alpha=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, color='white', fontsize=8)
        ax.set_xlabel('ΔF1 over sweep', color='white')
        ax.set_title('Sensitivity ranking', color='white', fontsize=10)
        ax.axvline(0.05, color='#ffaa22', lw=1, ls='--', alpha=0.6)
        ax.axvline(0.10, color='#ff6b6b', lw=1, ls='--', alpha=0.6)
        ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_color('#444')
        pal = ['#5599ff','#ff6b6b','#51cf66','#ffd43b','#cc5de8',
               '#ff922b','#20c997','#f06595','#a9e34b','#74c0fc']
        for pi, (name, r) in enumerate(results.items()):
            ax = fig.add_subplot(n_rows, n_cols, (pi//n_cols+1)*n_cols+pi%n_cols+1)
            ax.set_facecolor(DARK); c = pal[pi%len(pal)]
            v = np.array(r['values']); m = np.array(r['means']); s = np.array(r['stds'])
            ax.fill_between(v, m-s, m+s, alpha=0.2, color=c)
            ax.plot(v, m, color=c, lw=2)
            ax.axhline(baseline, color='white', lw=1, ls=':', alpha=0.5)
            ax.axhline(0.8,      color='#ffaa22', lw=1, ls='--', alpha=0.5)
            dv = getattr(bio, name, None)
            if dv is not None: ax.axvline(float(dv), color='white', lw=1, ls='--', alpha=0.4)
            units = f' ({r["units"]})' if r['units'] else ''
            ax.set_title(f'{r["label"]}{units}\nΔF1={scores[name]:.3f}',
                         color='white', fontsize=7)
            ax.set_xlabel(name, color='white', fontsize=7)
            ax.set_ylabel('F1', color='white', fontsize=7)
            ax.tick_params(colors='white', labelsize=6); ax.set_ylim(0, 1.05)
            if r['log_scale']: ax.set_xscale('log')
            for sp in ax.spines.values(): sp.set_color('#444')
        plt.tight_layout()
        plt.savefig('sensitivity_results.png', dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show(); print("Saved sensitivity_results.png")


# ── Drug Screen Simulator ─────────────────────────────────────────────────────

class DrugScreenSimulator:
    """
    Compare control vs treated preps.
    Treatments are multipliers on BioParams: {'w_excit_mean': 0.5} = 50% reduction.
    """

    def __init__(self, simulator: Simulator):
        self.sim = simulator

    def run(self, protocol: StimProtocol,
            treatments: dict = None,
            n_preps_per_group: int = 8,
            time_budget_s: float = 300.0,
            n_jobs: int = 8) -> dict:
        sim = self.sim; trts = treatments or DEFAULT_TREATMENTS
        print(f"\n{'='*60}\nDRUG SCREEN  ({sim.mask})\n{'='*60}")
        print(f"control + {len(trts)} treatments  |  {n_preps_per_group} preps/group\n")

        seeds_ctrl = list(range(n_preps_per_group))
        seeds_trt  = [s+1000 for s in seeds_ctrl]
        all_results = {}

        print("CONTROL...", flush=True)
        ctrl_f1s, ctrl_Cs = self._run_group(sim, protocol, seeds_ctrl, time_budget_s, n_jobs)
        print(f"  F1: {np.mean(ctrl_f1s):.3f} ± {np.std(ctrl_f1s):.3f}\n")
        all_results['control'] = dict(f1=ctrl_f1s, C=ctrl_Cs, perturbation={})

        for name, pert in trts.items():
            print(f"{name}  {pert}...", flush=True)
            sim2 = Simulator(
                sim.bio.copy_with(**{k: getattr(sim.bio, k)*v for k,v in pert.items()}),
                sim.mask, sim.analysis)
            trt_f1s, trt_Cs = self._run_group(sim2, protocol, seeds_trt, time_budget_s, n_jobs)
            st  = self._stats(ctrl_f1s, trt_f1s)
            sig = ('***' if st['p']<0.001 else '** ' if st['p']<0.01
                   else '*  ' if st['p']<0.05 else 'ns ')
            print(f"  F1: {np.mean(trt_f1s):.3f} ± {np.std(trt_f1s):.3f}  "
                  f"ΔF1={st['delta']:.3f}  d={st['d']:.2f}  {sig}")
            all_results[name] = dict(f1=trt_f1s, C=trt_Cs, perturbation=pert, stats=st)

        self._print_summary(all_results)
        self._plot(all_results)
        with open('drug_screen_results.json', 'w') as f:
            json.dump({n: dict(f1=r['f1'], perturbation=r.get('perturbation',{}),
                               stats=r.get('stats',{}))
                       for n,r in all_results.items()}, f, indent=2, default=str)
        print("Saved drug_screen_results.json")
        return all_results

    def _run_group(self, sim, protocol, seeds, budget, n_jobs):
        def one(seed):
            try:
                td  = protocol.stim_dur + protocol.stim_min_isi
                est = sim.mask.n_patterns_estimate(sim.bio.N_cells)
                mrx = max(1, int(budget/(est*td)))
                res = sim.run(protocol, seed, mrx)
                nr  = max(1, min(mrx, int(budget/(res.N_patterns*td))))
                return sim.compute_f1(res, nr), sim.reconstruct(res, nr)
            except Exception: return 0.0, None
        out = Parallel(n_jobs=n_jobs, prefer='threads')(delayed(one)(s) for s in seeds)
        return [o[0] for o in out], [o[1] for o in out if o[1] is not None]

    @staticmethod
    def _stats(ctrl, trt):
        t, p = stats.ttest_ind(ctrl, trt)
        d    = (np.mean(ctrl)-np.mean(trt)) / np.sqrt(
               (np.var(ctrl)+np.var(trt))/2 + 1e-9)
        return dict(t=float(t), p=float(p), d=float(d),
                    delta=float(np.mean(ctrl)-np.mean(trt)),
                    ctrl_mean=float(np.mean(ctrl)),
                    trt_mean=float(np.mean(trt)))

    def _print_summary(self, results):
        print(f"\n{'─'*65}")
        print(f"{'Condition':<30}  {'Ctrl':>6}  {'Trt':>6}  "
              f"{'ΔF1':>6}  {'d':>6}  {'p':>8}  {'Det?':>6}")
        print(f"{'─'*65}")
        for name, r in results.items():
            if name == 'control': continue
            s = r['stats']
            print(f"  {name:<28}  {s['ctrl_mean']:>6.3f}  {s['trt_mean']:>6.3f}  "
                  f"{s['delta']:>6.3f}  {s['d']:>6.2f}  {s['p']:>8.4f}  "
                  f"{'YES ✓' if s['p']<0.05 else 'no':>6}")

    def _plot(self, results):
        conds = list(results.keys()); n_c = len(conds)
        pal   = ['#5599ff','#ff6b6b','#51cf66','#ffd43b','#cc5de8','#ff922b']
        fig   = plt.figure(figsize=(14, 9), facecolor=DARK)
        gs    = gridspec.GridSpec(2, n_c, figure=fig, hspace=0.4, wspace=0.3)
        ax_box = fig.add_subplot(gs[0, :]); ax_box.set_facecolor(DARK)
        all_f1s = [results[n]['f1'] for n in conds]
        bp = ax_box.boxplot(all_f1s, patch_artist=True,
                            medianprops=dict(color='white', lw=2),
                            whiskerprops=dict(color='#888'),
                            capprops=dict(color='#888'),
                            flierprops=dict(marker='o', color='#888', ms=4))
        for patch, c in zip(bp['boxes'], pal):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        for xi, f1s in enumerate(all_f1s):
            ax_box.scatter(np.full(len(f1s), xi+1) +
                           np.random.uniform(-0.15, 0.15, len(f1s)),
                           f1s, color=pal[xi], s=20, alpha=0.8, zorder=3)
        ax_box.axhline(0.8, color='white', lw=1, ls='--', alpha=0.5)
        ax_box.set_xticks(range(1, n_c+1))
        ax_box.set_xticklabels([n.replace('_','\n') for n in conds],
                                color='white', fontsize=7)
        ax_box.set_ylabel('F1', color='white'); ax_box.tick_params(colors='white')
        ax_box.set_title('F1 per condition', color='white', fontsize=9)
        for sp in ax_box.spines.values(): sp.set_color('#444')
        ctrl_Cs = results.get('control',{}).get('C',[])
        C_ctrl  = np.mean(ctrl_Cs, axis=0) if ctrl_Cs else None
        for ci, (cname, r) in enumerate(results.items()):
            ax = fig.add_subplot(gs[1, ci]); ax.set_facecolor(DARK)
            Cs = r.get('C', [])
            if Cs:
                Cm = np.mean(Cs, axis=0)
                if cname != 'control' and C_ctrl is not None: Cm = Cm - C_ctrl
                vmax = max(np.abs(Cm).max(), 0.001)
                im = ax.imshow(Cm, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='auto')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors='white')
            title = 'Control' if cname=='control' else f'Δ {cname[:14]}'
            ax.set_title(title, color=pal[ci], fontsize=7)
            ax.tick_params(colors='white', labelsize=6)
            for sp in ax.spines.values(): sp.set_color('#444')
        fig.suptitle('Drug Screen Simulation', color='white', fontsize=11)
        plt.tight_layout()
        plt.savefig('drug_screen_results.png', dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show(); print("Saved drug_screen_results.png")
