"""
run_sensitivity.py
──────────────────
Sweep each bio parameter to rank their impact on F1.
Tells you which parameters to prioritise getting from the bio team.

1. Paste your best protocol from run_sweep.py into Section B.
2. Optionally narrow PARAM_SWEEPS to the params you care about.
"""
import multiprocessing
from htb import (
    BioParams, AnalysisConfig,
    HadamardDesign, HadamardMask, SingleCellMask, RandomSubsetMask,
    Simulator, StimProtocol,
    SensitivityAnalyzer, DEFAULT_PARAM_SWEEPS,
)

# ── Section A: Biology ────────────────────────────────────────────────────────
# Fill in every SET WHEN KNOWN field before running.
# Defaults are plausible placeholders, not validated values.

bio = BioParams(

    # ── Calcium indicator ─────────────────────────────────────────────────────
    # Uncomment a preset, or set manually below.
    # GCaMP6f:   tau_ca_rise=0.05, tau_ca_decay=0.40, dF_F_max=3.0
    # GCaMP6s:   tau_ca_rise=0.18, tau_ca_decay=1.80, dF_F_max=3.5
    # jGCaMP8f:  tau_ca_rise=0.02, tau_ca_decay=0.10, dF_F_max=2.0
    tau_ca_rise  = 0.05,    # s          — SET WHEN KNOWN (Ca transient rise time)
    tau_ca_decay = 1.20,    # s          — SET WHEN KNOWN (Ca transient decay time)
    dF_F_max     = 2.5,     # dF/F/spike — SET WHEN KNOWN (single-spike peak ΔF/F)
    noise_sigma  = 0.03,    # dF/F       — SET WHEN KNOWN (shot + read noise σ)
    F_baseline   = 1.0,     # a.u.       — leave at 1.0 (fluorescence is normalised)

    # ── Network ───────────────────────────────────────────────────────────────
    w_excit_mean = 0.5,     # Hz/spike   — SET WHEN KNOWN (mean E synaptic weight)
    w_inhib_mean = None,    # Hz/spike   — None → 1.5 × w_excit_mean
    w_std_frac   = 0.20,    # fraction   — weight variability (CV)
    frac_excit   = 0.80,    # fraction   — fraction of excitatory cells
    conn_prob    = 0.15,    #            — SET WHEN KNOWN (connection probability)
    r_spont      = 0.5,     # Hz         — SET WHEN KNOWN (baseline firing rate)
    tau_syn      = 0.25,    # s          — synaptic time constant
    syn_delay_min = 0.04,   # s          — min axonal conduction delay
    syn_delay_max = 0.18,   # s          — max axonal conduction delay

    # ── Imaging geometry ──────────────────────────────────────────────────────
    N_px_x    = 800,        # pixels     — SET WHEN KNOWN (FOV width)
    N_px_y    = 160,        # pixels     — SET WHEN KNOWN (FOV height)
    N_cells   = 100,        #            — SET WHEN KNOWN (cells in FOV)
    camera_hz = 500.0,      # Hz         — SET WHEN KNOWN (camera frame rate)
    PSF_sigma_px = 2.5,     # pixels     — point-spread function σ

    # ── Opsin ─────────────────────────────────────────────────────────────────
    # Calibrate by patching a cell and measuring spike rate vs illumination power.
    # ChR2 low expr:   ~20–50 Hz/mW/mm²
    # ChR2 high expr: ~50–150 Hz/mW/mm²
    # CoChR / ChRmine: ~100–300 Hz/mW/mm²
    opsin_sensitivity_hz_per_mw = 50.0,  # SET WHEN KNOWN

    # ── Neuropil contamination ────────────────────────────────────────────────
    # F_observed[i] = F_soma[i] + neuropil_r × Gaussian-avg(neighbours)
    # Typical 2-photon value: neuropil_r ≈ 0.7 (Chen et al. 2013)
    # Set neuropil_r = 0.0 to disable contamination entirely.
    neuropil_r         = 0.7,    # 0–1    — SET WHEN KNOWN
    neuropil_radius_px = 50.0,   # pixels — Gaussian σ of neuropil kernel
)

# ── Section B: Best protocol — paste from run_sweep.py output ────────────────
best_protocol = StimProtocol(
    stim_dur=0.47, stim_min_isi=1.50, illumination_power_mw=2.0,
    n_pulses=10, pulse_width_frac=0.30,
    intensity_start=1.0, intensity_end=1.0, pre_stim_quiet_s=0.0,
)

# ── Section C: Mask (keep in sync with run_sweep.py) ─────────────────────────
design = HadamardDesign(bio.N_px_x, bio.N_px_y, block_size=64)
mask   = HadamardMask(design)
# mask = SingleCellMask()
# mask = RandomSubsetMask(n_patterns=400, density=0.5)

# ── Section D: Which params to sweep ─────────────────────────────────────────
# Use DEFAULT_PARAM_SWEEPS or define a custom subset.
# Format: name → (lo, hi, log_scale, label, units)
PARAM_SWEEPS = DEFAULT_PARAM_SWEEPS

# Example — restrict to the params you're most uncertain about:
# PARAM_SWEEPS = {
#     'w_excit_mean':          (0.1,  2.0,  True,  'Excitatory weight',      'Hz/spike'),
#     'conn_prob':             (0.05, 0.40, False, 'Connection probability', ''),
#     'neuropil_r':            (0.0,  1.0,  False, 'Neuropil contamination', ''),
#     'opsin_sensitivity_hz_per_mw': (10, 300, True, 'Opsin sensitivity', 'Hz/mW'),
# }

N_VALUES      = 8    # values per parameter (more = smoother but slower)
N_SEEDS       = 10   # seeds per value
TIME_BUDGET_S = 300
N_JOBS        = 8

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    multiprocessing.freeze_support()
    sim      = Simulator(bio, mask)
    analyzer = SensitivityAnalyzer(sim)
    analyzer.run(best_protocol, param_sweeps=PARAM_SWEEPS,
                 n_values=N_VALUES, n_seeds=N_SEEDS,
                 time_budget_s=TIME_BUDGET_S, n_jobs=N_JOBS)
