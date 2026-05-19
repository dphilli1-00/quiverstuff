"""
hadamard/params.py
──────────────────
BioParams  — biology + imaging parameters
AnalysisConfig — measurement window settings
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple


@dataclass
class BioParams:
    """
    Biology and imaging parameters.
    All 'SET WHEN KNOWN' fields are placeholders — replace with real measurements.

    Calcium indicator presets:
      GCaMP6f:  tau_ca_rise=0.05  tau_ca_decay=0.40  dF_F_max=3.0
      GCaMP6s:  tau_ca_rise=0.18  tau_ca_decay=1.80  dF_F_max=3.5
      jGCaMP8f: tau_ca_rise=0.02  tau_ca_decay=0.10  dF_F_max=2.0
    """
    # Calcium indicator
    tau_ca_rise:   float = 0.05    # s          — SET WHEN KNOWN
    tau_ca_decay:  float = 1.20    # s          — SET WHEN KNOWN
    dF_F_max:      float = 2.5     # dF/F/spike — SET WHEN KNOWN
    noise_sigma:   float = 0.03    # imaging σ  — SET WHEN KNOWN
    F_baseline:    float = 1.0

    # Network
    w_excit_mean:  float = 0.5     # Hz/spike   — SET WHEN KNOWN
    w_inhib_mean:  Optional[float] = None   # None → 1.5 × w_excit_mean
    w_std_frac:    float = 0.20
    frac_excit:    float = 0.80
    conn_prob:     float = 0.15    #            — SET WHEN KNOWN
    r_spont:       float = 0.5     # Hz         — SET WHEN KNOWN
    tau_syn:       float = 0.25    # s
    syn_delay_min: float = 0.04    # s
    syn_delay_max: float = 0.18    # s

    # Imaging geometry
    PSF_sigma_px:  float = 2.5
    N_px_x:        int   = 800     # pixels     — SET WHEN KNOWN
    N_px_y:        int   = 160     # pixels     — SET WHEN KNOWN
    N_cells:       int   = 100     #            — SET WHEN KNOWN
    camera_hz:     float = 500.0   #            — SET WHEN KNOWN

    # Opsin calibration — Hz spike drive per mW/mm²
    # ChR2 low expr: ~20–50   ChR2 high: ~50–150   CoChR/ChRmine: ~100–300
    opsin_sensitivity_hz_per_mw: float = 50.0   # SET WHEN KNOWN

    # Neuropil contamination
    # F_observed[i] = F_soma[i] + neuropil_r × Gaussian-weighted-avg(neighbours)
    # neuropil_r ≈ 0.7 is typical for 2-photon (Chen et al. 2013)
    # Set neuropil_r = 0.0 to disable.
    neuropil_r:         float = 0.7    # contamination coefficient — SET WHEN KNOWN
    neuropil_radius_px: float = 50.0   # Gaussian σ of spatial kernel (pixels)

    def __post_init__(self):
        if self.w_inhib_mean is None:
            self.w_inhib_mean = 1.5 * self.w_excit_mean

    @property
    def dt(self) -> float:
        return 1.0 / self.camera_hz

    def copy_with(self, **kwargs) -> BioParams:
        """Return a modified copy — use for perturbation studies."""
        d = asdict(self)
        d.pop('w_inhib_mean')
        d.update(kwargs)
        if 'w_inhib_mean' in kwargs:
            d['w_inhib_mean'] = kwargs['w_inhib_mean']
        return BioParams(**d)


@dataclass
class AnalysisConfig:
    """
    Measurement window offsets (relative to stim onset).
    Negative early_* values = before stim onset (pre-stim baseline).
    Late window start is clamped inside each mask's extract_responses() to
    always fall after stim ends + buffer.
    """
    early_start_s:    float = -0.15
    early_end_s:      float = -0.02
    late_start_s:     float = 0.15    # minimum; clamped by masks
    late_end_s:       float = 0.96
    late_post_buf_s:  float = 0.05    # buffer after stim ends
    late_min_width_s: float = 0.20    # minimum late window width
    use_lasso: bool = True  # Toggle for Kitty's diagnostic
    lasso_alpha: float = 0.001    

    @classmethod
    def from_bio(cls, bio: BioParams) -> AnalysisConfig:
        """Derive sensible windows from indicator kinetics."""
        return cls(late_start_s = bio.tau_ca_rise * 3,
                   late_end_s   = min(bio.tau_ca_decay * 0.8, 1.5))

    def window_steps(self, dt: float, stim_dur: float) -> Tuple[int,int,int,int]:
        """Return (n_es, n_ee, n_ls, n_le) in timesteps, late window clamped."""
        n_es = int(round(self.early_start_s   / dt))
        n_ee = int(round(self.early_end_s     / dt))
        stim = int(round(stim_dur             / dt))
        pbuf = int(round(self.late_post_buf_s / dt))
        n_ls = max(int(round(self.late_start_s   / dt)), stim + pbuf)
        n_le = max(n_ls + int(round(self.late_min_width_s / dt)),
                   int(round(self.late_end_s / dt)))
        return n_es, n_ee, n_ls, n_le


def recommended_block_sizes(bio: BioParams, min_cells_per_block: float = 2.5,
                             n_scales: int = 3) -> tuple:
    """
    Compute the finest Hadamard block size that gives reliable connectivity
    recovery, and return a (coarse, medium, fine) tuple for MultiScaleHadamardMask.

    The finest useful block size is set by cell density: going below ~2 cells
    per occupied fine block causes F1 to degrade sharply regardless of reps,
    because the per-block signal is too weak relative to noise.

    Parameters
    ──────────
    bio                 : BioParams
    min_cells_per_block : target mean cells per occupied fine block (default 2.5)
    n_scales            : number of scales (default 3)

    Returns
    ───────
    (coarse_bs, medium_bs, fine_bs) — each a power of 2, in pixels.

    Example
    ───────
    >>> bio = BioParams(N_cells=100, N_px_x=800, N_px_y=160, ...)
    >>> recommended_block_sizes(bio)
    (256, 128, 64)
    """
    import math
    fov_area  = bio.N_px_x * bio.N_px_y
    cell_area = fov_area / bio.N_cells
    fine_side = (min_cells_per_block * cell_area) ** 0.5
    fine_bs   = int(2 ** math.ceil(math.log2(max(fine_side, 8))))

    scales = tuple(fine_bs * (2 ** i) for i in range(n_scales - 1, -1, -1))
    cells_per_fine = cell_area / (fine_bs ** 2)
    print(f"recommended_block_sizes: {bio.N_px_x}×{bio.N_px_y}px  "
          f"N={bio.N_cells}  →  fine={fine_bs}px  "
          f"(~{1/cells_per_fine:.1f} cells/block)  scales={scales}")
    return scales
