"""
htb/premovie.py
───────────────
Pre-movie pipeline: widefield stimulation → blob extraction → BlobDesign.

Workflow
────────
  1. Run a short widefield stimulation (all cells ON, uniform light).
  2. Measure the per-cell peak response amplitude across trials.
  3. Find responding cells and cluster them into blobs by spatial proximity.
  4. Return a BlobDesign ready to pass to SimplexMask.

Works in two modes
──────────────────
  Simulation (testing):
    result  = run_widefield_sim(bio, protocol, seed, n_reps)
    blobs   = extract_blobs(result.cx, result.cy, result.peak_response,
                            min_response=0.05, blob_radius_px=20.0)
    design  = blobs.to_blob_design()

  Real data (from your imaging pipeline):
    # Load your dF/F movie and stimulus times
    blobs  = extract_blobs_from_image(dff_movie, stim_onsets_s, camera_hz,
                                      stim_dur_s, blob_radius_px=20.0)
    design = blobs.to_blob_design()

Classes
───────
  PreMovieResult  — output of run_widefield_sim()
  BlobSet         — detected blobs with centres, radii, and response amplitudes
                    .to_blob_design() → BlobDesign ready for SimplexMask
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from htb.params   import BioParams, AnalysisConfig
from htb.protocol import StimProtocol
from htb.masks    import BlobDesign


# ══════════════════════════════════════════════════════════════════════════════
# PRE-MOVIE RESULT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PreMovieResult:
    """Output of run_widefield_sim()."""
    cx:            np.ndarray   # (N_cells,) — cell x positions (pixels)
    cy:            np.ndarray   # (N_cells,) — cell y positions (pixels)
    peak_response: np.ndarray   # (N_cells,) — mean peak dF/F per cell across trials
    F_dff:         np.ndarray   # (N_cells, N_t) — full dF/F traces
    stim_onsets:   np.ndarray   # (n_trials,) — stim onset times (s)
    dt:            float         # camera sample period (s)
    bio:           BioParams


# ══════════════════════════════════════════════════════════════════════════════
# BLOB SET
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BlobSet:
    """
    Detected blobs from the pre-movie, ready to convert to a BlobDesign.

    Each blob has a centre (pixels), a radius (pixels), and a mean peak
    response amplitude (dF/F) summarising how strongly the blob responded
    to widefield stimulation.
    """
    blob_cx:        np.ndarray   # (n_blobs,) — blob centre x (pixels)
    blob_cy:        np.ndarray   # (n_blobs,) — blob centre y (pixels)
    blob_radii:     np.ndarray   # (n_blobs,) — blob radius (pixels)
    blob_amplitude: np.ndarray   # (n_blobs,) — mean peak dF/F

    @property
    def n_blobs(self) -> int:
        return len(self.blob_cx)

    def to_blob_design(self, max_assign_dist: float = None) -> BlobDesign:
        """Convert to a BlobDesign ready for SimplexMask."""
        return BlobDesign(
            blob_cx          = self.blob_cx,
            blob_cy          = self.blob_cy,
            blob_radii       = self.blob_radii,
            max_assign_dist  = max_assign_dist,
        )

    def summary(self):
        print(f"BlobSet: {self.n_blobs} blobs detected")
        print(f"  Amplitude  mean={self.blob_amplitude.mean():.3f}  "
              f"min={self.blob_amplitude.min():.3f}  "
              f"max={self.blob_amplitude.max():.3f}")
        print(f"  Radius     mean={self.blob_radii.mean():.1f}px  "
              f"min={self.blob_radii.min():.1f}px  "
              f"max={self.blob_radii.max():.1f}px")

    def plot(self, bio: BioParams = None, save_path: str = None):
        """Plot blob locations coloured by response amplitude."""
        import matplotlib.pyplot as plt
        DARK = '#121215'
        fig, ax = plt.subplots(figsize=(12, 4), facecolor=DARK)
        ax.set_facecolor(DARK)
        if bio is not None:
            ax.set_xlim(0, bio.N_px_x); ax.set_ylim(0, bio.N_px_y)
        sc = ax.scatter(self.blob_cx, self.blob_cy,
                        c=self.blob_amplitude, cmap='plasma',
                        s=(self.blob_radii * 3)**2, alpha=0.8, linewidths=0)
        for bx, by, br in zip(self.blob_cx, self.blob_cy, self.blob_radii):
            circle = plt.Circle((bx, by), br, fill=False,
                                 color='white', alpha=0.3, lw=0.8)
            ax.add_patch(circle)
        cb = plt.colorbar(sc, ax=ax)
        cb.ax.tick_params(colors='white')
        cb.set_label('Peak dF/F', color='white')
        ax.set_xlabel('x (pixels)', color='white')
        ax.set_ylabel('y (pixels)', color='white')
        ax.set_title(f'Pre-movie blob extraction  |  {self.n_blobs} blobs',
                     color='white')
        ax.tick_params(colors='white')
        ax.invert_yaxis()
        for sp in ax.spines.values(): sp.set_color('#444')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# WIDEFIELD SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def run_widefield_sim(bio: BioParams, protocol: StimProtocol,
                      seed: int, n_reps: int = 5) -> PreMovieResult:
    """
    Simulate a widefield pre-movie: all cells stimulated uniformly every trial.

    Uses the full Simulator physics (E/I network, Ca dynamics, neuropil) but
    with stim_profile = all-ones so every cell receives light in every trial.
    This mimics a real widefield flash used to find responding cells.

    Returns a PreMovieResult with per-cell peak responses and full F_dff traces.
    """
    # Import here to avoid circular dependency
    from htb.simulator import _sim_kernel, _build_r_light, _warmup
    _warmup()

    dt = bio.dt; N = bio.N_cells

    # ── Network (same construction as Simulator.run) ──────────────────────────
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

    pre_e, post_e = np.where(W != 0)
    w_e   = W[pre_e, post_e]
    D_st  = np.round(
        rng.uniform(bio.syn_delay_min, bio.syn_delay_max, (N, N)) / dt
    ).astype(int)
    D_st[W == 0] = 0
    del_e = D_st[pre_e, post_e]

    # ── Widefield stim: one pattern, all cells ON ─────────────────────────────
    n_trials     = n_reps
    stim_onsets  = np.arange(1, n_trials+1) * protocol.stim_min_isi
    T            = stim_onsets[-1] + protocol.stim_dur + 2.0
    N_t          = int(round(T / dt)) + 1
    onset_idx    = np.round(stim_onsets / dt).astype(np.int64)
    pattern_seq  = np.zeros(n_trials, dtype=np.int64)   # single pattern index 0

    # stim_profile: (N_cells, 1) all ones — uniform illumination
    stim_profile = np.ones((N, 1), dtype=np.float32)
    stim_wave    = protocol.build_vector(dt)
    r_stim_max   = protocol.illumination_power_mw * bio.opsin_sensitivity_hz_per_mw
    r_light      = np.zeros((N, N_t), dtype=np.float32)
    _build_r_light(r_light, onset_idx, pattern_seq,
                   stim_profile, stim_wave,
                   float(r_stim_max), N, N_t, len(stim_wave), n_trials)

    # ── Simulate ──────────────────────────────────────────────────────────────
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

    # ── Neuropil ──────────────────────────────────────────────────────────────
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

    # ── Per-cell peak response across trials ──────────────────────────────────
    # Use the late window from AnalysisConfig to measure response
    analysis     = AnalysisConfig.from_bio(bio)
    n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, protocol.stim_dur)
    peak_per_trial = np.zeros((n_trials, N), dtype=np.float64)
    for k in range(n_trials):
        t0   = int(round(stim_onsets[k] / dt))
        ei_s = max(0, t0+n_es); ei_e = min(N_t, t0+n_ee)
        li_s = t0+n_ls;         li_e = min(N_t, t0+n_le)
        if ei_e <= ei_s or li_e <= li_s: continue
        baseline = F_dff[:, ei_s:ei_e].mean(axis=1)
        peak_per_trial[k, :] = F_dff[:, li_s:li_e].mean(axis=1) - baseline

    peak_response = peak_per_trial.mean(axis=0)   # (N_cells,)

    return PreMovieResult(cx=cx, cy=cy, peak_response=peak_response,
                          F_dff=F_dff, stim_onsets=stim_onsets,
                          dt=dt, bio=bio)


# ══════════════════════════════════════════════════════════════════════════════
# BLOB EXTRACTION  (simulation path — from cell positions + responses)
# ══════════════════════════════════════════════════════════════════════════════

def extract_blobs(cx: np.ndarray, cy: np.ndarray,
                  peak_response: np.ndarray,
                  min_response:   float = 0.05,
                  blob_radius_px: float = 20.0,
                  merge_dist_px:  float = None) -> BlobSet:
    """
    Find blobs from per-cell widefield responses (simulation path).

    Each responding cell seeds a blob.  Nearby cells are merged into the
    same blob if their centres are within merge_dist_px of each other.
    The merged blob centre is the response-weighted centroid of its cells.

    Parameters
    ──────────
    cx, cy          : cell positions (pixels)
    peak_response   : mean peak dF/F per cell from the widefield pre-movie
    min_response    : cells below this threshold are ignored (not in any blob)
    blob_radius_px  : radius of each detected blob (pixels)
    merge_dist_px   : cells within this distance share a blob.
                      Default: blob_radius_px (one blob per soma-sized region)

    Returns a BlobSet.
    """
    if merge_dist_px is None:
        merge_dist_px = blob_radius_px

    # Threshold: keep only responding cells.
    # If min_response is a float in (0, 1) AND the max response is much larger
    # than 1.0 (typical in simulation where all cells fire), treat it as a
    # percentile fraction rather than an absolute dF/F value.
    # e.g. min_response=0.05 with max=80 → threshold = 80 * 0.05 = 4.0
    if peak_response.max() > 5.0 and 0 < min_response < 1.0:
        threshold = peak_response.max() * min_response
    else:
        threshold = min_response

    responding = peak_response >= threshold
    if not responding.any():
        raise ValueError(
            f"No cells responded above threshold={threshold:.4f}. "
            f"Peak responses: min={peak_response.min():.4f} "
            f"max={peak_response.max():.4f}. "
            f"Lower min_response or increase illumination_power_mw.")

    idx    = np.where(responding)[0]
    rx, ry = cx[idx], cy[idx]
    ramp   = peak_response[idx]

    # Greedy merge: build blobs by distance clustering
    assigned = np.full(len(idx), -1, dtype=int)
    blob_id  = 0
    for i in range(len(idx)):
        if assigned[i] >= 0: continue
        assigned[i] = blob_id
        dx = rx - rx[i]; dy = ry - ry[i]
        dist = np.sqrt(dx**2 + dy**2)
        neighbours = (dist <= merge_dist_px) & (assigned < 0)
        assigned[neighbours] = blob_id
        blob_id += 1

    n_blobs = blob_id
    blob_cx_list     = np.zeros(n_blobs)
    blob_cy_list     = np.zeros(n_blobs)
    blob_amp_list    = np.zeros(n_blobs)
    blob_radii_list  = np.full(n_blobs, blob_radius_px)

    for b in range(n_blobs):
        members  = assigned == b
        weights  = ramp[members]
        w_sum    = weights.sum()
        blob_cx_list[b]  = (rx[members] * weights).sum() / w_sum
        blob_cy_list[b]  = (ry[members] * weights).sum() / w_sum
        blob_amp_list[b] = weights.mean()

    return BlobSet(blob_cx=blob_cx_list, blob_cy=blob_cy_list,
                   blob_radii=blob_radii_list, blob_amplitude=blob_amp_list)


# ══════════════════════════════════════════════════════════════════════════════
# BLOB EXTRACTION  (real data path — from a dF/F pixel movie)
# ══════════════════════════════════════════════════════════════════════════════

def extract_blobs_from_image(dff_movie:    np.ndarray,
                             stim_onsets_s: np.ndarray,
                             camera_hz:     float,
                             stim_dur_s:    float,
                             blob_radius_px: float = 10.0,
                             min_response:   float = 0.05,
                             late_start_s:   float = 0.05,
                             late_end_s:     float = 0.80) -> BlobSet:
    """
    Find blobs from a real widefield dF/F pixel movie.

    Takes a (n_rows, n_cols, n_frames) dF/F movie and stimulus onset times,
    computes the mean response image in the late window, finds peaks, and
    fits blobs to responding regions.

    Parameters
    ──────────
    dff_movie      : (n_rows, n_cols, n_frames) float — dF/F pixel movie
    stim_onsets_s  : (n_trials,) — stim onset times in seconds
    camera_hz      : camera frame rate (Hz)
    stim_dur_s     : stimulus duration (s)
    blob_radius_px : initial radius for each detected blob
    min_response   : pixel response threshold (dF/F)
    late_start_s   : start of response window after stim onset (s)
    late_end_s     : end of response window after stim onset (s)

    Returns a BlobSet.
    """
    try:
        from scipy.ndimage import label, center_of_mass, maximum_filter
    except ImportError:
        raise ImportError("scipy.ndimage required for extract_blobs_from_image")

    dt      = 1.0 / camera_hz
    n_rows, n_cols, n_frames = dff_movie.shape

    # Average response image across trials
    n_ls = int(round(late_start_s / dt))
    n_le = int(round(late_end_s   / dt))
    response_img = np.zeros((n_rows, n_cols))
    n_valid = 0
    for t0_s in stim_onsets_s:
        t0   = int(round(t0_s / dt))
        li_s = min(t0 + n_ls, n_frames)
        li_e = min(t0 + n_le, n_frames)
        if li_e <= li_s: continue
        response_img += dff_movie[:, :, li_s:li_e].mean(axis=2)
        n_valid += 1

    if n_valid == 0:
        raise ValueError("No valid stimulus windows found in movie")
    response_img /= n_valid

    # Find local maxima above threshold
    neighbourhood = maximum_filter(response_img,
                                   size=max(3, int(blob_radius_px)))
    local_max = (response_img == neighbourhood) & (response_img >= min_response)

    # Label connected regions
    labeled, n_blobs = label(local_max)
    if n_blobs == 0:
        raise ValueError(
            f"No pixels responded above min_response={min_response}. "
            f"Max response: {response_img.max():.4f}")

    centres   = center_of_mass(response_img, labeled, range(1, n_blobs+1))
    blob_cy_list  = np.array([c[0] for c in centres])   # row → y
    blob_cx_list  = np.array([c[1] for c in centres])   # col → x
    blob_amp_list = np.array([response_img[labeled == i+1].mean()
                               for i in range(n_blobs)])

    return BlobSet(blob_cx=blob_cx_list, blob_cy=blob_cy_list,
                   blob_radii=np.full(n_blobs, blob_radius_px),
                   blob_amplitude=blob_amp_list)
