"""
htb/masks.py
─────────────────
MaskResult       — typed container from StimMask.build()
StimMask         — abstract base class; defines the four-method interface
HadamardMask     — spatial blocks + matched filter
SingleCellMask   — one cell per pattern, direct readout
RandomSubsetMask — random binary patterns + least-squares
SimplexMask      — structured subsets via simplex vertex design + least-squares

Adding a new mask:
  class MyMask(StimMask):
      def build(self, cx, cy, bio, rng) -> MaskResult: ...
      def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                            stim_dur, mask_result, analysis, dt): ...
      def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps): ...
      def ground_truth(self, W, cx, cy, mask_result): ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erf

from htb.params import BioParams, AnalysisConfig
from htb.design import HadamardDesign
from sklearn.linear_model import LassoLarsIC


@dataclass
class MaskResult:
    """
    Everything a StimMask produces after being applied to one specific network.
    Passed back to the mask for response extraction and reconstruction.
    Masks store any per-network state they need later in `extras`.
    """
    stim_profile: np.ndarray   # (N_cells, N_patterns) illumination per cell per pattern
    N_patterns:   int
    n_units:      int           # number of recoverable units (blocks, cells, etc.)
    extras:       dict = field(default_factory=dict)


class StimMask(ABC):
    """
    Abstract base for all stimulation mask strategies.

    Subclasses implement four methods:
      build()             assign cells → units, build stim_profile
      extract_responses() measure per-unit responses from F_dff traces
      reconstruct()       recover connectivity matrix from trial responses
      ground_truth()      build W_unit from the cell-level weight matrix W

    Key design: stim_dur and pattern_seq are always passed as explicit arguments
    — no hidden state tunnelled through extras.
    """

    @abstractmethod
    def build(self, cx: np.ndarray, cy: np.ndarray,
              bio: BioParams, rng) -> MaskResult:
        """
        Assign cells to units and build the (N_cells × N_patterns) illumination matrix.
        Use `rng` for any mask-specific randomness (reproducibility per seed).
        """

    @abstractmethod
    def extract_responses(self,
                          F_dff:       np.ndarray,   # (N_cells, N_t)
                          stim_onsets: np.ndarray,   # (n_trials,) seconds
                          pattern_seq: np.ndarray,   # (n_trials,) int
                          stim_dur:    float,          # seconds
                          mask_result: MaskResult,
                          analysis:    AnalysisConfig,
                          dt:          float) -> np.ndarray:
        """
        Extract baseline-subtracted per-unit responses for every trial.
        Returns R_unit_trials (n_trials, n_units).
        Stimulated units in each trial must be zeroed out.
        """

    @abstractmethod
    def reconstruct(self,
                    R_unit_trials: np.ndarray,   # (n_trials, n_units)
                    pattern_seq:   np.ndarray,   # (n_trials,) int
                    mask_result:   MaskResult,
                    n_reps:        int) -> np.ndarray:
        """Recover C (n_units × n_units) using at most n_reps reps per pattern."""

    @abstractmethod
    def ground_truth(self,
                     W:           np.ndarray,   # (N_cells, N_cells) weights
                     cx:          np.ndarray,
                     cy:          np.ndarray,
                     mask_result: MaskResult) -> np.ndarray:
        """Build W_unit (n_units × n_units, bool) from cell-level W."""

    def ground_truth_weights(self,
                              W:           np.ndarray,
                              cx:          np.ndarray,
                              cy:          np.ndarray,
                              mask_result: MaskResult) -> np.ndarray:
        """
        Build W_unit_weights (n_units × n_units, float) from cell-level W.

        W_weights[i, j] = mean synaptic weight from cells in unit i to
        cells in unit j.  Positive = net excitatory, negative = net inhibitory.

        Default implementation: calls ground_truth() for block assignment,
        then accumulates mean weights.  Override for efficiency if needed.
        """
        # Get block assignment from extras
        extras = mask_result.extras
        n_units = mask_result.n_units
        N = len(cx)

        # Recover cell→unit mapping
        if 'scales' in extras:
            sc = extras['scales'][2]
            cell_block = sc['cell_block']
            occ_blocks = sc['occ_blocks']
        elif 'cell_block' in extras:
            cell_block = extras['cell_block']
            occ_blocks = extras['occ_blocks']
        else:
            # Cell-level mask — identity mapping
            cell_block = np.arange(N)
            occ_blocks = np.arange(n_units)

        # Map cell → occupied unit index (-1 if unassigned)
        cell_unit = np.full(N, -1, dtype=int)
        for ci in range(N):
            b   = cell_block[ci]
            idx = int(np.searchsorted(occ_blocks, b))
            if idx < n_units and occ_blocks[idx] == b:
                cell_unit[ci] = idx

        # Accumulate weights and counts
        W_weights = np.zeros((n_units, n_units), dtype=np.float64)
        counts    = np.zeros((n_units, n_units), dtype=np.int64)
        for i in range(N):
            ui = cell_unit[i]
            if ui < 0: continue
            for j in range(N):
                if i == j: continue
                uj = cell_unit[j]
                if uj < 0: continue
                W_weights[ui, uj] += W[i, j]
                counts[ui, uj]    += 1

        # Normalise by cell-pair count; leave zero where no cells
        mask_ = counts > 0
        W_weights[mask_] /= counts[mask_]
        np.fill_diagonal(W_weights, 0)
        return W_weights

    def compute_score(self, C: np.ndarray,
                      W_weights: np.ndarray) -> dict:
        """
        Composite recovery score using block-level weight matrix as ground truth.

        Metrics
        ───────
        weight_corr : Pearson r between C and W_weights (off-diagonal).
                      Measures how well magnitude AND sign are recovered.
                      Range [-1, 1]; higher is better.

        E_f1        : F1 for excitatory connections (W_weights > thresh_w,
                      C > best_thresh).  Uses threshold sweep on C.

        I_f1        : F1 for inhibitory connections (W_weights < -thresh_w,
                      C < -best_thresh).

        score       : composite = 0.5×weight_corr + 0.35×E_f1 + 0.15×I_f1
                      (I weighted lower because it's harder to recover)

        Parameters
        ──────────
        C          : (n_units, n_units) reconstructed connectivity
        W_weights  : (n_units, n_units) ground-truth mean block weights
                     from ground_truth_weights()
        """
        from scipy.stats import pearsonr

        np.fill_diagonal(C, 0)
        n = C.shape[0]
        off = ~np.eye(n, dtype=bool)

        c_flat = C[off]
        w_flat = W_weights[off]

        # ── Weight correlation ─────────────────────────────────────────────────
        if c_flat.std() < 1e-9 or w_flat.std() < 1e-9:
            weight_corr = 0.0
        else:
            weight_corr = float(pearsonr(c_flat, w_flat)[0])
            weight_corr = max(0.0, weight_corr)   # treat anti-correlated as 0

        # ── E/I ground truth from weight sign ──────────────────────────────────
        w_abs_max   = np.abs(w_flat).max()
        w_thresh    = 0.05 * w_abs_max if w_abs_max > 0 else 1e-9
        true_E      = w_flat >  w_thresh
        true_I      = w_flat < -w_thresh

        # ── E F1: sweep thresholds on C > 0 ───────────────────────────────────
        def _f1(pred, true):
            tp = (pred & true).sum()
            fp = (pred & ~true).sum()
            fn = (~pred & true).sum()
            p  = tp / max(tp + fp, 1)
            r  = tp / max(tp + fn, 1)
            return float(2*p*r / max(p+r, 1e-9)), float(p), float(r)

        c_pos = c_flat[c_flat > 0]
        best_E_f1 = 0.0; best_E_p = 0.0; best_E_r = 0.0
        if len(c_pos) > 0 and true_E.any():
            for q in np.linspace(0, 0.95, 20):
                t   = np.quantile(np.abs(c_flat), q)
                f1_, p_, r_ = _f1(c_flat > t, true_E)
                if f1_ > best_E_f1:
                    best_E_f1, best_E_p, best_E_r = f1_, p_, r_

        c_neg = c_flat[c_flat < 0]
        best_I_f1 = 0.0; best_I_p = 0.0; best_I_r = 0.0
        if len(c_neg) > 0 and true_I.any():
            for q in np.linspace(0, 0.95, 20):
                t   = np.quantile(np.abs(c_flat), q)
                f1_, p_, r_ = _f1(c_flat < -t, true_I)
                if f1_ > best_I_f1:
                    best_I_f1, best_I_p, best_I_r = f1_, p_, r_

        score = (0.50 * weight_corr +
                 0.35 * best_E_f1   +
                 0.15 * best_I_f1)

        return dict(
            score       = float(score),
            weight_corr = float(weight_corr),
            E_f1        = float(best_E_f1),
            E_precision = float(best_E_p),
            E_recall    = float(best_E_r),
            I_f1        = float(best_I_f1),
            I_precision = float(best_I_p),
            I_recall    = float(best_I_r),
            true_E      = int(true_E.sum()),
            true_I      = int(true_I.sum()),
        )

    def compute_f1(self, C: np.ndarray, W_true: np.ndarray) -> float:
        """Legacy binary F1 — kept for backward compatibility."""
        np.fill_diagonal(C, 0)
        C_abs   = np.abs(C).ravel()
        W_flat  = W_true.ravel().astype(bool)
        nonzero = C_abs[C_abs != 0]
        if len(nonzero) == 0:
            return 0.0
        null_std = nonzero.std() / np.sqrt(max(len(nonzero)//2, 1))
        if C_abs.max() < null_std:
            return 0.0
        thresh = 3.0 * null_std; best_f1 = 0.0
        for mult in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]:
            pred = C_abs > thresh * mult
            tp = (pred & W_flat).sum(); fp = (pred & ~W_flat).sum()
            fn = (~pred & W_flat).sum()
            p_ = tp / max(tp+fp, 1); r_ = tp / max(tp+fn, 1)
            best_f1 = max(best_f1, 2*p_*r_ / max(p_+r_, 1e-9))
        return float(best_f1)

    def n_patterns_estimate(self, N_cells: int) -> int:
        """Estimate N_patterns for budget calculations. Override in subclasses."""
        return N_cells


# ── Hadamard Mask ─────────────────────────────────────────────────────────────

class HadamardMask(StimMask):
    """
    Spatial block Hadamard mask.

    Cells are grouped into DMD blocks. Each pattern illuminates a
    Hadamard-balanced subset of occupied blocks. Connectivity is recovered
    via matched filter on off-pattern responses.

    Requires a HadamardDesign (FOV + block size).
    """

    def __init__(self, design: HadamardDesign):
        self.design = design

    def build(self, cx, cy, bio, rng) -> MaskResult:
        des = self.design
        bs = des.block_size; ncb = des.n_cols_b; nrb = des.n_rows_b
        rb         = np.clip(np.ceil((cy-0.5)/bs).astype(int), 0, nrb-1)
        cb         = np.clip(np.ceil((cx-0.5)/bs).astype(int), 0, ncb-1)
        cell_block = rb * ncb + cb
        occ_blocks = np.unique(cell_block)
        n_occ      = len(occ_blocks)
        H_occ      = des.occ_hadamard(n_occ)
        N_patterns = H_occ.shape[0]
        cell_occ   = np.searchsorted(occ_blocks, cell_block)
        stim_profile = H_occ[np.arange(N_patterns)[:, None], cell_occ].T.astype(np.float32)

        # PSF overlap matrix — computed once, reused in extract_responses
        N = len(cx); nb = des.n_blocks
        sq2  = np.sqrt(2) * bio.PSF_sigma_px
        M_bc = np.zeros((nb, N), dtype=np.float64)
        re = des.row_edges; ce_ = des.col_edges
        for ri in range(nrb):
            y0 = re[ri]; y1 = re[ri+1]
            for ci_ in range(ncb):
                x0 = ce_[ci_]; x1 = ce_[ci_+1]
                ey = (erf((y1-cy)/sq2) - erf((y0-cy)/sq2)) / 2
                ex = (erf((x1-cx)/sq2) - erf((x0-cx)/sq2)) / 2
                M_bc[ri*ncb+ci_, :] = ex * ey

        return MaskResult(
            stim_profile = stim_profile,
            N_patterns   = N_patterns,
            n_units      = n_occ,
            extras       = dict(H_occ=H_occ, occ_blocks=occ_blocks,
                                cell_block=cell_block, M_bc=M_bc))

    def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                          stim_dur, mask_result, analysis, dt) -> np.ndarray:
        des        = self.design
        H_occ      = mask_result.extras['H_occ']
        occ_blocks = mask_result.extras['occ_blocks']
        M_bc       = mask_result.extras['M_bc']
        F_blocks   = des.H_exp.astype(np.float64) @ M_bc @ F_dff
        F_rec      = des.H_pinv @ F_blocks
        n_trials   = len(pattern_seq); N_t = F_dff.shape[1]
        n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, stim_dur)
        R = np.zeros((n_trials, mask_result.n_units), dtype=np.float32)
        for k in range(n_trials):
            t0   = int(round(stim_onsets[k] / dt))
            ei_s = max(0, t0+n_es); ei_e = min(N_t, t0+n_ee)
            li_s = t0+n_ls;         li_e = min(N_t, t0+n_le)
            if ei_e <= ei_s or li_e <= li_s: continue
            baseline = F_rec[occ_blocks, ei_s:ei_e].mean(axis=1)
            resp     = F_rec[occ_blocks, li_s:li_e].mean(axis=1) - baseline
            resp[H_occ[pattern_seq[k], :] == 1] = 0.0
            R[k, :] = resp.astype(np.float32)
        return R

    def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps) -> np.ndarray:
        """Hadamard matched filter."""
        H     = mask_result.extras['H_occ']
        NP    = mask_result.N_patterns
        n_occ = mask_result.n_units
        R_avg = np.zeros((NP, n_occ), dtype=np.float64)
        for pp in range(NP):
            tidx = np.where(pattern_seq == pp)[0]
            if len(tidx): R_avg[pp, :] = R_unit_trials[tidx[:n_reps], :].mean(axis=0)
        C = np.zeros((n_occ, n_occ))
        for j in range(n_occ):
            off = H[:, j] == 0
            if off.sum() > 0:
                C[:, j] = (H[off, :].T @ R_avg[off, j]) / off.sum()
        np.fill_diagonal(C, 0)
        return C

    def ground_truth(self, W, cx, cy, mask_result) -> np.ndarray:
        cell_block = mask_result.extras['cell_block']
        occ_blocks = mask_result.extras['occ_blocks']
        N  = len(cx); nb = self.design.n_blocks
        W_block = np.zeros((nb, nb), dtype=bool)
        for i in range(N):
            for j in range(N):
                if i != j and W[i, j] != 0:
                    W_block[cell_block[i], cell_block[j]] = True
        return W_block[np.ix_(occ_blocks, occ_blocks)]

    def n_patterns_estimate(self, N_cells: int) -> int:
        rng = np.random.default_rng(42)
        cx  = rng.uniform(0, self.design.N_px_x, N_cells)
        cy  = rng.uniform(0, self.design.N_px_y, N_cells)
        bs  = self.design.block_size; ncb = self.design.n_cols_b; nrb = self.design.n_rows_b
        rb  = np.clip(np.ceil((cy-0.5)/bs).astype(int), 0, nrb-1)
        cb_ = np.clip(np.ceil((cx-0.5)/bs).astype(int), 0, ncb-1)
        n_occ = len(np.unique(rb*ncb+cb_))
        return int(2**np.ceil(np.log2(max(n_occ+1, 4*n_occ)))) - 1

    def __repr__(self) -> str:
        return f"HadamardMask({self.design})"


# ── Single Cell Mask ──────────────────────────────────────────────────────────

class SingleCellMask(StimMask):
    """
    One pattern per cell: pattern k illuminates only cell k.

    N_patterns = N_cells. Direct readout: C[src, tgt] = mean R[tgt] across
    trials where src was stimulated.

    Best for: small networks, or ground-truth validation against Hadamard.
    Cost: N_cells patterns per rep.
    """

    def build(self, cx, cy, bio, rng) -> MaskResult:
        N = len(cx)
        return MaskResult(stim_profile=np.eye(N, dtype=np.float32),
                          N_patterns=N, n_units=N,
                          extras=dict(N_cells=N))

    def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                          stim_dur, mask_result, analysis, dt) -> np.ndarray:
        N = mask_result.extras['N_cells']
        n_trials = len(pattern_seq); N_t = F_dff.shape[1]
        n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, stim_dur)
        R = np.zeros((n_trials, N), dtype=np.float32)
        for k in range(n_trials):
            t0   = int(round(stim_onsets[k] / dt))
            ei_s = max(0, t0+n_es); ei_e = min(N_t, t0+n_ee)
            li_s = t0+n_ls;         li_e = min(N_t, t0+n_le)
            if ei_e <= ei_s or li_e <= li_s: continue
            baseline = F_dff[:, ei_s:ei_e].mean(axis=1)
            resp     = F_dff[:, li_s:li_e].mean(axis=1) - baseline
            resp[pattern_seq[k]] = 0.0
            R[k, :] = resp.astype(np.float32)
        return R

    def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps) -> np.ndarray:
        NP = mask_result.N_patterns
        C  = np.zeros((NP, NP))
        for src in range(NP):
            tidx = np.where(pattern_seq == src)[0][:n_reps]
            if len(tidx):
                C[src, :] = R_unit_trials[tidx, :].mean(axis=0)
        np.fill_diagonal(C, 0)
        return C

    def ground_truth(self, W, cx, cy, mask_result) -> np.ndarray:
        return (W != 0).astype(bool)

    def n_patterns_estimate(self, N_cells: int) -> int:
        return N_cells

    def __repr__(self) -> str:
        return "SingleCellMask()"


# ── Random Subset Mask ────────────────────────────────────────────────────────

class RandomSubsetMask(StimMask):
    """
    Random binary illumination patterns (~density fraction of cells ON).

    Connectivity recovered per-target via least-squares on off-patterns.
    Requires n_patterns ≥ 4 × N_cells for stable reconstruction.

    Best for: large populations, or when block boundaries don't match anatomy.
    """

    def __init__(self, n_patterns: int = 400, density: float = 0.5):
        self.n_patterns = n_patterns
        self.density    = density

    def build(self, cx, cy, bio, rng) -> MaskResult:
        N = len(cx)
        stim_profile = (rng.random((N, self.n_patterns)) < self.density).astype(np.float32)
        return MaskResult(stim_profile=stim_profile,
                          N_patterns=self.n_patterns,
                          n_units=N, extras=dict(N_cells=N))

    def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                          stim_dur, mask_result, analysis, dt) -> np.ndarray:
        sp       = mask_result.stim_profile
        N        = mask_result.extras['N_cells']
        n_trials = len(pattern_seq); N_t = F_dff.shape[1]
        n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, stim_dur)
        R = np.zeros((n_trials, N), dtype=np.float32)
        for k in range(n_trials):
            t0   = int(round(stim_onsets[k] / dt))
            ei_s = max(0, t0+n_es); ei_e = min(N_t, t0+n_ee)
            li_s = t0+n_ls;         li_e = min(N_t, t0+n_le)
            if ei_e <= ei_s or li_e <= li_s: continue
            baseline = F_dff[:, ei_s:ei_e].mean(axis=1)
            resp     = F_dff[:, li_s:li_e].mean(axis=1) - baseline
            resp[sp[:, pattern_seq[k]] > 0] = 0.0
            R[k, :] = resp.astype(np.float32)
        return R

    def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps, analysis=None) -> np.ndarray:
        """
        If analysis.use_lasso is True, uses L1 regularization to resolve 
        underdetermined connectivity in short protocols.
        """
        sp = mask_result.stim_profile
        N  = mask_result.n_units
        NP = mask_result.N_patterns
        C  = np.zeros((N, N))
        
        # 1. Average responses across repetitions
        R_avg = np.zeros((NP, N), dtype=np.float64)
        for pp in range(NP):
            tidx = np.where(pattern_seq == pp)[0][:n_reps]
            if len(tidx):
                R_avg[pp, :] = R_unit_trials[tidx, :].mean(axis=0)
    
        # Check the toggle (default to False if not provided)
        use_lasso = getattr(analysis, 'use_lasso', False)
    
        for j in range(N):
            # We only look at patterns where cell 'j' was NOT stimulated 
            # to see who else was driving it.
            off_pats = np.where(sp[j, :] == 0)[0]
            if len(off_pats) < 2: continue
            
            keep  = [i for i in range(N) if i != j]
            Phi_j = sp[:, off_pats].T.astype(np.float64)[:, keep]
            R_j   = R_avg[off_pats, j]
    
            if not use_lasso:
                # --- OLD LSTSQ LOGIC ---
                # Finds the "Minimum Energy" solution. Smears noise.
                c_j, _, _, _ = np.linalg.lstsq(Phi_j, R_j, rcond=None)
            else:
                # --- NEW LASSO LOGIC ---
                # Finds the "Sparest" solution. De-aliases the patterns.
                # positive=True is vital for Bio because we expect causal weights
                model = LassoLarsIC(criterion='bic', positive=True)
                try:
                    model.fit(Phi_j, R_j)
                    c_j = model.coef_
                except:
                    c_j = np.zeros(len(keep))
    
            C[keep, j] = c_j
    
        np.fill_diagonal(C, 0)
        return C

    def ground_truth(self, W, cx, cy, mask_result) -> np.ndarray:
        return (W != 0).astype(bool)

    def n_patterns_estimate(self, N_cells: int) -> int:
        return self.n_patterns

    def __repr__(self) -> str:
        return f"RandomSubsetMask(n_patterns={self.n_patterns}, density={self.density:.2f})"


# ══════════════════════════════════════════════════════════════════════════════
# MULTI-SCALE HADAMARD MASK
# ══════════════════════════════════════════════════════════════════════════════

def _hadamard_scale(cx, cy, bio, block_size, N_px_x, N_px_y):
    """
    Assign cells to blocks at one spatial scale and build the Hadamard
    stimulation profile for that scale.

    Returns a dict with everything needed for stim, extraction, and reconstruction:
      cell_block  (N_cells,) int   — block index per cell
      occ_blocks  (n_occ,)   int   — sorted occupied block indices
      H_occ       (NP, n_occ) float — Hadamard pattern matrix
      sp          (N_cells, NP) float32 — stim_profile for this scale
      M_bc        (n_blocks_total, N_cells) float64 — PSF mixing matrix
    """
    N   = len(cx)
    ncb = max(1, int(np.ceil(N_px_x / block_size)))
    nrb = max(1, int(np.ceil(N_px_y / block_size)))
    nb  = ncb * nrb

    rb         = np.clip(np.ceil((cy - 0.5) / block_size).astype(int), 0, nrb - 1)
    cb         = np.clip(np.ceil((cx - 0.5) / block_size).astype(int), 0, ncb - 1)
    cell_block = rb * ncb + cb
    occ_blocks = np.unique(cell_block)
    n_occ      = len(occ_blocks)

    # Hadamard matrix over occupied blocks only
    from scipy.linalg import hadamard as _had
    had_n = int(2 ** np.ceil(np.log2(max(n_occ + 1, 4 * n_occ))))
    H_occ = ((_had(had_n)[1:, 1:n_occ + 1] + 1) / 2).astype(float)
    NP    = H_occ.shape[0]

    cell_occ     = np.searchsorted(occ_blocks, cell_block)
    sp           = H_occ[np.arange(NP)[:, None], cell_occ].T.astype(np.float32)

    # PSF mixing matrix (Gaussian integral over block boundary)
    sq2  = np.sqrt(2) * bio.PSF_sigma_px
    re   = list(range(0, N_px_y, block_size)) + [N_px_y]
    ce   = list(range(0, N_px_x, block_size)) + [N_px_x]
    M_bc = np.zeros((nb, N), dtype=np.float64)
    for ri in range(nrb):
        y0 = re[ri]; y1 = re[ri + 1]
        for ci_ in range(ncb):
            x0 = ce[ci_]; x1 = ce[ci_ + 1]
            ey = (erf((y1 - cy) / sq2) - erf((y0 - cy) / sq2)) / 2
            ex = (erf((x1 - cx) / sq2) - erf((x0 - cx) / sq2)) / 2
            M_bc[ri * ncb + ci_, :] = ex * ey

    return dict(cell_block=cell_block, occ_blocks=occ_blocks,
                H_occ=H_occ, NP=NP, sp=sp, M_bc=M_bc,
                ncb=ncb, nrb=nrb, nb=nb)


def _fine_to_parent_occ(fine_occ_blocks, fine_ncb,
                         parent_occ_blocks, parent_ncb, ratio):
    """
    For each occupied fine block, return its occupied-index in the parent scale.

    Parameters
    ──────────
    fine_occ_blocks   : (n_occ_fine,) int — occupied fine block flat indices
    fine_ncb          : number of fine block columns in the full grid
    parent_occ_blocks : (n_occ_parent,) int — occupied parent block flat indices
    parent_ncb        : number of parent block columns in the full grid
    ratio             : parent_block_size // fine_block_size  (integer)

    Returns
    ───────
    (n_occ_fine,) int — for each fine block, its index in parent_occ_blocks.
    -1 if the parent block is not occupied (shouldn't happen in normal use).
    """
    result = np.full(len(fine_occ_blocks), -1, dtype=int)
    for fi, fb in enumerate(fine_occ_blocks):
        row_fine   = fb // fine_ncb
        col_fine   = fb %  fine_ncb
        row_parent = row_fine // ratio
        col_parent = col_fine // ratio
        pb         = row_parent * parent_ncb + col_parent
        idx = np.searchsorted(parent_occ_blocks, pb)
        if idx < len(parent_occ_blocks) and parent_occ_blocks[idx] == pb:
            result[fi] = idx
    return result


class MultiScaleHadamardMask(StimMask):
    """
    Three-scale hierarchical Hadamard mask.

    The Problem with Single-Scale Hadamard
    ───────────────────────────────────────
    A single-scale mask with 50% density drives roughly half of ALL cells
    in every trial.  With 100 cells, ~50 fire simultaneously each pattern.
    The synaptic contamination from those 50 cells floods the "off" cells
    you are trying to measure.  The matched filter cancels common-mode
    drive but only under linearity and stationarity — imperfect in real tissue.

    The Multi-Scale Solution
    ────────────────────────
    Pass 0  (coarse, e.g. 128 px blocks): identifies which large regions
            contain cells.  Drives ~50% of occupied coarse blocks — but
            coarse blocks are large and the occupied ones may be sparse,
            so the total lit area is still a fraction of the FOV.

    Pass 1  (medium, e.g. 64 px blocks): only stimulates medium sub-blocks
            within occupied coarse regions.  Fewer cells are driven because
            the active zone is now localised.

    Pass 2  (fine, e.g. 32 px blocks): only stimulates fine sub-blocks
            within occupied medium regions.  At the finest scale, each
            pattern drives a small cluster of nearby cells.  Contamination
            from a fine-block trial reaches a small local neighbourhood,
            not the whole network.

    Key properties
    ──────────────
    • No pre-movie required — hierarchy is derived from cell positions
      (simulation) or from a coarse-pass response image (real experiments).
    • Total pattern count ≈ NP_0 + NP_1 + NP_2 (each scale adds its own
      Hadamard matrix over its occupied blocks).
    • Reconstruction is at the finest scale using least-squares across
      all three passes — off-pattern trials from coarser passes contribute
      additional regression data for free.
    • Spatial resolution of the output connectivity matrix = finest block size.

    Parameters
    ──────────
    N_px_x, N_px_y  : FOV dimensions in pixels
    block_sizes     : (coarse, medium, fine) block sizes in pixels.
                      Must be decreasing.  Default (128, 64, 32).
                      Fine scale should be close to your PSF / soma size.
    """

    def __init__(self, N_px_x: int, N_px_y: int,
                 block_sizes: tuple = (128, 64, 32),
                 activity_threshold: float = 0.1):
        assert len(block_sizes) == 3, "Exactly 3 scales required"
        assert block_sizes[0] > block_sizes[1] > block_sizes[2] > 0, \
            "block_sizes must be strictly decreasing"
        self.N_px_x             = N_px_x
        self.N_px_y             = N_px_y
        self.block_sizes        = block_sizes
        self.activity_threshold = activity_threshold

    def build(self, cx, cy, bio, rng) -> MaskResult:
        N = len(cx)
        scales = []
        for bs in self.block_sizes:
            scales.append(_hadamard_scale(cx, cy, bio, bs,
                                          self.N_px_x, self.N_px_y))

        # Concatenate stim profiles across all three scales
        # stim_profile shape: (N_cells, NP_0 + NP_1 + NP_2)
        stim_profile = np.hstack([sc['sp'] for sc in scales])
        NP_total     = sum(sc['NP'] for sc in scales)
        NP_offsets   = [0,
                        scales[0]['NP'],
                        scales[0]['NP'] + scales[1]['NP']]

        # Units are defined at the finest scale
        n_units = len(scales[2]['occ_blocks'])

        return MaskResult(
            stim_profile = stim_profile,
            N_patterns   = NP_total,
            n_units      = n_units,
            extras       = dict(
                scales     = scales,       # list of 3 scale dicts
                NP_offsets = NP_offsets,   # [0, NP0, NP0+NP1]
            ))

    def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                          stim_dur, mask_result, analysis, dt) -> np.ndarray:
        """
        Extract fine-scale (scale-2) block responses for every trial.

        For each trial we:
          1. Compute fine-block fluorescence via PSF-weighted averaging
          2. Subtract pre-stim baseline
          3. Zero out fine blocks that were ON in this pattern (any scale)
        """
        sc2        = mask_result.extras['scales'][2]
        occ2       = sc2['occ_blocks']
        M_bc2      = sc2['M_bc']
        sp         = mask_result.stim_profile   # (N_cells, NP_total)

        # Fine-block fluorescence via PSF mixing
        F_fine     = M_bc2 @ F_dff             # (n_fine_blocks_total, N_t)

        n_trials   = len(pattern_seq)
        N_t        = F_dff.shape[1]
        n_units    = mask_result.n_units
        n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, stim_dur)
        R = np.zeros((n_trials, n_units), dtype=np.float32)

        for k in range(n_trials):
            t0   = int(round(stim_onsets[k] / dt))
            ei_s = max(0, t0 + n_es); ei_e = min(N_t, t0 + n_ee)
            li_s = t0 + n_ls;         li_e = min(N_t, t0 + n_le)
            if ei_e <= ei_s or li_e <= li_s: continue

            baseline = F_fine[occ2, ei_s:ei_e].mean(axis=1)
            resp     = F_fine[occ2, li_s:li_e].mean(axis=1) - baseline

            # Zero out fine units whose cells were stimulated in this trial.
            # A fine unit is "stimulated" if ANY cell in its block received light,
            # i.e. sp[cell, pattern] > 0 for any cell in that fine block.
            pp        = pattern_seq[k]
            lit_cells = sp[:, pp] > 0
            H2        = sc2['H_occ']
            cell_blk2 = sc2['cell_block']
            occ2_set  = sc2['occ_blocks']
            # Which occupied fine-block indices had at least one lit cell?
            lit_occ_idx = set()
            for ci in np.where(lit_cells)[0]:
                b    = cell_blk2[ci]
                idx  = np.searchsorted(occ2_set, b)
                if idx < len(occ2_set) and occ2_set[idx] == b:
                    lit_occ_idx.add(idx)
            for idx in lit_occ_idx:
                resp[idx] = 0.0

            R[k, :] = resp.astype(np.float32)
        return R

    def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps) -> np.ndarray:
        """
        Hierarchical spatially-filtered reconstruction.

        Three-pass analysis of the single-pass experiment:

        Pass A — coarse activity map
          Use coarse-scale patterns (scale 0) and their off-blocks to measure
          mean absolute response per occupied coarse block.  Coarse blocks
          below the activity threshold are suppressed — no cells responding
          there means no connectivity to recover.

        Pass B — medium activity map
          Repeat inside active coarse regions using medium-scale patterns.
          Medium sub-regions below threshold are suppressed.

        Pass C — fine reconstruction
          Least-squares at fine scale, but only for fine blocks inside
          doubly-active (active at both coarse AND medium) regions.
          Silent region blocks are excluded from both target and predictor
          sets — the regression problem is smaller and better conditioned.

        activity_threshold (set in __init__, default 0.1):
          Fraction of peak activity below which a region is considered silent.
          0.0 → no suppression (equivalent to old behaviour)
          0.1 → suppress anything below 10% of the most active region
          Raise if you see spurious connections; lower if real connections
          are being suppressed.
        """
        scales     = mask_result.extras['scales']
        NP_offsets = mask_result.extras['NP_offsets']
        sc0, sc1, sc2 = scales                    # coarse, medium, fine
        bs0, bs1, bs2 = self.block_sizes
        n_occ2 = mask_result.n_units
        NP     = mask_result.N_patterns
        sp     = mask_result.stim_profile         # (N_cells, NP_total)

        # ── Fine-unit stim indicator (n_occ_fine, NP_total) ───────────────────
        # sp_fine[j, p] = 1 if any cell in fine block j was illuminated in p
        occ2    = sc2['occ_blocks']
        cell_b2 = sc2['cell_block']
        sp_fine = np.zeros((n_occ2, NP), dtype=np.float32)
        for ci in range(sp.shape[0]):
            b   = cell_b2[ci]
            idx = np.searchsorted(occ2, b)
            if idx < n_occ2 and occ2[idx] == b:
                sp_fine[idx, :] = np.maximum(sp_fine[idx, :], sp[ci, :])

        # ── Epoch-average responses ───────────────────────────────────────────
        R_avg = np.zeros((NP, n_occ2), dtype=np.float64)
        for pp in range(NP):
            tidx = np.where(pattern_seq == pp)[0][:n_reps]
            if len(tidx):
                R_avg[pp, :] = R_unit_trials[tidx, :].mean(axis=0)

        # ── Geometric mapping: fine occ block → coarse/medium occ index ───────
        # For each fine block in occ2, find which occupied coarse/medium block
        # it belongs to.  Returns -1 if the parent scale has no match (shouldn't
        # happen with well-formed data, but handled gracefully).
        fine_to_coarse_occ = _fine_to_parent_occ(
            occ2, sc2['ncb'], sc0['occ_blocks'], sc0['ncb'], bs0 // bs2)
        fine_to_medium_occ = _fine_to_parent_occ(
            occ2, sc2['ncb'], sc1['occ_blocks'], sc1['ncb'], bs1 // bs2)

        # ── Pass A: coarse activity map ───────────────────────────────────────
        # For each occupied coarse block c, measure mean |response| of all
        # fine sub-blocks when c was NOT illuminated in coarse patterns.
        H0          = sc0['H_occ']                   # (NP0, n_occ_coarse)
        n_occ_coarse = len(sc0['occ_blocks'])
        NP0_start   = NP_offsets[0]
        activity_c  = np.zeros(n_occ_coarse)
        for c in range(n_occ_coarse):
            # Coarse pattern indices where block c was OFF
            off_p_rel  = np.where(H0[:, c] == 0)[0]
            off_p_abs  = NP0_start + off_p_rel      # global pattern indices
            # Fine blocks that belong to this coarse block
            fine_in_c  = np.where(fine_to_coarse_occ == c)[0]
            if len(off_p_abs) and len(fine_in_c):
                activity_c[c] = np.abs(R_avg[np.ix_(off_p_abs, fine_in_c)]).mean()

        # ── Pass B: medium activity map ───────────────────────────────────────
        H1           = sc1['H_occ']                  # (NP1, n_occ_medium)
        n_occ_medium = len(sc1['occ_blocks'])
        NP1_start    = NP_offsets[1]
        activity_m   = np.zeros(n_occ_medium)
        for m in range(n_occ_medium):
            off_p_rel  = np.where(H1[:, m] == 0)[0]
            off_p_abs  = NP1_start + off_p_rel
            fine_in_m  = np.where(fine_to_medium_occ == m)[0]
            if len(off_p_abs) and len(fine_in_m):
                activity_m[m] = np.abs(R_avg[np.ix_(off_p_abs, fine_in_m)]).mean()

        # ── Threshold and build fine active mask ──────────────────────────────
        peak       = max(activity_c.max(), activity_m.max(), 1e-12)
        thr        = self.activity_threshold * peak
        active_c   = activity_c > thr
        active_m   = activity_m > thr

        active_fine = np.zeros(n_occ2, dtype=bool)
        for j in range(n_occ2):
            c  = fine_to_coarse_occ[j]
            m  = fine_to_medium_occ[j]
            c_ok = (c < 0) or active_c[c]
            m_ok = (m < 0) or active_m[m]
            active_fine[j] = c_ok and m_ok

        # ── Pass C: fine-scale Hadamard matched filter, active blocks only ──────
        #
        # Fine patterns are generated by occ_hadamard() — a proper Hadamard
        # basis.  The matched filter is the optimal linear estimator for this
        # design: C[:, j] = H2[off_j, :].T @ R2[off_j, j] / |off_j|
        # It exploits column orthogonality and is better conditioned than
        # generic least-squares.
        #
        # The activity mask is applied as a POST-PROCESSING suppressor: run
        # the matched filter over ALL fine blocks, then zero out rows/cols
        # that belong to inactive spatial regions.  This avoids distorting
        # the matched filter by removing columns from H.
        #
        fine_pat_start = NP_offsets[2]
        H2 = sc2['H_occ']                        # (NP_2, n_occ_fine)
        R2 = R_avg[fine_pat_start:, :]            # (NP_2, n_occ_fine)

        C = np.zeros((n_occ2, n_occ2))
        for j in range(n_occ2):
            off_j = H2[:, j] == 0
            n_off = off_j.sum()
            if n_off == 0: continue
            C[:, j] = H2[off_j, :].T @ R2[off_j, j] / n_off

        np.fill_diagonal(C, 0)

        # Apply spatial activity mask: zero connections to/from silent regions
        inactive = ~active_fine
        C[inactive, :] = 0.0
        C[:, inactive] = 0.0
        return C

    def ground_truth(self, W, cx, cy, mask_result) -> np.ndarray:
        """Ground truth at fine (scale-2) block resolution."""
        sc2        = mask_result.extras['scales'][2]
        cell_block = sc2['cell_block']
        occ_blocks = sc2['occ_blocks']
        n_occ2     = mask_result.n_units
        N          = len(cx)
        W_block    = np.zeros((sc2['nb'], sc2['nb']), dtype=bool)
        for i in range(N):
            for j in range(N):
                if i != j and W[i, j] != 0:
                    W_block[cell_block[i], cell_block[j]] = True
        return W_block[np.ix_(occ_blocks, occ_blocks)]

    def n_patterns_estimate(self, N_cells: int) -> int:
        """Estimate total patterns across all three scales."""
        rng = np.random.default_rng(42)
        cx  = rng.uniform(0, self.N_px_x, N_cells)
        cy  = rng.uniform(0, self.N_px_y, N_cells)
        total = 0
        for bs in self.block_sizes:
            ncb = max(1, int(np.ceil(self.N_px_x / bs)))
            nrb = max(1, int(np.ceil(self.N_px_y / bs)))
            rb  = np.clip(np.ceil((cy - 0.5) / bs).astype(int), 0, nrb - 1)
            cb  = np.clip(np.ceil((cx - 0.5) / bs).astype(int), 0, ncb - 1)
            n_occ = len(np.unique(rb * ncb + cb))
            total += int(2 ** np.ceil(np.log2(max(n_occ + 1, 4 * n_occ)))) - 1
        return total

    def __repr__(self) -> str:
        bs = self.block_sizes
        return (f"MultiScaleHadamardMask("
                f"{self.N_px_x}×{self.N_px_y}px  "
                f"scales={bs[0]}/{bs[1]}/{bs[2]}px)")


# ══════════════════════════════════════════════════════════════════════════════
# BLOB DESIGN  (spatial utility used by SimplexMask)
# ══════════════════════════════════════════════════════════════════════════════

class BlobDesign:
    """
    Holds approximate neuron locations from segmentation (blobs / ROIs).

    Each blob is a circular region with a centre and radius.  Cells are
    assigned to their nearest blob (within radius); unassigned cells are
    ignored for stimulation but still contribute to the fluorescence signal.

    Analogous to HadamardDesign, but blob-shaped rather than rectangular.

    Parameters
    ──────────
    blob_cx, blob_cy : (n_blobs,) arrays — blob centre coordinates (pixels)
    blob_radii       : scalar or (n_blobs,) array — blob radius in pixels.
                       If scalar, all blobs share the same radius.
    max_assign_dist  : cells further than this from their nearest blob centre
                       are left unassigned (default: 2 × mean radius).
                       Set to np.inf to force-assign every cell.
    """

    def __init__(self, blob_cx: np.ndarray, blob_cy: np.ndarray,
                 blob_radii, max_assign_dist: float = None):
        self.blob_cx   = np.asarray(blob_cx, dtype=float)
        self.blob_cy   = np.asarray(blob_cy, dtype=float)
        n              = len(self.blob_cx)
        radii          = np.full(n, blob_radii) if np.isscalar(blob_radii) \
                         else np.asarray(blob_radii, dtype=float)
        self.blob_radii = radii
        self.n_blobs    = n
        self.max_assign_dist = (max_assign_dist if max_assign_dist is not None
                                else 2.0 * float(radii.mean()))

    def assign_cells(self, cx: np.ndarray,
                     cy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Assign each cell to its nearest blob.

        Returns
        ───────
        cell_blob   : (N_cells,) int — blob index per cell, -1 if unassigned
        occ_blobs   : sorted array of blob indices that have ≥1 cell assigned
        """
        dx = cx[:, None] - self.blob_cx[None, :]   # (N_cells, n_blobs)
        dy = cy[:, None] - self.blob_cy[None, :]
        dist = np.sqrt(dx**2 + dy**2)               # (N_cells, n_blobs)
        nearest      = dist.argmin(axis=1)           # (N_cells,)
        nearest_dist = dist[np.arange(len(cx)), nearest]
        cell_blob    = np.where(nearest_dist <= self.max_assign_dist,
                                nearest, -1).astype(int)
        occ_blobs    = np.unique(cell_blob[cell_blob >= 0])
        return cell_blob, occ_blobs

    def fluorescence_weights(self, cx: np.ndarray,
                             cy: np.ndarray) -> np.ndarray:
        """
        Gaussian-weighted fluorescence mixing matrix M  (n_blobs, N_cells).

        F_blob[b] = M[b, :] @ F_cells
        Each row is a normalised Gaussian centred on the blob, so the blob
        fluorescence is a weighted average of surrounding cells — analogous
        to the PSF mixing in HadamardMask.
        """
        dx   = cx[None, :] - self.blob_cx[:, None]   # (n_blobs, N_cells)
        dy   = cy[None, :] - self.blob_cy[:, None]
        sigma = self.blob_radii[:, None] / 2.0        # σ = radius / 2
        W    = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
        row_sums = W.sum(axis=1, keepdims=True).clip(1e-9)
        return (W / row_sums).astype(np.float64)      # (n_blobs, N_cells)

    def __repr__(self) -> str:
        r_mean = float(self.blob_radii.mean())
        return (f"BlobDesign({self.n_blobs} blobs  "
                f"r̄={r_mean:.1f}px  "
                f"max_assign={self.max_assign_dist:.1f}px)")


# ══════════════════════════════════════════════════════════════════════════════
# SIMPLEX MASK  (blob-level simplex stimulation)
# ══════════════════════════════════════════════════════════════════════════════

class SimplexMask(StimMask):
    """
    Stimulate structured subsets of blobs using a simplex design.

    Blobs are your segmented ROIs (approximate neuron locations).  A simplex
    pattern design selects which blobs are illuminated per trial — all cells
    inside a selected blob receive light.  Connectivity is recovered at blob
    level via least-squares regression on off-pattern blob responses.

    Why simplex over random?
    ────────────────────────
    A regular simplex in R^n_blobs has n_blobs + 1 equiangular vertices.
    Binarising these onto blob subsets gives patterns where:
      • Pairwise blob-pattern overlap is constant (equiangular design)
      • The regression matrix Φ^T Φ is as well-conditioned as possible for
        the given pattern count — strictly better than random when
        n_patterns ≈ n_blobs + 1
      • Patterns are deterministic (same across prep seeds) — reproducible

    Compared to HadamardMask
    ────────────────────────
    HadamardMask uses rectangular blocks and a matched filter.  SimplexMask
    uses blob ROIs from your segmentation and least-squares.  Use this when:
      • You have a segmentation (blob centres + radii)
      • Block boundaries don't align with neuron soma positions
      • You want to stimulate anatomically-meaningful units

    Parameters
    ──────────
    design       : BlobDesign — blob centres, radii, cell-assignment logic
    n_patterns   : number of stimulation patterns.
                   None → n_blobs + 1 (true regular simplex).
                   Larger values improve reconstruction at the cost of time.
    n_blobs_on   : blobs illuminated per pattern.
                   None → round(n_occ_blobs * density).
    density      : fraction of blobs ON when n_blobs_on is None (default 0.5).
    design_seed  : simplex orientation seed.  Patterns are the same across
                   network seeds — change this to try different orientations.
    """

    def __init__(self, design: BlobDesign,
                 n_patterns:  int   = None,
                 n_blobs_on:  int   = None,
                 density:     float = 0.5,
                 design_seed: int   = 0):
        self.design      = design
        self.n_patterns  = n_patterns
        self.n_blobs_on  = n_blobs_on
        self.density     = density
        self.design_seed = design_seed

    def _simplex_blob_patterns(self, n_occ: int, NP: int, k: int) -> np.ndarray:
        """
        Build (n_occ, NP) binary blob-pattern matrix via simplex vertex projection.

        Steps
        ─────
        1. Random Gaussian matrix in R^(n_occ × NP), fixed design_seed.
        2. QR orthogonalise columns → equiangular basis vectors.
        3. Centre each row (subtract per-blob mean across patterns) so the
           design is centred on the simplex centroid.
        4. For each pattern j, the k blobs with highest projection → ON.
           Result: every pattern illuminates exactly k blobs; pairwise overlap
           variance is minimised vs random.
        """
        rng_d = np.random.default_rng(self.design_seed)
        G     = rng_d.standard_normal((n_occ, NP))

        if NP <= n_occ:
            Q, _ = np.linalg.qr(G)
            V = Q[:, :NP]
        else:
            Q, _ = np.linalg.qr(G[:, :n_occ])
            V = np.empty((n_occ, NP))
            V[:, :n_occ] = Q
            for j in range(n_occ, NP):
                v = rng_d.standard_normal(n_occ)
                V[:, j] = v / (np.linalg.norm(v) + 1e-12)

        # Centre on the simplex centroid
        V -= V.mean(axis=1, keepdims=True)

        # Binarise: top-k blobs per pattern → ON
        blob_patterns = np.zeros((n_occ, NP), dtype=np.float32)
        for j in range(NP):
            col = V[:, j] + rng_d.standard_normal(n_occ) * 1e-9  # break ties
            top_k = np.argpartition(col, -k)[-k:]
            blob_patterns[top_k, j] = 1.0

        return blob_patterns

    def build(self, cx, cy, bio, rng) -> MaskResult:
        des = self.design
        N   = len(cx)

        # Assign cells to blobs
        cell_blob, occ_blobs = des.assign_cells(cx, cy)
        n_occ = len(occ_blobs)

        if n_occ == 0:
            raise ValueError("No cells assigned to any blob — check BlobDesign "
                             "positions and max_assign_dist")

        # Simplex pattern parameters
        NP = self.n_patterns if self.n_patterns is not None else n_occ + 1
        k  = (self.n_blobs_on if self.n_blobs_on is not None
              else max(1, round(n_occ * self.density)))
        k  = int(np.clip(k, 1, n_occ - 1))

        # Simplex patterns over occupied blobs: (n_occ, NP)
        blob_patterns = self._simplex_blob_patterns(n_occ, NP, k)

        # Map to cells: stim_profile[cell, pattern] = 1 if cell's blob is ON
        # Unassigned cells (cell_blob == -1) are never stimulated
        stim_profile = np.zeros((N, NP), dtype=np.float32)
        for ci in range(N):
            b = cell_blob[ci]
            if b < 0:
                continue
            occ_idx = np.searchsorted(occ_blobs, b)
            stim_profile[ci, :] = blob_patterns[occ_idx, :]

        # Gaussian-weighted fluorescence mixing matrix for blob-level readout
        # Shape: (n_blobs_total, N_cells) — we'll index to occ_blobs in extract
        M_bc = des.fluorescence_weights(cx, cy)  # (n_blobs, N_cells)

        return MaskResult(
            stim_profile = stim_profile,
            N_patterns   = NP,
            n_units      = n_occ,
            extras       = dict(
                cell_blob     = cell_blob,
                occ_blobs     = occ_blobs,
                blob_patterns = blob_patterns,   # (n_occ, NP)
                M_bc          = M_bc,            # (n_blobs_total, N_cells)
                n_occ         = n_occ,
                k             = k,
            ))

    def extract_responses(self, F_dff, stim_onsets, pattern_seq,
                          stim_dur, mask_result, analysis, dt) -> np.ndarray:
        """
        Measure baseline-subtracted blob-level responses for every trial.
        Stimulated blobs in each trial are zeroed out.
        """
        occ_blobs     = mask_result.extras['occ_blobs']
        blob_patterns = mask_result.extras['blob_patterns']   # (n_occ, NP)
        M_bc          = mask_result.extras['M_bc']            # (n_blobs_total, N_cells)
        n_occ         = mask_result.extras['n_occ']

        # Blob-level fluorescence: (n_blobs_total, N_t)
        F_blobs = M_bc @ F_dff                                # (n_blobs_total, N_t)

        n_trials = len(pattern_seq); N_t = F_dff.shape[1]
        n_es, n_ee, n_ls, n_le = analysis.window_steps(dt, stim_dur)
        R = np.zeros((n_trials, n_occ), dtype=np.float32)

        for trial_k in range(n_trials):
            t0   = int(round(stim_onsets[trial_k] / dt))
            ei_s = max(0, t0+n_es); ei_e = min(N_t, t0+n_ee)
            li_s = t0+n_ls;         li_e = min(N_t, t0+n_le)
            if ei_e <= ei_s or li_e <= li_s: continue

            pp       = pattern_seq[trial_k]
            baseline = F_blobs[occ_blobs, ei_s:ei_e].mean(axis=1)
            resp     = F_blobs[occ_blobs, li_s:li_e].mean(axis=1) - baseline

            # Zero out blobs that were ON in this pattern (they were stimulated)
            resp[blob_patterns[:, pp] == 1] = 0.0
            R[trial_k, :] = resp.astype(np.float32)

        return R

    def reconstruct(self, R_unit_trials, pattern_seq, mask_result, n_reps) -> np.ndarray:
        """
        Least-squares per target blob j using only off-patterns.

        For each blob j:
          1. Select trials where blob j was NOT stimulated
          2. Epoch-average those responses (≤ n_reps reps per pattern)
          3. Regress blob j's response onto the stim_profile of all other blobs
             → C[:, j] = estimated drive onto blob j from each source blob
        """
        bp    = mask_result.extras['blob_patterns']   # (n_occ, NP) binary
        n_occ = mask_result.n_units
        NP    = mask_result.N_patterns
        C     = np.zeros((n_occ, n_occ))

        # Epoch-average: R_avg[pattern, blob]
        R_avg = np.zeros((NP, n_occ), dtype=np.float64)
        for pp in range(NP):
            tidx = np.where(pattern_seq == pp)[0][:n_reps]
            if len(tidx):
                R_avg[pp, :] = R_unit_trials[tidx, :].mean(axis=0)

        for j in range(n_occ):
            # Patterns where blob j was OFF
            off_pats = np.where(bp[j, :] == 0)[0]
            if len(off_pats) < 2: continue

            keep  = [i for i in range(n_occ) if i != j]
            # Design matrix: (n_off_patterns, n_occ-1)
            Phi_j = bp[:, off_pats].T.astype(np.float64)[:, keep]
            R_j   = R_avg[off_pats, j]
            c_j, _, _, _ = np.linalg.lstsq(Phi_j, R_j, rcond=None)
            C[keep, j] = c_j

        np.fill_diagonal(C, 0)
        return C

    def ground_truth(self, W, cx, cy, mask_result) -> np.ndarray:
        """
        Build blob-level ground truth: W_blob[i, j] = True if any cell in
        blob i drives any cell in blob j.
        """
        cell_blob = mask_result.extras['cell_blob']
        occ_blobs = mask_result.extras['occ_blobs']
        n_occ     = mask_result.n_units
        N         = len(cx)

        # Map cell → occupied blob index (-1 for unassigned)
        cell_occ = np.full(N, -1, dtype=int)
        for ci in range(N):
            b = cell_blob[ci]
            if b >= 0:
                idx = np.searchsorted(occ_blobs, b)
                if idx < n_occ and occ_blobs[idx] == b:
                    cell_occ[ci] = idx

        W_blob = np.zeros((n_occ, n_occ), dtype=bool)
        for i in range(N):
            for j in range(N):
                if (i != j and W[i, j] != 0
                        and cell_occ[i] >= 0 and cell_occ[j] >= 0):
                    W_blob[cell_occ[i], cell_occ[j]] = True

        return W_blob

    def n_patterns_estimate(self, N_cells: int) -> int:
        # We don't know n_blobs yet, but n_blobs ≤ N_cells
        # Use n_blobs ≈ N_cells as a conservative upper bound
        if self.n_patterns is not None:
            return self.n_patterns
        return N_cells + 1   # true simplex upper bound

    def __repr__(self) -> str:
        k_str  = (f"n_blobs_on={self.n_blobs_on}" if self.n_blobs_on is not None
                  else f"density={self.density:.2f}")
        np_str = str(self.n_patterns) if self.n_patterns is not None else "n_blobs+1"
        return (f"SimplexMask({self.design}  "
                f"n_patterns={np_str}  {k_str}  "
                f"design_seed={self.design_seed})")
