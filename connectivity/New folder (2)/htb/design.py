"""
hadamard/design.py
──────────────────
HadamardDesign — FOV block layout + H matrices.
Knows nothing about biology, stimulation, or reconstruction.
Used only by HadamardMask.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import hadamard, pinv


class HadamardDesign:
    """
    Spatial Hadamard layout for a given FOV and block size.

    Builds and caches:
      H_exp   (had_n-1) × n_blocks  — illumination patterns (0/1)
      H_pinv  n_blocks × (had_n-1)  — pseudo-inverse for reconstruction
    """

    def __init__(self, N_px_x: int, N_px_y: int, block_size: int = 64):
        self.N_px_x     = N_px_x
        self.N_px_y     = N_px_y
        self.block_size = block_size
        self._build()

    def _build(self):
        bs = self.block_size
        self.row_edges = list(range(0, self.N_px_y, bs)) + [self.N_px_y]
        self.col_edges = list(range(0, self.N_px_x, bs)) + [self.N_px_x]
        self.n_rows_b  = len(self.row_edges) - 1
        self.n_cols_b  = len(self.col_edges) - 1
        self.n_blocks  = self.n_rows_b * self.n_cols_b
        had_n        = int(2**np.ceil(np.log2(self.n_blocks + 1)))
        H            = hadamard(had_n)
        Hbin         = ((H + 1) // 2).astype(np.uint8)
        self.H_exp   = Hbin[1:, np.arange(1, self.n_blocks+1)]
        self.H_pinv  = pinv(self.H_exp.astype(float))

    def occ_hadamard(self, n_occ: int) -> np.ndarray:
        """Balanced Hadamard over occupied blocks only — shape (N_pulses, n_occ)."""
        had_n = int(2**np.ceil(np.log2(max(n_occ+1, 4*n_occ))))
        return ((hadamard(had_n)[1:, 1:n_occ+1] + 1) / 2).astype(float)

    def __repr__(self) -> str:
        return (f"HadamardDesign({self.N_px_x}×{self.N_px_y}px  "
                f"block={self.block_size}px  "
                f"grid={self.n_cols_b}×{self.n_rows_b}={self.n_blocks} blocks)")
