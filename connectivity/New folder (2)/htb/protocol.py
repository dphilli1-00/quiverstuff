"""
hadamard/protocol.py
────────────────────
StimProtocol — stimulation waveform + timing.
Knows nothing about the network or mask.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

DARK = '#121215'


@dataclass
class StimProtocol:
    """
    Stimulation waveform + timing. Builds its own sample vector.

    Waveform layout:
      |<pre_quiet>|<── n_pulses pulses ──>|
      |<──────────── stim_dur ───────────>|
      |<── stim_dur + stim_min_isi (start-to-start period) ──>|

    Shape presets:
      constant pulse:  n_pulses=1,  i_start≈i_end≈1, pulse_width_frac≈1
      pulse train:     n_pulses=N,  i_start≈i_end
      ramp up:         n_pulses=N,  i_start=0, i_end=1
      ramp down:       n_pulses=N,  i_start=1, i_end=0
    """
    stim_dur:              float = 0.47
    stim_min_isi:          float = 1.50   # start-to-start period (s)
    illumination_power_mw: float = 2.0    # mW/mm² at sample
    n_pulses:              int   = 10
    pulse_width_frac:      float = 0.30
    intensity_start:       float = 1.0
    intensity_end:         float = 1.0
    pre_stim_quiet_s:      float = 0.0

    def build_vector(self, dt: float) -> np.ndarray:
        """
        Build energy-normalised waveform sample vector.
        Only scales DOWN to unit energy — never amplifies beyond peak=1.0.
        """
        n      = max(1, round(self.stim_dur / dt))
        vec    = np.zeros(n, dtype=np.float64)
        pre    = self.pre_stim_quiet_s
        active = max(pre + dt, self.stim_dur) - pre
        if active <= 0 or self.n_pulses < 1:
            return vec.astype(np.float32)
        period = active / self.n_pulses
        width  = period * min(self.pulse_width_frac, 0.95)
        amps   = (np.array([0.5*(self.intensity_start + self.intensity_end)])
                  if self.n_pulses == 1
                  else np.linspace(self.intensity_start, self.intensity_end,
                                   self.n_pulses))
        for pi in range(self.n_pulses):
            i0 = max(0, min(int(round((pre + pi*period)       / dt)), n))
            i1 = max(0, min(int(round((pre + pi*period+width) / dt)), n))
            if i1 > i0: vec[i0:i1] = amps[pi]
        energy = vec.sum() * dt
        if energy > 1e-9:
            v_n = vec / energy
            vec = v_n if v_n.max() <= 1.0 else vec / vec.max()
        return vec.astype(np.float32)

    @property
    def active_window_s(self) -> float:
        return max(0.0, self.stim_dur - self.pre_stim_quiet_s)

    def describe(self) -> str:
        i0, i1 = self.intensity_start, self.intensity_end
        if   self.n_pulses == 1:   shape = 'single_pulse'
        elif abs(i0-i1) < 0.1:    shape = 'pulse_train'
        elif i1 > i0:              shape = 'ramp_up'
        else:                      shape = 'ramp_down'
        return (f"{shape}  n={self.n_pulses}  duty={self.pulse_width_frac:.2f}  "
                f"amp={i0:.2f}→{i1:.2f}  pre={self.pre_stim_quiet_s:.2f}s  "
                f"dur={self.stim_dur:.2f}s  isi={self.stim_min_isi:.2f}s  "
                f"pwr={self.illumination_power_mw:.2f}mW/mm²")

    def plot(self, bio, analysis, f1: float = 0.0, save_path: Optional[str] = None):
        """Show waveform + analysis windows. bio and analysis passed to avoid circular import."""
        dt    = bio.dt
        wv    = self.build_vector(dt) * self.illumination_power_mw
        t_stim = np.arange(len(wv)) * dt * 1000
        pre_steps = int((abs(analysis.early_start_s) + 0.05) / dt)
        isi_steps = int(self.stim_min_isi / dt)
        t_full = np.concatenate([np.arange(-pre_steps, 0)*dt*1000,
                                 t_stim,
                                 np.arange(1, isi_steps+1)*dt*1000 + t_stim[-1]])
        v_full = np.concatenate([np.zeros(pre_steps), wv, np.zeros(isi_steps)])
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 5), facecolor=DARK,
                                      gridspec_kw={'height_ratios': [3, 1]})
        for a_ in (ax, ax2): a_.set_facecolor(DARK)
        ax.fill_between(t_full, v_full, alpha=0.4, color='#74c0fc')
        ax.plot(t_full, v_full, color='#74c0fc', lw=1.5)
        ax.axvline(0, color='#aaa', ls=':', lw=1, label='stim onset')
        ax.axvline(self.stim_dur*1000, color='#ff6b6b', ls='--', lw=1, label='stim end')
        ax.set_ylabel('Power (mW/mm²)', color='white')
        ax.set_title(f"StimProtocol  |  {self.describe()}"
                     + (f"  |  F1={f1:.3f}" if f1 else ""), color='white', fontsize=8)
        ax.tick_params(colors='white')
        ax.legend(facecolor=DARK, labelcolor='white', fontsize=8, framealpha=0.4)
        for sp in ax.spines.values(): sp.set_color('#444')
        stim_ms = self.stim_dur * 1000
        es = analysis.early_start_s*1000; ee = analysis.early_end_s*1000
        ls = max(analysis.late_start_s*1000, stim_ms + analysis.late_post_buf_s*1000)
        le = max(ls + analysis.late_min_width_s*1000, analysis.late_end_s*1000)
        ax2.axvspan(es, ee, alpha=0.4, color='#ffd43b',
                    label=f'baseline ({es:.0f}–{ee:.0f}ms)')
        ax2.axvspan(ls, le, alpha=0.4, color='#51cf66',
                    label=f'response ({ls:.0f}–{le:.0f}ms)')
        ax2.axvline(0, color='#aaa', ls=':', lw=1)
        ax2.axvline(stim_ms, color='#ff6b6b', ls='--', lw=1)
        ax2.set_xlim(ax.get_xlim()); ax2.set_xlabel('Time (ms)', color='white')
        ax2.set_yticks([]); ax2.tick_params(colors='white')
        ax2.legend(facecolor=DARK, labelcolor='white', fontsize=8,
                   framealpha=0.4, loc='upper right')
        for sp in ax2.spines.values(): sp.set_color('#444')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
        plt.show()
