"""
viz_protocol.py
───────────────
Static protocol visualiser.  Edit the protocol block below and run:

    python viz_protocol.py
    python viz_protocol.py --save protocol.png
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── Paste your protocol here ──────────────────────────────────────────────────
from htb import StimProtocol, BioParams, AnalysisConfig

protocol = StimProtocol(
    stim_dur              = 1.8038,
    stim_min_isi          = 2.2538,
    illumination_power_mw = 1.7398,
    n_pulses              = 5,
    pulse_width_frac      = 0.3415,
    intensity_start       = 0.6379,
    intensity_end         = 0.0192,
    pre_stim_quiet_s      = 0.2729,
)

bio      = BioParams()
analysis = AnalysisConfig.from_bio(bio)

# ── Optional F1 label (set to a float to annotate) ───────────────────────────
F1 = None

# ─────────────────────────────────────────────────────────────────────────────

DARK   = '#121215'
BLUE   = '#74c0fc'
YELLOW = '#ffd43b'
GREEN  = '#51cf66'
RED    = '#ff6b6b'
GREY   = '#888888'

FS    = 14   # base font size
FS_SM = 12   # small labels


def _metrics(proto, analysis, time_budget_s=300.0):
    stim_ms = proto.stim_dur * 1000
    dead_ms = (proto.stim_min_isi - proto.stim_dur) * 1000
    ls = max(analysis.late_start_s * 1000,
             stim_ms + analysis.late_post_buf_s * 1000)
    le = max(ls + analysis.late_min_width_s * 1000,
             analysis.late_end_s * 1000)
    return dict(
        active_ms = (proto.stim_dur - proto.pre_stim_quiet_s) * 1000,
        period_ms = proto.stim_min_isi * 1000,
        dead_ms   = dead_ms,
        n_trials  = int(time_budget_s / proto.stim_min_isi),
        stim_ms   = stim_ms,
        es = analysis.early_start_s * 1000,
        ee = analysis.early_end_s   * 1000,
        ls = ls, le = le,
    )


def _shape_tag(proto):
    i0, i1 = proto.intensity_start, proto.intensity_end
    if   proto.n_pulses == 1:   return 'single pulse'
    elif abs(i0 - i1) < 0.1:   return 'pulse train'
    elif i1 > i0:               return 'ramp up'
    else:                       return 'ramp down'


def plot_protocol(proto, bio, analysis, f1=None, save_path=None):
    dt = bio.dt
    m  = _metrics(proto, analysis)

    wv     = proto.build_vector(dt) * proto.illumination_power_mw
    t_stim = np.arange(len(wv)) * dt * 1000

    pre_ms     = max(300.0, abs(analysis.early_start_s) * 1000 + 100)
    pre_steps  = int(round(pre_ms / (dt * 1000)))
    post_steps = int(round((m['dead_ms'] + 100) / (dt * 1000)))

    t_full = np.concatenate([
        np.arange(-pre_steps, 0)     * dt * 1000,
        t_stim,
        np.arange(1, post_steps + 1) * dt * 1000 + t_stim[-1],
    ])
    v_full = np.concatenate([np.zeros(pre_steps), wv, np.zeros(post_steps)])
    peak_pw = wv.max() if len(wv) > 0 else 1.0

    # ── Layout ────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 8), facecolor=DARK)
    gs  = gridspec.GridSpec(
        3, 2, figure=fig,
        left=0.07, right=0.97, top=0.91, bottom=0.09,
        hspace=0.12, wspace=0.30,
        height_ratios=[4, 1, 1],
        width_ratios=[3, 1],
    )
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_win  = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    ax_ctx  = fig.add_subplot(gs[2, 0], sharex=ax_wave)
    ax_meta = fig.add_subplot(gs[:, 1])

    for ax in (ax_wave, ax_win, ax_ctx, ax_meta):
        ax.set_facecolor(DARK)
        for sp in ax.spines.values():
            sp.set_color('#333')

    # ── Waveform ──────────────────────────────────────────────────────────────
    ax_wave.fill_between(t_full, v_full, alpha=0.25, color=BLUE)
    ax_wave.plot(t_full, v_full, color=BLUE, lw=2.0)
    ax_wave.axvline(0,            color=GREY, ls=':', lw=1.2, label='stim onset')
    ax_wave.axvline(m['stim_ms'], color=RED,  ls='--', lw=1.2, label='stim end')

    if proto.pre_stim_quiet_s > 0:
        ax_wave.axvspan(0, proto.pre_stim_quiet_s * 1000,
                        color='#ffffff', alpha=0.04)
        ax_wave.text(proto.pre_stim_quiet_s * 500, peak_pw * 0.92,
                     'pre-quiet', color='#666', fontsize=FS_SM, ha='center')

    if abs(proto.intensity_start - proto.intensity_end) > 0.05:
        ax_wave.annotate(
            f'amp  {proto.intensity_start:.2f} → {proto.intensity_end:.2f}',
            xy=(m['stim_ms'] * 0.15, peak_pw),
            fontsize=FS_SM, color='#aaa', ha='left', va='bottom',
        )

    ax_wave.set_ylabel('Power (mW/mm²)', color='white', fontsize=FS)
    ax_wave.tick_params(colors='white', labelsize=FS_SM, labelbottom=False)
    ax_wave.set_xlim(t_full[0], t_full[-1])
    ax_wave.set_ylim(-peak_pw * 0.08, peak_pw * 1.20)
    ax_wave.legend(loc='upper right', fontsize=FS_SM,
                   facecolor=DARK, labelcolor='white', framealpha=0.5)

    title = f"StimProtocol — {proto.describe()}"
    if f1 is not None:
        title += f"   |   F1 = {f1:.3f}"
    fig.suptitle(title, color='white', fontsize=11, y=0.97, ha='center')

    # ── Windows ───────────────────────────────────────────────────────────────
    ax_win.axvspan(m['es'], m['ee'], color=YELLOW, alpha=0.45,
                   label=f"baseline  {m['es']:.0f} – {m['ee']:.0f} ms")
    ax_win.axvspan(m['ls'], m['le'], color=GREEN,  alpha=0.45,
                   label=f"response  {m['ls']:.0f} – {m['le']:.0f} ms")
    ax_win.axvline(0,            color=GREY, ls=':', lw=1.2)
    ax_win.axvline(m['stim_ms'], color=RED,  ls='--', lw=1.2)
    ax_win.set_yticks([])
    ax_win.tick_params(colors='white', labelsize=FS_SM, labelbottom=False)
    ax_win.set_ylabel('windows', color='#888', fontsize=FS_SM)
    ax_win.legend(loc='upper right', fontsize=FS_SM,
                  facecolor=DARK, labelcolor='white', framealpha=0.5)

    # ── Context (one full ISI) ────────────────────────────────────────────────
    next_onset = proto.stim_min_isi * 1000
    t_ghost    = t_stim + next_onset
    in_view    = t_ghost <= t_full[-1]
    if in_view.any():
        ax_ctx.fill_between(t_ghost[in_view], wv[in_view], alpha=0.10, color=BLUE)
        ax_ctx.plot(t_ghost[in_view], wv[in_view], color=BLUE, lw=1.0, alpha=0.3)
    ax_ctx.fill_between(t_full, v_full, alpha=0.18, color=BLUE)
    ax_ctx.plot(t_full, v_full, color=BLUE, lw=1.8)
    ax_ctx.axvline(0,            color=GREY, ls=':', lw=1.2)
    ax_ctx.axvline(m['stim_ms'], color=RED,  ls='--', lw=1.2)
    if in_view.any():
        ax_ctx.axvline(next_onset, color=GREY, ls=':', lw=0.8, alpha=0.5)

    y_br = peak_pw * 0.55
    ax_ctx.annotate('', xy=(next_onset, y_br), xytext=(0, y_br),
                    arrowprops=dict(arrowstyle='<->', color='#555', lw=1.2))
    ax_ctx.text(next_onset / 2, y_br * 1.18,
                f"ISI  {next_onset:.0f} ms",
                color='#888', fontsize=FS_SM, ha='center')

    ax_ctx.set_ylabel('context', color='#888', fontsize=FS_SM)
    ax_ctx.set_xlabel('Time (ms)', color='white', fontsize=FS)
    ax_ctx.tick_params(colors='white', labelsize=FS_SM)
    ax_ctx.set_yticks([])
    ax_ctx.set_ylim(-peak_pw * 0.08, peak_pw * 1.45)

    # ── Metrics table ─────────────────────────────────────────────────────────
    ax_meta.axis('off')

    rows = [
        ('Shape',             _shape_tag(proto)),
        ('Pulses',            str(proto.n_pulses)),
        ('Duty cycle',        f"{proto.pulse_width_frac*100:.1f}%"),
        ('Pre-quiet',         f"{proto.pre_stim_quiet_s*1000:.0f} ms"),
        ('Active window',     f"{m['active_ms']:.0f} ms"),
        ('Stim duration',     f"{m['stim_ms']:.0f} ms"),
        ('ISI (start→start)', f"{m['period_ms']:.0f} ms"),
        ('Dead time',         f"{m['dead_ms']:.0f} ms"),
        ('Peak power',        f"{proto.illumination_power_mw:.3f} mW/mm²"),
        ('', ''),
        ('Baseline window',   f"{m['ee']-m['es']:.0f} ms"),
        ('Response window',   f"{m['le']-m['ls']:.0f} ms"),
        ('', ''),
        ('Trials / 5 min',    str(m['n_trials'])),
        ('Trials / 10 min',   str(m['n_trials'] * 2)),
    ]

    y = 0.97
    ax_meta.text(0.02, y, 'Protocol metrics', transform=ax_meta.transAxes,
                 color='white', fontsize=FS, fontweight='bold', va='top')
    y -= 0.06
    # divider drawn as a line in axes coordinates
    ax_meta.plot([0.0, 1.0], [y + 0.018, y + 0.018],
                 color='#333', lw=0.5,
                 transform=ax_meta.transAxes, clip_on=False)

    row_h = 0.054
    for label, value in rows:
        if not label:
            y -= row_h * 0.5
            continue
        ax_meta.text(0.02, y, label, transform=ax_meta.transAxes,
                     color='#888', fontsize=FS_SM, va='top')
        ax_meta.text(0.98, y, value, transform=ax_meta.transAxes,
                     color='white', fontsize=FS_SM, va='top', ha='right')
        y -= row_h

    if f1 is not None:
        ax_meta.text(0.5, 0.03, f"F1 = {f1:.3f}", transform=ax_meta.transAxes,
                     color=GREEN, fontsize=16, ha='center', va='bottom',
                     fontweight='bold')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=DARK)
        print(f"Saved → {save_path}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualise a StimProtocol')
    parser.add_argument('--save', metavar='PATH', default=None,
                        help='Save figure to file')
    args = parser.parse_args()
    plot_protocol(protocol, bio, analysis, f1=F1, save_path=args.save)