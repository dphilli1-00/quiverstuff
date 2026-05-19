# =============================================================================
# process_simplex_data.py  —  Optogenetic Circuit Analyzer (v4.7)
#
# Complete Python translation of process_simplex_data.m.
# Uses LoadUbjson.py and QStateMovie.py for .qsm I/O.
#
# File locations:
#   This script  : C:\Users\dana.phillips\source\
#   QStateMovie  : C:\Users\dana.phillips\source\repos\Analysis\Python Functions\PythonQSM\
#   LoadUbjson   : (same PythonQSM folder)
#
# Dependencies:
#   pip install numpy scipy scikit-image tqdm numba
#
# Usage:
#   Full mode (default):
#     python process_simplex_data.py [top_dir [top_dir ...]]
#     -> outputs: *.blobtraces.h5
#
#   Fast mode (mean trace + stim trials + minimal metadata only):
#     python process_simplex_data.py [top_dir ...] --fast
#     -> outputs: *.blobtraces.fast.h5
#
#   Regenerate (reprocess even if output already exists):
#     python process_simplex_data.py [top_dir ...] --regenerate
#     python process_simplex_data.py [top_dir ...] --fast --regenerate
#
#   Multiple directories:
#     python process_simplex_data.py D:/data/expA D:/data/expB --regenerate
#     (omit positional args to pick multiple directories from a GUI;
#      Cancel ends selection.)
#
# =============================================================================

import os
import sys
import glob
import shutil
import tempfile
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy.io   as sio
import h5py
import scipy.stats as stats
from scipy.ndimage   import label as nd_label
from skimage.measure import regionprops
from tkinter import Tk, filedialog, messagebox
from tqdm import tqdm

# QStateMovie and LoadUbjson live in a different directory from this script.
_QSM_DIR = r"C:\Users\dana.phillips\source\repos\Analysis\Python Functions\PythonQSM"
if _QSM_DIR not in sys.path:
    sys.path.insert(0, _QSM_DIR)

from QStateMovie import load_movie  # kept for small-file fallback
import LoadUbjson


# =============================================================================
# Chunked / streaming QSM I/O
# =============================================================================

# Frames read per chunk during the streaming pass.
# 800x160 px x 1024 frames x 2 bytes ~ 262 MB - safe on 32 GB.
# Lower this if working with higher-resolution files.
_CHUNK_FRAMES = 1024

# Worker processes for the parallel blob loop.
# None -> os.cpu_count(); set an integer to cap it.
_N_WORKERS = None


def _qsm_geometry(filename):
    """
    Read only the UBJSON metadata from a .qsm file.

    Returns
    -------
    metadata     : dict   (full parsed UBJSON)
    dtype        : np.dtype
    h, w         : int    (spatial dims after axis normalisation)
    n_frames     : int
    data_end     : int    (byte offset where pixel data ends = metadata start)

    QSM layout:
        [0 .. data_end)         raw pixels, Fortran-order, shape (w, h, T)
        [data_end .. -8)        UBJSON metadata (UTF-8 text)
        [-8 .. EOF)             uint64 LE  =  data_end
    """
    metadata = -1
    dtype = -1
    h = -1
    w = -1
    n_frames= - 1
    data_end=-1 
    from QStateMovie import get_metadata_address, get_metadata_string
    data_end   = get_metadata_address(filename=str(filename))
    try:
        meta_bytes = get_metadata_string(filename=str(filename),
                                         metadata_start=data_end)
        metadata   = LoadUbjson.load_ubjson(input=meta_bytes)

        dtype     = np.dtype(metadata['dataType'])
        raw_shape = tuple(int(x) for x in metadata['size'])   # Fortran: (w, h, T)
    
        # Mirror load_movie's yDimensionFirst transpose (only timeDim==3 path exists)
        if metadata.get('yDimensionFirst', False):
            raw_shape = (raw_shape[1], raw_shape[0], raw_shape[2])
    
        # Mirror process_simplex_data's shape normalisation:
        #   if data.shape[0] > data.shape[1]: data = data.transpose(1,0,2)
        #   h, w, T = data.shape;  h, w = w, h
        s = raw_shape
        if s[0] > s[1]:
            s = (s[1], s[0], s[2])
        h, w, n_frames = s[1], s[0], s[2]
    
        return metadata, dtype, h, w, n_frames, data_end
    except:
        return metadata, dtype, h, w, n_frames, data_end


def _open_mmap(filename, dtype, h, w, n_frames):
    """
    Return a read-only memory-mapped view of the pixel block as uint16
    with shape (h*w, n_frames), Fortran order (so column = one frame).

    No physical RAM is allocated until pages are actually accessed.
    """
    mm = np.memmap(str(filename), dtype=dtype, mode='r',
                   offset=0, shape=(h * w, n_frames), order='F')
    if dtype != np.uint16:
        # Cast view - still zero-copy until accessed
        mm = mm.view(np.uint16)
    return mm


# =============================================================================
# Chunked accumulator numba kernels
# =============================================================================

from numba import njit, prange


@njit(parallel=True, cache=True)
def _acc_sum_ss_u16(data, out_sum, out_ss):
    """
    Accumulate sum and sum-of-squares from a uint16 chunk (n_pix, T_chunk)
    into float64 accumulators (T_total,) at offset t0.
    Called once per chunk; t0 tells us where in the full frame axis we are.
    out_sum and out_ss must be pre-sliced to the right frame range by the
    caller (pass out_sum[t0:t1] etc.) to keep this kernel simple.
    """
    n_pix, T = data.shape
    for t in prange(T):
        s = np.float64(0.0)
        q = np.float64(0.0)
        for p in range(n_pix):
            v  = np.float64(data[p, t])
            s += v
            q += v * v
        out_sum[t] += s
        out_ss[t]  += q


@njit(parallel=True, cache=True)
def _acc_rowsel_sum_ss_u16(data, row_idx, out_sum, out_ss, out_min, out_max):
    """
    Accumulate sum/SS/min/max for a row-subset of a uint16 chunk.
    out_* are pre-sliced to the right frame range by the caller.
    """
    n_rows = row_idx.shape[0]
    T      = data.shape[1]
    for t in prange(T):
        s  = np.float64(0.0)
        q  = np.float64(0.0)
        mn = out_min[t]   # carry forward running min/max across chunks
        mx = out_max[t]
        for i in range(n_rows):
            v  = np.float64(data[row_idx[i], t])
            s += v
            q += v * v
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        out_sum[t] += s
        out_ss[t]  += q
        out_min[t]  = mn
        out_max[t]  = mx


@njit(parallel=True, cache=True)
def _acc_hist2d_u16(data, num_bins, bin_width, out):
    """
    Accumulate a 2-D histogram from a uint16 chunk (n_pix, T_chunk)
    into out (num_bins, T_total) pre-sliced to the right frame range.
    """
    n_pix, T = data.shape
    for t in prange(T):
        for p in range(n_pix):
            b = data[p, t] // bin_width
            if b >= num_bins:
                b = num_bins - 1
            out[b, t] += 1


def _warmup_acc_kernels():
    """JIT-compile all accumulator kernels at import time."""
    d   = np.zeros((4, 8), dtype=np.uint16)
    idx = np.array([0, 1], dtype=np.int64)
    s   = np.zeros(8, dtype=np.float64)
    q   = np.zeros(8, dtype=np.float64)
    mn  = np.full(8, 65535.0, dtype=np.float32)
    mx  = np.zeros(8, dtype=np.float32)
    h   = np.zeros((4, 8), dtype=np.uint32)
    _acc_sum_ss_u16(d, s.copy(), q.copy())
    _acc_rowsel_sum_ss_u16(d, idx, s.copy(), q.copy(), mn.copy(), mx.copy())
    _acc_hist2d_u16(d, 4, 128, h.copy())

_warmup_acc_kernels()


# =============================================================================
# Streaming pass  -  one read through the file, no full-movie array in RAM
# =============================================================================

def _stream_global_stats(filename, h, w, n_frames, n_pix,
                         bg_indices, dmd_mask_indices,
                         num_bins, bin_width,
                         n_samp_global, n_samp_bg,
                         fast):
    """
    Single streaming pass over a .qsm file.  Reads _CHUNK_FRAMES at a time
    via mmap; accumulates all global, background, per-mask, and histogram
    statistics without ever holding the full movie in RAM.

    Also collects reservoir-sampled rows for median/MAD estimation.

    Parameters
    ----------
    filename         : str / Path
    h, w, n_frames   : int
    n_pix            : int  (= h * w)
    bg_indices       : int64 array  - flat pixel indices of background
    dmd_mask_indices : list of int64 arrays  - one per DMD mask
    num_bins         : int
    bin_width        : int  (= 65535 // num_bins, for uint16 uniform bins)
    n_samp_global    : int  - reservoir sample size for global median/MAD
    n_samp_bg        : int  - reservoir sample size for bg median/MAD
    fast             : bool - if True, skip histograms and bg stats

    Returns
    -------
    dict with keys:
        sum_all, ss_all                         float64 (T,)
        global_mean, global_std                 float32 (T,)
        global_hist                             uint32  (num_bins, T)  [full only]
        sum_bg, ss_bg, bg_min, bg_max           float64/float32 (T,)  [full only]
        bg_mean, bg_std                         float32 (T,)           [full only]
        mask_sum, mask_ss                       float64 (n_masks, T)   [full only]
        mask_hist                               uint32  (num_bins, T, n_masks) [full]
        samp_global_f32                         float32 (n_samp, T)
        samp_bg_f32                             float32 (n_samp, T)    [full only]
    """
    # QSM pixel data is always uint16 in practice; _open_mmap handles dtype cast.
    mm = _open_mmap(filename, np.dtype('uint16'), h, w, n_frames)

    n_masks    = len(dmd_mask_indices)
    sum_all    = np.zeros(n_frames, dtype=np.float64)
    ss_all     = np.zeros(n_frames, dtype=np.float64)

    if not fast:
        global_hist = np.zeros((num_bins, n_frames), dtype=np.uint32)
        sum_bg      = np.zeros(n_frames, dtype=np.float64)
        ss_bg       = np.zeros(n_frames, dtype=np.float64)
        bg_min      = np.full(n_frames, 65535.0, dtype=np.float32)
        bg_max      = np.zeros(n_frames, dtype=np.float32)
        mask_sum    = np.zeros((n_masks, n_frames), dtype=np.float64)
        mask_ss     = np.zeros((n_masks, n_frames), dtype=np.float64)
        mask_hist   = np.zeros((num_bins, n_frames, n_masks), dtype=np.uint32)

    # Reservoir sample buffers - store raw uint16, convert after pass
    samp_global_u16 = np.zeros((n_samp_global, n_frames), dtype=np.uint16)
    samp_global_idx = np.sort(
        np.random.choice(n_pix, size=n_samp_global, replace=False)
    ).astype(np.int64)

    if not fast:
        n_bg            = len(bg_indices)
        samp_bg_u16     = np.zeros((n_samp_bg, n_frames), dtype=np.uint16)
        samp_bg_sel     = np.sort(
            np.random.choice(n_bg, size=n_samp_bg, replace=False)
        ).astype(np.int64)
        samp_bg_idx     = bg_indices[samp_bg_sel]

    tqdm.write("  Streaming pass...")
    for t0 in tqdm(range(0, n_frames, _CHUNK_FRAMES),
                   desc="    chunks", unit="chunk", position=1, leave=False):
        t1    = min(t0 + _CHUNK_FRAMES, n_frames)
        chunk = np.ascontiguousarray(mm[:, t0:t1], dtype=np.uint16)

        _acc_sum_ss_u16(chunk, sum_all[t0:t1], ss_all[t0:t1])

        # Reservoir sample rows (same indices every chunk, just different frames)
        samp_global_u16[:, t0:t1] = chunk[samp_global_idx, :]

        if not fast:
            _acc_hist2d_u16(chunk, num_bins, bin_width, global_hist[:, t0:t1])

            _acc_rowsel_sum_ss_u16(
                chunk, bg_indices,
                sum_bg[t0:t1], ss_bg[t0:t1], bg_min[t0:t1], bg_max[t0:t1])
            samp_bg_u16[:, t0:t1] = chunk[samp_bg_idx, :]

            for i_m, mp in enumerate(dmd_mask_indices):
                # Per-mask sum/SS only (min/max not needed; mean/std derived
                # from sum_all - mask_sum arithmetic after the streaming pass)
                _acc_sum_ss_u16(chunk[mp, :],
                                mask_sum[i_m, t0:t1], mask_ss[i_m, t0:t1])
                _acc_hist2d_u16(chunk[mp, :], num_bins, bin_width,
                                mask_hist[:, t0:t1, i_m])

    del mm  # release mmap

    # -- Finalise global mean / std --------------------------------------------
    global_mean = (sum_all / n_pix).astype(np.float32)
    global_std  = np.sqrt(np.maximum(
        ss_all / n_pix - (sum_all / n_pix) ** 2, 0.0)).astype(np.float32)

    samp_global_f32 = samp_global_u16.astype(np.float32)

    out = dict(
        sum_all        = sum_all,
        ss_all         = ss_all,
        global_mean    = global_mean,
        global_std     = global_std,
        samp_global_f32= samp_global_f32,
    )

    if not fast:
        n_bg    = len(bg_indices)
        bg_mean = (sum_bg / n_bg).astype(np.float32)
        bg_std  = np.sqrt(np.maximum(
            ss_bg / n_bg - (sum_bg / n_bg) ** 2, 0.0)).astype(np.float32)

        # Derived histogram arrays
        stim_hist_sum      = mask_hist.sum(axis=2)
        bg_hist_counts     = (global_hist.astype(np.int64)
                              - stim_hist_sum.astype(np.int64)).clip(0).astype(np.uint32)
        mask_bg_hist       = np.zeros_like(mask_hist)
        for i_m in range(n_masks):
            mask_bg_hist[:, :, i_m] = (
                global_hist.astype(np.int64)
                - mask_hist[:, :, i_m].astype(np.int64)
            ).clip(0).astype(np.uint32)

        # Per-mask background mean/std via sum arithmetic (no extra read)
        mask_bg_mean = np.zeros((n_masks, n_frames), dtype=np.float32)
        mask_bg_std  = np.zeros((n_masks, n_frames), dtype=np.float32)
        for i_m, mp in enumerate(dmd_mask_indices):
            n_mask_pix        = len(mp)
            n_bg_m            = n_pix - n_mask_pix
            mean_bg_m         = (sum_all - mask_sum[i_m]) / n_bg_m
            var_bg_m          = np.maximum(
                (ss_all - mask_ss[i_m]) / n_bg_m - mean_bg_m ** 2, 0.0)
            mask_bg_mean[i_m] = mean_bg_m.astype(np.float32)
            mask_bg_std[i_m]  = np.sqrt(var_bg_m).astype(np.float32)

        out.update(dict(
            global_hist     = global_hist,
            sum_bg          = sum_bg,
            ss_bg           = ss_bg,
            bg_min          = bg_min,
            bg_max          = bg_max,
            bg_mean         = bg_mean,
            bg_std          = bg_std,
            mask_sum        = mask_sum,
            mask_ss         = mask_ss,
            mask_hist       = mask_hist,
            bg_hist_counts  = bg_hist_counts,
            mask_bg_hist    = mask_bg_hist,
            mask_bg_mean    = mask_bg_mean,
            mask_bg_std     = mask_bg_std,
            samp_bg_f32     = samp_bg_u16.astype(np.float32),
        ))

    return out


# =============================================================================
# Per-blob worker  -  runs in a child process, mmaps independently
# =============================================================================

def _process_blob_worker(args):
    """
    Top-level picklable worker: process one blob entirely.

    args is a dict so we can add fields without breaking the signature.
    All numpy arrays passed in args are small (T-length vectors, not full movie).

    The worker mmaps the .qsm file to read only the blob's pixel rows -
    no shared RAM with the main process.
    """
    import sys as _sys
    _qsm_dir = args['qsm_dir']
    if _qsm_dir not in _sys.path:
        _sys.path.insert(0, _qsm_dir)
    import numpy as _np
    import scipy.stats as _stats
    from scipy.ndimage   import label as _nd_label
    from skimage.measure import regionprops as _regionprops

    # Unpack args
    filename        = args['filename']
    target_label    = args['target_label']
    flat_mask       = args['flat_mask']          # bool (h*w,)
    h               = args['h']
    w               = args['w']
    n_frames        = args['n_frames']
    fast            = args['fast']
    global_mean     = args['global_mean']        # float32 (T,)
    global_std      = args.get('global_std')
    global_median   = args.get('global_median')
    global_mad      = args.get('global_mad')
    bg_mean         = args.get('bg_mean')
    bg_std          = args.get('bg_std')
    bg_median       = args.get('bg_median')
    bg_mad          = args.get('bg_mad')
    global_edges    = args.get('global_edges')
    num_bins        = args.get('num_bins', 512)
    eps             = args['eps']
    stim_windows_by_mask = args['stim_windows_by_mask']
    dmd_masks       = args['dmd_masks']          # list of int arrays
    flat_labels     = args['flat_labels']        # int (h*w,)
    segment_frame_bool = args.get('segment_frame_bool', {})
    mask_bg_mean    = args.get('mask_bg_mean')   # float32 (n_masks, T)
    mask_bg_std     = args.get('mask_bg_std')
    mask_bg_median  = args.get('mask_bg_median')
    mask_bg_mad     = args.get('mask_bg_mad')

    # -- Read blob pixels via mmap ---------------------------------------------
    row_indices = _np.where(flat_mask)[0].astype(_np.int64)
    n_pixels    = len(row_indices)
    mm          = _np.memmap(str(filename), dtype=_np.uint16, mode='r',
                             offset=0, shape=(h * w, n_frames), order='F')
    blob_pixels_u16 = _np.ascontiguousarray(mm[row_indices, :], dtype=_np.uint16)
    del mm
    blob_pixels = blob_pixels_u16.astype(_np.float32)

    # -- Centroid --------------------------------------------------------------
    logical_mask2d = flat_mask.reshape(h, w)
    blob_rows, blob_cols = _np.where(logical_mask2d)
    br           = blob_rows.astype(_np.float32)[:, _np.newaxis]
    bc           = blob_cols.astype(_np.float32)[:, _np.newaxis]
    total_weight = blob_pixels.sum(axis=0) + eps

    if fast:
        w_sum        = total_weight.sum()
        centroid_row = float((br * blob_pixels).sum() / w_sum)
        centroid_col = float((bc * blob_pixels).sum() / w_sum)
    else:
        centroid_row   = (br * blob_pixels).sum(axis=0) / total_weight
        centroid_col   = (bc * blob_pixels).sum(axis=0) / total_weight
        centroid_drift = _np.sqrt(
            _np.diff(centroid_row) ** 2 + _np.diff(centroid_col) ** 2)

    # -- Shape -----------------------------------------------------------------
    rps = _regionprops(logical_mask2d.astype(_np.int32))
    if rps:
        rp   = rps[0]
        area = rp.area
        if not fast:
            perimeter    = rp.perimeter
            eccentricity = rp.eccentricity
            solidity     = rp.solidity
            convex_area  = rp.convex_area
            orientation  = float(_np.degrees(rp.orientation))
            major_axis   = rp.major_axis_length
            minor_axis   = rp.minor_axis_length
            bb           = rp.bbox
            bounding_box = [bb[1], bb[0], bb[3] - bb[1], bb[2] - bb[0]]
    else:
        area = n_pixels
        if not fast:
            perimeter = eccentricity = solidity = convex_area = 0
            orientation = major_axis = minor_axis = 0
            bounding_box = [0, 0, 0, 0]

    if not fast:
        circularity = ((4.0 * _np.pi * area) / (rps[0].perimeter ** 2 + eps)
                       if rps else 0.0)

    # -- Stimulation binary + trials -------------------------------------------
    stim_binary = _np.zeros(n_frames, dtype=bool)
    # Per-illuminator (T,) power trace for this blob. One (T,) float32 array
    # per power key encountered in any window the blob participates in.
    # Powers are gated by mask membership (blob must be in the active stim
    # mask, or it's a baseline mask-0 window).
    power_traces = {}
    trials      = {} if fast else []

    def _accumulate_powers(win, on_f, off_f, n_win):
        """Write each per-frame power array from win into power_traces[on:off]."""
        for ks, vs in win.items():
            if 'power' not in ks.lower():
                continue
            if ks not in power_traces:
                power_traces[ks] = _np.zeros(n_frames, dtype=_np.float32)
            arr = _np.asarray(vs)
            if arr.ndim == 0:
                power_traces[ks][on_f - 1 : off_f] = float(vs)
            elif arr.size == n_win:
                power_traces[ks][on_f - 1 : off_f] = arr.astype(_np.float32)
            # else: silently skip mismatched lengths

    for i_m, mask_pixels in enumerate(dmd_masks):
        mp       = _np.asarray(mask_pixels, dtype=int)
        mask_num = i_m + 1
        if not _np.any(flat_labels[mp] == target_label):
            continue
        for i_r, win in enumerate(stim_windows_by_mask.get(mask_num, [])):
            on_f, off_f = win['on'], win['off']
            n_win = off_f - on_f + 1
            # stim_binary == "this blob is actively being stimmed by blue light".
            # Gate on BluePower > 0 if available; else fall back to the whole
            # protocol window so behavior on power-less files is unchanged.
            bp = win.get('BluePower', None)
            if bp is None:
                stim_binary[on_f - 1 : off_f] = True
            elif _np.ndim(bp) == 0:
                if float(bp) > 0:
                    stim_binary[on_f - 1 : off_f] = True
            else:
                bp_arr = _np.asarray(bp)
                if bp_arr.size == n_win:
                    stim_binary[on_f - 1 : off_f] = bp_arr > 0
                else:
                    stim_binary[on_f - 1 : off_f] = True  # length mismatch
            _accumulate_powers(win, on_f, off_f, n_win)
            if fast:
                trial_name = (f"{win['segmentLabel']}"
                              f"_mask{mask_num}_rep{i_r + 1}")
                trials[trial_name] = dict(
                    maskID      = mask_num,
                    stimWindows = _np.array([[on_f, off_f]], dtype=_np.int32),
                )
            else:
                trials.append(dict(
                    maskID       = mask_num,
                    repID        = i_r + 1,
                    segmentIdx   = win['segmentIdx'],
                    segmentLabel = win['segmentLabel'],
                    protocolName = win['protocolName'],
                    protocolType = win['protocolType'],
                    stimWindows  = _np.column_stack(
                                       [_np.array([on_f]), _np.array([off_f])]),
                    maskBgMean   = mask_bg_mean[i_m],
                    maskBgStd    = mask_bg_std[i_m],
                    maskBgMedian = mask_bg_median[i_m],
                    maskBgMAD    = mask_bg_mad[i_m],
                ))

    if not fast:
        for i_r, win in enumerate(stim_windows_by_mask.get(0, [])):
            on_f, off_f = win['on'], win['off']
            n_win = off_f - on_f + 1
            _accumulate_powers(win, on_f, off_f, n_win)
            trials.append(dict(
                maskID       = 0,
                repID        = i_r + 1,
                segmentIdx   = win['segmentIdx'],
                segmentLabel = win['segmentLabel'],
                protocolName = win['protocolName'],
                protocolType = win['protocolType'],
                stimWindows  = _np.column_stack(
                                   [_np.array([on_f]), _np.array([off_f])]),
                maskBgMean   = bg_mean,
                maskBgStd    = bg_std,
                maskBgMedian = bg_median,
                maskBgMAD    = bg_mad,
            ))

    # -- Blob statistics -------------------------------------------------------
    if fast:
        mean_trace      = blob_pixels.mean(axis=0)
        std_trace       = blob_pixels.std(axis=0)
        snr_trace       = mean_trace / (std_trace + eps)
        corrected_trace = mean_trace - global_mean
        # Pearson corr with global mean
        pm  = mean_trace - mean_trace.mean()
        gm  = global_mean - global_mean.mean()
        den = (_np.linalg.norm(pm) * _np.linalg.norm(gm)
               + _np.finfo(_np.float64).eps)
        global_corr = float(_np.dot(pm.astype(_np.float64),
                                    gm.astype(_np.float64)) / den)

        record = dict(
            label          = int(target_label),
            numPixels      = n_pixels,
            area           = int(area),
            meanTrace      = mean_trace,
            stdTrace       = std_trace,
            snrTrace       = snr_trace,
            correctedTrace = corrected_trace,
            globalCorr     = global_corr,
            snrMean        = float(snr_trace.mean()),
            centroidRow    = centroid_row,
            centroidCol    = centroid_col,
            stimBinary     = stim_binary,
            powerTraces    = power_traces,
            trials         = trials,
        )
    else:
        # -- Full mode stats ---------------------------------------------------
        mean_trace   = blob_pixels.mean(axis=0)
        median_trace = _np.median(blob_pixels, axis=0)
        std_trace    = blob_pixels.std(axis=0)
        min_trace    = blob_pixels.min(axis=0)
        max_trace    = blob_pixels.max(axis=0)
        iqr_trace    = _stats.iqr(blob_pixels, axis=0)
        snr_trace    = mean_trace / (std_trace + eps)
        cv_trace     = std_trace  / (mean_trace + eps)

        # MAD
        med_pix      = _np.median(blob_pixels, axis=0, keepdims=True)
        mad_trace    = _np.median(_np.abs(blob_pixels - med_pix), axis=0)

        corrected_trace = mean_trace - global_mean
        ifd             = _np.abs(_np.diff(mean_trace))

        pm  = mean_trace - mean_trace.mean()
        gm  = global_mean - global_mean.mean()
        den = (_np.linalg.norm(pm) * _np.linalg.norm(gm)
               + _np.finfo(_np.float64).eps)
        global_corr = float(_np.dot(pm.astype(_np.float64),
                                    gm.astype(_np.float64)) / den)

        # Z-scores / p-values
        se_gms = global_std  / _np.sqrt(n_pixels)
        z_gms  = (mean_trace   - global_mean)   / (se_gms + eps)
        p_gms  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_gms)))

        se_gmm = (1.4826 * global_mad) / _np.sqrt(n_pixels)
        z_gmm  = (median_trace - global_median) / (se_gmm + eps)
        p_gmm  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_gmm)))

        se_bms = bg_std  / _np.sqrt(n_pixels)
        z_bms  = (mean_trace   - bg_mean)   / (se_bms + eps)
        p_bms  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_bms)))

        se_bmm = (1.4826 * bg_mad) / _np.sqrt(n_pixels)
        z_bmm  = (median_trace - bg_median) / (se_bmm + eps)
        p_bmm  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_bmm)))

        # Histogram (uint16 fast path - no flat_idx allocation)
        bw_int      = int(round((global_edges[-1] - global_edges[0]) / num_bins))
        hist_counts = _acc_hist_blob(blob_pixels_u16, num_bins, bw_int)

        # Pixel-level stats
        pixel_means      = blob_pixels.mean(axis=1)
        pixel_stds       = blob_pixels.std(axis=1)
        pixel_cv         = pixel_stds / (pixel_means + eps)

        # Pixel-trace correlation
        if blob_pixels.shape[0] == 1:
            pixel_trace_corr = _np.array([1.0])
        else:
            pix_c    = blob_pixels.astype(_np.float64) - blob_pixels.mean(axis=1, keepdims=True)
            trace_c  = mean_trace.astype(_np.float64)  - mean_trace.mean()
            numer    = pix_c @ trace_c
            denom    = (_np.linalg.norm(pix_c, axis=1) *
                        _np.linalg.norm(trace_c) + _np.finfo(_np.float64).eps)
            pixel_trace_corr = numer / denom

        pixel_corr_mean  = float(pixel_trace_corr.mean())
        n_pv             = len(pixel_means)
        sk               = float(_stats.skew(pixel_means.astype(_np.float64)))
        ku               = float(_stats.kurtosis(pixel_means.astype(_np.float64),
                                                  fisher=False))
        denom_bc         = (ku + 3.0 * (n_pv - 1)**2
                               / ((n_pv - 2) * (n_pv - 3) + 1e-10) + 1e-10)
        bimodality_coeff = (sk**2 + 1.0) / denom_bc

        # Per-segment stats
        segment_stats = {}
        for seg_lbl, sf in segment_frame_bool.items():
            if sf.sum() == 0:
                continue
            seg_pix   = blob_pixels[:, sf]
            seg_u16   = blob_pixels_u16[:, sf]
            seg_stats = _segment_blob_stats(
                seg_pix, seg_u16,
                global_mean[sf], global_std[sf],
                global_median[sf], global_mad[sf],
                bg_mean[sf], bg_std[sf], bg_median[sf], bg_mad[sf],
                num_bins, bw_int, eps)
            segment_stats[seg_lbl] = seg_stats

        qc = dict(
            numPixels        = n_pixels,
            circularity      = float(circularity),
            bimodality       = float(bimodality_coeff),
            globalCorr       = float(global_corr),
            pixelCorrMean    = float(pixel_corr_mean),
            snrMean          = float(snr_trace.mean()),
            centroidDriftMax = (float(centroid_drift.max())
                                if len(centroid_drift) else 0.0),
        )

        record = dict(
            label                   = int(target_label),
            numPixels               = n_pixels,
            meanTrace               = mean_trace,
            medianTrace             = median_trace,
            stdTrace                = std_trace,
            madTrace                = mad_trace,
            minTrace                = min_trace,
            maxTrace                = max_trace,
            iqrTrace                = iqr_trace,
            snrTrace                = snr_trace,
            cvTrace                 = cv_trace,
            globalCorr              = global_corr,
            correctedTrace          = corrected_trace,
            interFrameDiff          = ifd,
            interFrameDiffNorm      = ifd / (mean_trace[:-1] + eps),
            zscoreVsGlobalMeanStd   = z_gms,
            pValVsGlobalMeanStd     = p_gms,
            zscoreVsGlobalMedianMAD = z_gmm,
            pValVsGlobalMedianMAD   = p_gmm,
            zscoreVsBgMeanStd       = z_bms,
            pValVsBgMeanStd         = p_bms,
            zscoreVsBgMedianMAD     = z_bmm,
            pValVsBgMedianMAD       = p_bmm,
            histCounts              = hist_counts,
            segmentStats            = segment_stats,
            centroidRow             = centroid_row,
            centroidCol             = centroid_col,
            centroidDrift           = centroid_drift,
            area                    = int(area),
            perimeter               = float(perimeter),
            eccentricity            = float(eccentricity),
            solidity                = float(solidity),
            convexArea              = int(convex_area),
            orientation             = orientation,
            majorAxis               = float(major_axis),
            minorAxis               = float(minor_axis),
            boundingBox             = bounding_box,
            circularity             = float(circularity),
            pixelMeans              = pixel_means,
            pixelStds               = pixel_stds,
            pixelCV                 = pixel_cv,
            pixelTraceCorr          = pixel_trace_corr,
            pixelCorrMean           = pixel_corr_mean,
            bimodalityCoeff         = float(bimodality_coeff),
            qc                      = qc,
            stimBinary              = stim_binary,
            powerTraces             = power_traces,
            trials                  = trials,
        )

    return int(target_label), record


def _acc_hist_blob(data, num_bins, bin_width):
    """
    2-D histogram for a single blob's uint16 pixels (n_pix, T).
    Returns uint32 (num_bins, T).  Wrapper around the compiled numba kernel.
    """
    return _hist2d_u16_numba(np.ascontiguousarray(data, dtype=np.uint16),
                             num_bins, bin_width)


def _segment_blob_stats(seg_pix, seg_u16,
                        g_mean, g_std, g_median, g_mad,
                        b_mean, b_std, b_median, b_mad,
                        num_bins, bw_int, eps):
    """Compute the same stat dict as _compute_blob_stats for a frame subset."""
    import numpy as _np
    import scipy.stats as _stats
    n_pixels     = seg_pix.shape[0]
    mean_trace   = seg_pix.mean(axis=0)
    median_trace = _np.median(seg_pix, axis=0)
    std_trace    = seg_pix.std(axis=0)
    min_trace    = seg_pix.min(axis=0)
    max_trace    = seg_pix.max(axis=0)
    iqr_trace    = _stats.iqr(seg_pix, axis=0)
    snr_trace    = mean_trace / (std_trace + eps)
    cv_trace     = std_trace  / (mean_trace + eps)
    med_pix      = _np.median(seg_pix, axis=0, keepdims=True)
    mad_trace    = _np.median(_np.abs(seg_pix - med_pix), axis=0)
    corrected    = mean_trace - g_mean
    ifd          = _np.abs(_np.diff(mean_trace))

    pm  = mean_trace - mean_trace.mean()
    gm  = g_mean - g_mean.mean()
    den = (_np.linalg.norm(pm) * _np.linalg.norm(gm) + _np.finfo(_np.float64).eps)
    global_corr = float(_np.dot(pm.astype(_np.float64), gm.astype(_np.float64)) / den)

    se_gms = g_std  / _np.sqrt(n_pixels)
    z_gms  = (mean_trace   - g_mean)   / (se_gms + eps)
    p_gms  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_gms)))

    se_gmm = (1.4826 * g_mad) / _np.sqrt(n_pixels)
    z_gmm  = (median_trace - g_median) / (se_gmm + eps)
    p_gmm  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_gmm)))

    se_bms = b_std  / _np.sqrt(n_pixels)
    z_bms  = (mean_trace   - b_mean)   / (se_bms + eps)
    p_bms  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_bms)))

    se_bmm = (1.4826 * b_mad) / _np.sqrt(n_pixels)
    z_bmm  = (median_trace - b_median) / (se_bmm + eps)
    p_bmm  = 2.0 * (1.0 - _stats.norm.cdf(_np.abs(z_bmm)))

    hist_counts = _hist2d_u16_numba(_np.ascontiguousarray(seg_u16), num_bins, bw_int)

    return dict(
        meanTrace               = mean_trace,
        medianTrace             = median_trace,
        stdTrace                = std_trace,
        madTrace                = mad_trace,
        minTrace                = min_trace,
        maxTrace                = max_trace,
        iqrTrace                = iqr_trace,
        snrTrace                = snr_trace,
        cvTrace                 = cv_trace,
        globalCorr              = global_corr,
        correctedTrace          = corrected,
        interFrameDiff          = ifd,
        interFrameDiffNorm      = ifd / (mean_trace[:-1] + eps),
        zscoreVsGlobalMeanStd   = z_gms,
        pValVsGlobalMeanStd     = p_gms,
        zscoreVsGlobalMedianMAD = z_gmm,
        pValVsGlobalMedianMAD   = p_gmm,
        zscoreVsBgMeanStd       = z_bms,
        pValVsBgMeanStd         = p_bms,
        zscoreVsBgMedianMAD     = z_bmm,
        pValVsBgMedianMAD       = p_bmm,
        histCounts              = hist_counts,
    )


# =============================================================================
# Fast mode field specification
#
# FAST_FIELDS documents exactly what is written per blob in fast mode.
# All other fields from full mode are skipped to minimize compute time.
#
# HDF5 structure produced in fast mode:
#
#   data_mat/
#     metadata/
#       numFramesTotal    int    -- total number of frames in the movie
#       h                 int    -- frame height in pixels
#       w                 int    -- frame width in pixels
#     masks/
#       labeledBlobs      int32 (h, w)  -- connected-component label image;
#                                          0 = background, N = blob N
#     blobData/
#       <label>/                         -- one group per blob (label = int)
#         label           int    -- connected-component label
#         numPixels       int    -- number of pixels in blob
#         area            int    -- blob area in pixels (same as numPixels
#                                   for connected blobs; from regionprops)
#         meanTrace       float32 (T,) -- mean pixel intensity across blob
#         stdTrace        float32 (T,) -- std of pixel intensities across blob
#         snrTrace        float32 (T,) -- meanTrace / (stdTrace + eps)
#         correctedTrace  float32 (T,) -- meanTrace minus global_mean
#         globalCorr      float  -- Pearson corr of meanTrace with global_mean
#         snrMean         float  -- mean of snrTrace over all frames
#         centroidRow     float  -- intensity-weighted mean centroid row
#         centroidCol     float  -- intensity-weighted mean centroid col
#         stimBinary      bool (T,) -- True for frames when any stim mask
#                                      overlaps this blob
#         trials/
#           <trial_name>/              -- key: "{segmentLabel}_mask{maskID}_rep{repID}"
#             maskID      int    -- DMD mask index (0 = baseline/no mask)
#             stimWindows int (1, 2) -- [[on_frame, off_frame]], 1-based
#
# Fields present in full mode but OMITTED in fast mode:
#   medianTrace, madTrace, minTrace, maxTrace, iqrTrace, cvTrace,
#   interFrameDiff, interFrameDiffNorm,
#   zscoreVsGlobalMeanStd, pValVsGlobalMeanStd,
#   zscoreVsGlobalMedianMAD, pValVsGlobalMedianMAD,
#   zscoreVsBgMeanStd, pValVsBgMeanStd,
#   zscoreVsBgMedianMAD, pValVsBgMedianMAD,
#   histCounts (per-blob), segmentStats, centroidDrift,
#   perimeter, eccentricity, solidity, convexArea, orientation,
#   majorAxis, minorAxis, boundingBox, circularity,
#   pixelMeans, pixelStds, pixelCV, pixelTraceCorr, pixelCorrMean,
#   bimodalityCoeff, qc,
#   trials fields: repID, segmentIdx, segmentLabel, protocolName,
#                  protocolType, maskBgMean, maskBgStd, maskBgMedian, maskBgMAD
#
# Global/mask fields omitted in fast mode:
#   globalStats, backgroundStats, maskBackgrounds, segmentStats (global),
#   masks/stimPixelMask, masks/backgroundMask, metadata/numBins,
#   metadata/globalEdges
# =============================================================================

FAST_FIELDS = {
    "metadata": {
        "numFramesTotal": "int   -- total number of frames in movie",
        "h":              "int   -- frame height in pixels",
        "w":              "int   -- frame width in pixels",
    },
    "masks": {
        "labeledBlobs":   "int32 (h, w) -- connected-component label image",
    },
    "blobData": {
        "label":          "int   -- connected-component label",
        "numPixels":      "int   -- number of pixels in blob",
        "area":           "int   -- blob area in pixels (from regionprops)",
        "meanTrace":      "float32 (T,) -- mean pixel intensity across blob",
        "stdTrace":       "float32 (T,) -- std of pixel intensities across blob",
        "snrTrace":       "float32 (T,) -- meanTrace / (stdTrace + eps)",
        "correctedTrace": "float32 (T,) -- meanTrace minus global_mean",
        "globalCorr":     "float -- Pearson corr of meanTrace with global_mean",
        "snrMean":        "float -- mean of snrTrace over all frames",
        "centroidRow":    "float -- intensity-weighted mean centroid row",
        "centroidCol":    "float -- intensity-weighted mean centroid col",
        "stimBinary":     "bool  (T,) -- True for stim frames overlapping blob",
        "trials": {
            "<segmentLabel>_mask<maskID>_rep<repID>": {
                "maskID":      "int       -- DMD mask index (0 = baseline)",
                "stimWindows": "int (1,2) -- [[on_frame, off_frame]], 1-based",
            }
        },
    },
}


# =============================================================================
# Statistics helpers
# =============================================================================

from numba import njit, prange

@njit(parallel=True, cache=True)
def _median_axis0(x):
    """
    Numba-parallel median over axis=0 for a 2-D float32 array (n, T).
    Returns a 1-D float32 array of length T.
    """
    n, T  = x.shape
    out   = np.empty(T, dtype=np.float32)
    mid   = n // 2
    for t in prange(T):
        col = x[:, t].copy()
        col.sort()
        if n % 2 == 1:
            out[t] = col[mid]
        else:
            out[t] = 0.5 * (col[mid - 1] + col[mid])
    return out


@njit(parallel=True, cache=True)
def _mad_axis0(x, med):
    """
    Numba-parallel Median Absolute Deviation over axis=0.
    med should be the output of _median_axis0(x) -- shape (T,).
    Returns a 1-D float32 array of length T.
    """
    n, T  = x.shape
    out   = np.empty(T, dtype=np.float32)
    mid   = n // 2
    for t in prange(T):
        col = np.empty(n, dtype=np.float32)
        for i in range(n):
            col[i] = abs(x[i, t] - med[t])
        col.sort()
        if n % 2 == 1:
            out[t] = col[mid]
        else:
            out[t] = 0.5 * (col[mid - 1] + col[mid])
    return out


def _mad(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Median Absolute Deviation -- thin wrapper kept for non-sampled callers."""
    if axis == 0 and x.ndim == 2:
        med = _median_axis0(np.ascontiguousarray(x, dtype=np.float32))
        return _mad_axis0(np.ascontiguousarray(x, dtype=np.float32), med)
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis)


def _warmup_numba() -> None:
    """Force JIT compilation of float32 numba kernels at import time."""
    _x = np.zeros((4, 8), dtype=np.float32)
    _m = _median_axis0(_x)
    _mad_axis0(_x, _m)


_warmup_numba()


def _bimodality_coeff(values: np.ndarray) -> float:
    """
    Sarle's bimodality coefficient: (skewness^2 + 1) / kurtosis_corrected.
    Uses fisher=False to match MATLAB's Pearson kurtosis convention.
    """
    n     = len(values)
    sk    = float(stats.skew(values))
    ku    = float(stats.kurtosis(values, fisher=False))
    denom = ku + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3) + 1e-10)
    return (sk ** 2 + 1.0) / (denom + 1e-10)


def _parse_stim_protocol(protocol) -> dict:
    """
    Derive per-mask stimulus on/off frame windows from the protocol structure.

    protocol may be a single dict or a list of dicts (one per recording segment).
    Within each segment stepFrameIndexes is LOCAL and 1-based; this function
    converts to GLOBAL 1-based numbers by accumulating segment lengths in order.

    Structure detection (no reliance on protocolType string):
      controlSignals shapes:
        - dict           -> single step (Spontaneous, etc.)
        - [[step, ...]]  -> list-of-lists; unwrap one level
        - [step, ...]    -> flat list of step dicts

      stepFrameIndexes format (inferred from array length vs step count):
        - len == 2*N     -> PAIRED: [on0, off0, on1, off1, ...]
        - len == N+1     -> BOUNDARY: [start0, start1, ..., end_excl]

    Step-to-mask mapping:
      - StepName contains "Mask Number N" -> mask_num = N
      - No mask number in name            -> mask_num = 0 (baseline)

    Window entries are dicts with keys:
        on, off, segmentIdx, segmentLabel, protocolName, protocolType,
        plus every key in the step dict whose name contains 'power'
        (case-insensitive), e.g. BluePower, RedPower. Values are coerced to
        float when possible, otherwise passed through unchanged.

    Returns dict mapping mask_number -> list of window dicts.
    Key 0 collects baseline/rest steps. Frame numbers are 1-based and global.
    """
    import re

    if not isinstance(protocol, list):
        protocol = [protocol]

    stim_windows  = {}
    global_offset = 0
    type_counts   = {}

    for seg_idx, entry in enumerate(protocol):
        cs         = entry['controlSignals']
        frame_idx  = np.asarray(entry['stepFrameIndexes'], dtype=int)
        proto_name = entry.get('protocolName', f'segment_{seg_idx}')
        proto_type = entry.get('protocolType', '')

        type_key              = proto_type.lower() if proto_type else 'unknown'
        type_counts[type_key] = type_counts.get(type_key, 0) + 1
        seg_label             = f"{type_key}{type_counts[type_key]}"

        if isinstance(cs, dict):
            steps = [cs]
        elif isinstance(cs, list) and len(cs) > 0 and isinstance(cs[0], list):
            steps = cs[0]
        else:
            steps = cs

        n_steps = len(steps)

        if n_steps > 0 and len(frame_idx) == 2 * n_steps:
            def _get_window(i):
                return int(frame_idx[2 * i]), int(frame_idx[2 * i + 1])
        elif n_steps > 0 and len(frame_idx) == n_steps + 1:
            def _get_window(i):
                return int(frame_idx[i]), int(frame_idx[i + 1]) - 1
        else:
            import warnings
            warnings.warn(
                f"_parse_stim_protocol: segment '{proto_name}' (seg {seg_idx}) has "
                f"{len(frame_idx)} frame indices for {n_steps} steps - expected "
                f"{2 * n_steps} (paired) or {n_steps + 1} (boundary). "
                f"Treating the entire segment as a single window.",
                RuntimeWarning, stacklevel=2,
            )
            def _get_window(i):
                return int(frame_idx[0]), int(frame_idx[-1])

        for i, step in enumerate(steps):
            name     = step.get('StepName', '') if isinstance(step, dict) else ''
            m        = re.search(r'[Mm]ask\s+[Nn]umber\s+(\d+)', name)
            mask_num = int(m.group(1)) if m else 0

            on_local, off_local = _get_window(i)
            n_step_frames = off_local - on_local + 1

            # Pick up every "power" key from the step (BluePower, RedPower, ...).
            # DAQ-rate arrays (e.g. 14512 samples for 808 frames) are
            # downsampled to frame rate by block-max so brief laser pulses are
            # preserved.
            power_kv = {}
            if isinstance(step, dict):
                for ks, vs in step.items():
                    if 'power' not in ks.lower():
                        continue
                    arr = np.asarray(vs)
                    if arr.ndim == 0:
                        try:
                            power_kv[ks] = float(vs)
                        except (TypeError, ValueError):
                            power_kv[ks] = vs
                    elif (arr.ndim == 1
                          and n_step_frames > 0
                          and arr.size != n_step_frames):
                        edges = np.linspace(
                            0, arr.size, n_step_frames + 1).astype(int)
                        ds = np.empty(n_step_frames, dtype=arr.dtype)
                        for k_b in range(n_step_frames):
                            seg = arr[edges[k_b]:edges[k_b + 1]]
                            ds[k_b] = seg.max() if seg.size else 0
                        power_kv[ks] = ds
                    else:
                        power_kv[ks] = arr  # already frame rate or unrecognized

            window = dict(
                on           = on_local  + global_offset,
                off          = off_local + global_offset,
                segmentIdx   = seg_idx,
                segmentLabel = seg_label,
                protocolName = proto_name,
                protocolType = proto_type,
                **power_kv,
            )
            stim_windows.setdefault(mask_num, []).append(window)

        global_offset += int(frame_idx[-1]) - int(frame_idx[0]) + 1

    return stim_windows


@njit(parallel=True, cache=True)
def _sum_ss_u16_numba(data):
    """
    Parallel sum and sum-of-squares over axis 0 for uint16 (n_pix, T).
    Returns (out_sum, out_ss), both float64 (T,).
    """
    n_pix, T = data.shape
    out_sum  = np.zeros(T, dtype=np.float64)
    out_ss   = np.zeros(T, dtype=np.float64)
    for t in prange(T):
        s = np.float64(0.0)
        q = np.float64(0.0)
        for p in range(n_pix):
            v  = np.float64(data[p, t])
            s += v
            q += v * v
        out_sum[t] = s
        out_ss[t]  = q
    return out_sum, out_ss


@njit(parallel=True, cache=True)
def _rowsel_stats_u16_numba(data, row_idx):
    """
    Parallel sum, sum-of-squares, min and max over a selected row subset of a
    uint16 (n_pix, T) array.
    """
    n_rows  = row_idx.shape[0]
    T       = data.shape[1]
    out_sum = np.zeros(T, dtype=np.float64)
    out_ss  = np.zeros(T, dtype=np.float64)
    out_min = np.empty(T, dtype=np.float32)
    out_max = np.empty(T, dtype=np.float32)
    for t in prange(T):
        s  = np.float64(0.0)
        q  = np.float64(0.0)
        mn = np.float64(65535.0)
        mx = np.float64(0.0)
        for i in range(n_rows):
            v  = np.float64(data[row_idx[i], t])
            s += v
            q += v * v
            if v < mn:
                mn = v
            if v > mx:
                mx = v
        out_sum[t] = s
        out_ss[t]  = q
        out_min[t] = mn
        out_max[t] = mx
    return out_sum, out_ss, out_min, out_max


@njit(parallel=True, cache=True)
def _hist2d_u16_numba(data, num_bins, bin_width):
    """
    Numba-parallel 2-D histogram for uint16 data.
    data      : uint16 (n_pix, T)
    bin_width : integer bin width (e.g. 128 for 512 bins over 0-65535)
    Returns   : uint32 (num_bins, T)
    """
    n_pix, T = data.shape
    out = np.zeros((num_bins, T), dtype=np.uint32)
    for t in prange(T):
        for p in range(n_pix):
            b = data[p, t] // bin_width
            if b >= num_bins:
                b = num_bins - 1
            out[b, t] += 1
    return out


def _warmup_numba_hist():
    """Force JIT compilation of uint16 numba kernels at import time."""
    _d   = np.zeros((4, 8), dtype=np.uint16)
    _idx = np.array([0, 1], dtype=np.int64)
    _hist2d_u16_numba(_d, 4, 128)
    _sum_ss_u16_numba(_d)
    _rowsel_stats_u16_numba(_d, _idx)

_warmup_numba_hist()


_HIST2D_BATCH_BYTES = 256 * 1024 * 1024


def _hist2d(data: np.ndarray, num_bins: int, edges: np.ndarray) -> np.ndarray:
    """
    Batched 2-D histogram: (n_pix, T) -> (num_bins, T).
    Uses numba fast path for uint16 with evenly-spaced bins.
    """
    n_pix, T    = data.shape
    bin_width   = (edges[-1] - edges[0]) / num_bins
    bw_int      = int(round(bin_width))

    if (data.dtype == np.uint16 and np.allclose(np.diff(edges), bin_width)):
        return _hist2d_u16_numba(np.ascontiguousarray(data), num_bins, bw_int)

    out              = np.zeros((num_bins, T), dtype=np.uint32)
    use_int_div      = (np.issubdtype(data.dtype, np.integer) and
                        np.allclose(np.diff(edges), bin_width))
    frames_per_batch = max(1, _HIST2D_BATCH_BYTES // (n_pix * 8))

    for t_start in range(0, T, frames_per_batch):
        t_end  = min(t_start + frames_per_batch, T)
        chunk  = data[:, t_start:t_end]
        n_t    = t_end - t_start

        if use_int_div:
            bin_idx = (chunk.astype(np.int32) // bw_int).clip(0, num_bins - 1)
        else:
            bin_idx = np.searchsorted(edges[1:], chunk.ravel(), side='left')
            bin_idx = bin_idx.clip(0, num_bins - 1).reshape(n_pix, n_t)

        frame_offset = (np.arange(n_t, dtype=np.int64) * num_bins)[np.newaxis, :]
        flat_idx     = (bin_idx.astype(np.int64) + frame_offset).ravel()
        counts       = np.bincount(flat_idx, minlength=num_bins * n_t)
        out[:, t_start:t_end] = counts.reshape(n_t, num_bins).T.astype(np.uint32)

    return out


def _corr_with_trace(pixels: np.ndarray, trace: np.ndarray) -> np.ndarray:
    """Correlate each row of pixels (n_pix, T) with a single trace (T,)."""
    if pixels.shape[0] == 1:
        return np.array([1.0])
    pix_c   = pixels.astype(np.float64) - pixels.mean(axis=1, keepdims=True)
    trace_c = trace.astype(np.float64)  - trace.mean()
    numer   = pix_c @ trace_c
    denom   = (np.linalg.norm(pix_c, axis=1) *
               np.linalg.norm(trace_c) + np.finfo(np.float64).eps)
    return numer / denom


# =============================================================================
# HDF5 I/O
# =============================================================================

# Minimum number of elements before compression is applied.
# Small arrays (scalars, short vectors) compress to nothing useful -
# skipping compression on them avoids per-dataset overhead entirely.
_H5_COMPRESS_MIN_ELEMS = 512

# LZF chunk size in bytes.  LZF works on independent blocks so the chunk
# shape controls the trade-off between random-access granularity and
# compression efficiency.  128 KB is a good default for sequential reads.
_H5_CHUNK_BYTES = 128 * 1024


def _h5_chunk_shape(shape, dtype):
    """
    Return a chunk shape where every dimension is >= 1 and the total chunk
    size is <= _H5_CHUNK_BYTES.

    Strategy: start with the full shape and halve the largest dimension
    repeatedly until the chunk fits in the budget.  This always terminates
    because each iteration at least halves the total size, and the loop
    exits as soon as every dimension is 1 (minimum possible chunk).
    The result is never larger than the array itself in any dimension.
    """
    itemsize = np.dtype(dtype).itemsize
    chunks   = list(shape)
    budget   = max(1, _H5_CHUNK_BYTES // itemsize)

    while True:
        total = 1
        for c in chunks:
            total *= c
        if total <= budget:
            break
        biggest = max(range(len(chunks)), key=lambda i: chunks[i])
        chunks[biggest] = max(1, chunks[biggest] // 2)
        if all(c == 1 for c in chunks):
            break

    return tuple(chunks)


def _write_to_h5(grp, name, val):
    """
    Recursively write data to HDF5 groups/datasets.

    Arrays with more than _H5_COMPRESS_MIN_ELEMS elements are written with
    LZF compression and explicit chunking.  LZF is built into h5py (no
    extra install) and is typically 3-5x faster than gzip at a similar or
    slightly lower compression ratio - a good trade-off when write speed
    matters more than maximum compression.

    Small arrays and scalars are written uncompressed; the per-dataset
    overhead of compression would cost more than it saves.
    """
    if val is None:
        return
    elif isinstance(val, dict):
        sub = grp.create_group(name)
        for k, v in val.items():
            _write_to_h5(sub, str(k), v)
    elif isinstance(val, (list, tuple)):
        sub = grp.create_group(name)
        for i, v in enumerate(val):
            _write_to_h5(sub, str(i), v)
    elif isinstance(val, np.ndarray):
        if val.size >= _H5_COMPRESS_MIN_ELEMS:
            chunks = _h5_chunk_shape(val.shape, val.dtype)
            grp.create_dataset(name, data=val,
                               compression='lzf',
                               chunks=chunks,
                               shuffle=True)   # shuffle improves lzf ratio on
                                               # float/int data at negligible cost
        else:
            grp.create_dataset(name, data=val)
    else:
        grp.create_dataset(name, data=val)


def save_as_hdf5(output_file, results_dict):
    """Saves the entire analysis dictionary to a standard HDF5 file."""
    with h5py.File(output_file, 'w',
                   rdcc_nbytes=8 * 1024 * 1024,   # 8 MB write cache
                   rdcc_nslots=10007) as f:
        for key, value in results_dict.items():
            _write_to_h5(f, key, value)


# =============================================================================
# Blob stats helpers
# =============================================================================

def _compute_blob_stats(blob_pix, global_mean, global_std, global_median, global_mad,
                        bg_mean, bg_std, bg_median, bg_mad,
                        global_edges, num_bins, eps):
    """
    Compute full trace-level statistics for a blob over a given set of frames.

    blob_pix : float32 array (n_pixels, T)
    Returns dict of named trace arrays and scalar statistics.
    """
    n_pixels     = blob_pix.shape[0]
    mean_trace   = blob_pix.mean(axis=0)
    median_trace = np.median(blob_pix, axis=0)
    std_trace    = blob_pix.std(axis=0)
    mad_trace    = _mad(blob_pix, axis=0)
    min_trace    = blob_pix.min(axis=0)
    max_trace    = blob_pix.max(axis=0)
    iqr_trace    = stats.iqr(blob_pix, axis=0)
    snr_trace    = mean_trace / (std_trace + eps)
    cv_trace     = std_trace  / (mean_trace + eps)

    global_corr     = float(_corr_with_trace(mean_trace[np.newaxis, :], global_mean)[0])
    corrected_trace = mean_trace - global_mean
    ifd             = np.abs(np.diff(mean_trace))

    se_gms = global_std / np.sqrt(n_pixels)
    z_gms  = (mean_trace   - global_mean)   / (se_gms + eps)
    p_gms  = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_gms)))

    se_gmm = (1.4826 * global_mad) / np.sqrt(n_pixels)
    z_gmm  = (median_trace - global_median) / (se_gmm + eps)
    p_gmm  = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_gmm)))

    se_bms = bg_std / np.sqrt(n_pixels)
    z_bms  = (mean_trace   - bg_mean)   / (se_bms + eps)
    p_bms  = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_bms)))

    se_bmm = (1.4826 * bg_mad) / np.sqrt(n_pixels)
    z_bmm  = (median_trace - bg_median) / (se_bmm + eps)
    p_bmm  = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_bmm)))

    hist_counts = _hist2d(np.ascontiguousarray(blob_pix), num_bins, global_edges)

    return dict(
        meanTrace               = mean_trace,
        medianTrace             = median_trace,
        stdTrace                = std_trace,
        madTrace                = mad_trace,
        minTrace                = min_trace,
        maxTrace                = max_trace,
        iqrTrace                = iqr_trace,
        snrTrace                = snr_trace,
        cvTrace                 = cv_trace,
        globalCorr              = global_corr,
        correctedTrace          = corrected_trace,
        interFrameDiff          = ifd,
        interFrameDiffNorm      = ifd / (mean_trace[:-1] + eps),
        zscoreVsGlobalMeanStd   = z_gms,
        pValVsGlobalMeanStd     = p_gms,
        zscoreVsGlobalMedianMAD = z_gmm,
        pValVsGlobalMedianMAD   = p_gmm,
        zscoreVsBgMeanStd       = z_bms,
        pValVsBgMeanStd         = p_bms,
        zscoreVsBgMedianMAD     = z_bmm,
        pValVsBgMedianMAD       = p_bmm,
        histCounts              = hist_counts,
    )


def _compute_blob_stats_fast(blob_pix, global_mean, eps):
    """
    Fast-mode blob statistics: only what is needed for FAST_FIELDS.

    Skips histograms, z-scores, p-values, median/MAD, IQR, inter-frame diff,
    and all background comparisons.

    blob_pix    : float32 array (n_pixels, T)
    global_mean : float32 array (T,) -- used for correctedTrace and globalCorr
    eps         : float

    Returns dict matching the trace fields in FAST_FIELDS.
    """
    mean_trace      = blob_pix.mean(axis=0)
    std_trace       = blob_pix.std(axis=0)
    snr_trace       = mean_trace / (std_trace + eps)
    corrected_trace = mean_trace - global_mean
    global_corr     = float(_corr_with_trace(mean_trace[np.newaxis, :], global_mean)[0])

    return dict(
        meanTrace       = mean_trace,
        stdTrace        = std_trace,
        snrTrace        = snr_trace,
        correctedTrace  = corrected_trace,
        globalCorr      = global_corr,
        snrMean         = float(snr_trace.mean()),
    )



# =============================================================================

# =============================================================================
# Multi-directory picker
# =============================================================================

def _pick_directories():
    """
    Pick one or more directories interactively:
      1. Folder picker pops up.
      2. After each pick, a Yes/No box asks whether to add another.
      3. Hitting Cancel in the folder picker (or No) ends selection.

    Returns the list of selected directories (may be empty).
    """
    root = Tk()
    root.withdraw()
    root.update()

    selected = []
    while True:
        title = (f"Select directory #{len(selected) + 1}"
                 + (" (Cancel to finish)" if selected else ""))
        d = filedialog.askdirectory(parent=root, title=title)
        if not d:
            break
        d = os.path.normpath(d)
        if d not in selected:
            selected.append(d)

        msg = ("Selected so far:\n  " + "\n  ".join(selected)
               + "\n\nAdd another directory?")
        if not messagebox.askyesno("Add another?", msg, parent=root):
            break

    root.destroy()
    return selected


# =============================================================================
# Main analysis  -  streaming pass + parallel blob loop
# =============================================================================

def analyze_blobs(top_dir="", fast=False, n_workers=None, chunk_frames=None,
                  regenerate=False):
    """
    Process all .qsm files found recursively under top_dir.

    Uses a single streaming pass (mmap, chunk_frames at a time) to compute
    all global/background/histogram statistics without holding the full movie
    in RAM, then dispatches each blob to a worker process that mmaps the file
    independently and reads only its own pixel rows.

    Parameters
    ----------
    top_dir      : Root directory, or a list/tuple of root directories.
                   Empty string / empty list opens a GUI folder picker that
                   accepts multiple directories (Cancel ends selection).
    fast         : If True, fast mode - mean trace + stim trials only.
    n_workers    : Worker processes for the blob loop.  None = os.cpu_count().
    chunk_frames : Frames per streaming chunk.  None = _CHUNK_FRAMES (1024).
                   Lower this for very large files on tight RAM.
    regenerate   : If True, reprocess .qsm files even when their .h5 already
                   exists (overwrites). Default False (skip already-processed).
    """
    global _CHUNK_FRAMES
    if chunk_frames is not None:
        _CHUNK_FRAMES = chunk_frames
    if n_workers is None:
        n_workers = _N_WORKERS or os.cpu_count()

    output_suffix = ".blobtraces.fast.h5" if fast else ".blobtraces.h5"
    mode_label    = "FAST" if fast else "FULL"
    print(f"Mode: {mode_label}  (output suffix: {output_suffix})")
    print(f"Workers: {n_workers}  |  Chunk frames: {_CHUNK_FRAMES}")
    if regenerate:
        print("Regenerate: ON  (existing outputs will be overwritten)")

    # -- Directory selection ---------------------------------------------------
    # Normalize top_dir to a list of directories.
    if isinstance(top_dir, (list, tuple)):
        top_dirs = [d for d in top_dir if d]
    elif top_dir:
        top_dirs = [top_dir]
    else:
        top_dirs = []

    if not top_dirs:
        top_dirs = _pick_directories()
        if not top_dirs:
            raise ValueError("No directory selected.")
        print(f"Selected {len(top_dirs)} director"
              f"{'y' if len(top_dirs) == 1 else 'ies'} via picker.")

    if not top_dirs:
        raise ValueError("No directory selected.")

    # De-duplicate while preserving order, then collect .qsm files from each
    seen = set()
    unique_dirs = []
    for d in top_dirs:
        nd = os.path.normpath(d)
        if nd not in seen:
            seen.add(nd)
            unique_dirs.append(nd)
    top_dirs = unique_dirs
    print(f"Searching {len(top_dirs)} director{'y' if len(top_dirs) == 1 else 'ies'}:")
    for d in top_dirs:
        print(f"  {d}")

    qsm_files = []
    for d in top_dirs:
        qsm_files.extend(
            glob.glob(os.path.join(d, "**", "*.qsm"), recursive=True))
    # De-dup files (in case two roots overlap) and sort
    qsm_files = sorted(set(qsm_files))
    if not qsm_files:
        raise FileNotFoundError(
            f"No .qsm files found under: {', '.join(top_dirs)}")
    print(f"Found {len(qsm_files)} .qsm file(s).")

    num_bins     = 512
    bin_width    = 65535 // num_bins   # uniform uint16 bins, int division
    global_edges = np.linspace(0, 65535, num_bins + 1)
    eps          = np.finfo(np.float32).eps
    N_SAMP       = 1_000   # rows sampled for median/MAD

    local_scratch = os.path.join(tempfile.gettempdir(), "qsm_scratch")
    os.makedirs(local_scratch, exist_ok=True)
    print(f"Local scratch: {local_scratch}")

    BATCH_SIZE = 5

    if regenerate:
        pending = [f for f in qsm_files if "-1g." not in os.path.basename(f)]
        skipped = len(qsm_files) - len(pending)
        if skipped:
            print(f"Skipping {skipped} 1g file(s).")
        print(f"Regenerate mode: reprocessing {len(pending)} file(s).")
    else:
        pending = [
            f for f in qsm_files
            if not os.path.isfile(f + output_suffix)
            and "-1g." not in os.path.basename(f)
        ]
        if len(pending) < len(qsm_files):
            print(f"Skipping {len(qsm_files) - len(pending)} "
                  f"already-processed or 1g file(s).")
        if not pending:
            print("All files already processed.")
            return

    batches    = [pending[i:i + BATCH_SIZE]
                  for i in range(0, len(pending), BATCH_SIZE)]
    total_done = 0

    for batch_idx, batch in enumerate(batches):
        print(f"\n-- Batch {batch_idx + 1}/{len(batches)}"
              f" ({len(batch)} file(s)) ----------------------")

        # -- 1. Copy batch to local scratch ------------------------------------
        print("  Copying to local scratch...")
        local_inputs = {}
        for net_path in batch:
            bname      = os.path.basename(net_path)
            local_path = os.path.join(local_scratch, bname)
            if os.path.isfile(local_path):
                print(f"    [cached] {bname}")
            else:
                print(f"    {bname}...")
                shutil.copy2(net_path, local_path)
            local_inputs[net_path] = local_path
        print("  All copied.")

        # -- 2. Process each file ----------------------------------------------
        local_outputs = {}
        file_bar = tqdm(enumerate(batch), total=len(batch),
                        desc="  Processing", unit="file", position=0)

        for f_idx, input_file in file_bar:
            base_name    = os.path.basename(input_file)
            local_input  = local_inputs[input_file]
            local_output = local_input + output_suffix
            local_outputs[input_file] = local_output

            file_bar.set_description(
                f"  [{total_done + f_idx + 1}/{len(pending)}]"
                f" {base_name[:40]}")

            tqdm.write(
                f"\n[{total_done + f_idx + 1}/{len(pending)}]"
                f" Loading: {base_name}")


            # -- Skip if output already exists (unless --regenerate) -----------
            net_h5 = input_file + output_suffix
            if not regenerate and (os.path.isfile(net_h5)
                                   or os.path.isfile(local_output)):
                tqdm.write(f"  [skip] Output already exists: {base_name}")
                continue
            if regenerate:
                # Remove stale outputs so the writer starts clean
                for stale in (net_h5, local_output):
                    if os.path.isfile(stale):
                        try:
                            os.remove(stale)
                        except OSError as e:
                            tqdm.write(f"  [warn] Could not remove {stale}: {e}")

            # -- Geometry only - no pixel data read yet ------------------------
            metadata, dtype, h, w, n_frames, _ = _qsm_geometry(local_input)
            if metadata == -1:
                print('bad file, skipping')
                continue
            else:
                tqdm.write(f"  Geometry: {h} x {w} x {n_frames} frames")
    
                experiment = metadata.get("experiment", {})
                if "dmdMasks" not in experiment:
                    tqdm.write(f"  [skip] No dmdMasks found: {base_name}")
                    continue
    
                protocol = metadata["protocol"]
                if not isinstance(protocol, list):
                    protocol = [protocol]
                if len(protocol) == 1 and isinstance(protocol[0], list):
                    protocol = protocol[0]
    
                dmd_masks = [np.asarray(m, dtype=int) - 1
                             for m in experiment["dmdMasks"]]
                num_masks = len(dmd_masks)
                stim_windows_by_mask = _parse_stim_protocol(protocol)
                tqdm.write(
                    f"  Parsed stim windows for "
                    f"{len(stim_windows_by_mask)} mask(s).")
    
                # Global (un-gated) per-frame power traces. Protocol steps are
                # non-overlapping in time, so iterating every window across every
                # mask key gives a complete per-frame signal per power key.
                # Use this for wide-field illuminators (e.g., RedPower imaging).
                global_power_traces = {}
                for _mn, _wins in stim_windows_by_mask.items():
                    for _w in _wins:
                        _on, _off = _w['on'], _w['off']
                        _n = _off - _on + 1
                        for _ks, _vs in _w.items():
                            if 'power' not in _ks.lower():
                                continue
                            if _ks not in global_power_traces:
                                global_power_traces[_ks] = np.zeros(
                                    n_frames, dtype=np.float32)
                            _arr = np.asarray(_vs)
                            if _arr.ndim == 0:
                                global_power_traces[_ks][_on - 1 : _off] = float(_vs)
                            elif _arr.size == _n:
                                global_power_traces[_ks][_on - 1 : _off] = (
                                    _arr.astype(np.float32))
    
                # -- Blob label image ----------------------------------------------
                n_pix        = h * w
                all_blobs_2d = np.zeros((h, w), dtype=bool)
                for mask_pixels in dmd_masks:
                    all_blobs_2d.flat[np.asarray(mask_pixels, dtype=int)] = True
                labeled_blobs, _ = nd_label(all_blobs_2d)
                flat_labels       = labeled_blobs.ravel()
                all_labels        = np.unique(flat_labels[flat_labels > 0])
                tqdm.write(
                    f"  Found {len(all_labels)} blobs"
                    f" across {num_masks} mask(s).")
    
                # -- Pixel masks ---------------------------------------------------
                stim_pixel_mask = np.zeros(n_pix, dtype=bool)
                for mask_pixels in dmd_masks:
                    stim_pixel_mask[np.asarray(mask_pixels, dtype=int)] = True
                background_mask  = ~stim_pixel_mask
                bg_indices       = np.where(background_mask)[0].astype(np.int64)
                dmd_mask_indices = [
                    np.where(stim_pixel_mask)[0].astype(np.int64)
                    for _ in dmd_masks
                ]
                # Per-mask indices (each mask may differ from the union)
                dmd_mask_indices = []
                for mask_pixels in dmd_masks:
                    mp = np.zeros(n_pix, dtype=bool)
                    mp[np.asarray(mask_pixels, dtype=int)] = True
                    dmd_mask_indices.append(np.where(mp)[0].astype(np.int64))
    
                # -- Streaming pass - fills all global/bg/hist accumulators --------
                n_samp_global = min(N_SAMP, n_pix)
                n_samp_bg     = min(N_SAMP, len(bg_indices))
    
                gs = _stream_global_stats(
                    local_input, h, w, n_frames, n_pix,
                    bg_indices, dmd_mask_indices,
                    num_bins, bin_width,
                    n_samp_global, n_samp_bg,
                    fast)
    
                global_mean = gs["global_mean"]
                global_std  = gs["global_std"]
    
                # Median / MAD from reservoir sample (already float32)
                samp_f32      = gs["samp_global_f32"]
                global_median = _median_axis0(samp_f32)
                global_mad    = _mad_axis0(samp_f32, global_median)
                tqdm.write("  Global statistics done.")
    
                if not fast:
                    bg_mean   = gs["bg_mean"]
                    bg_std    = gs["bg_std"]
                    bg_min    = gs["bg_min"]
                    bg_max    = gs["bg_max"]
                    samp_bg   = gs["samp_bg_f32"]
                    bg_median = _median_axis0(samp_bg)
                    bg_mad    = _mad_axis0(samp_bg, bg_median)
                    tqdm.write("  Background statistics done.")
    
                    global_hist_counts  = gs["global_hist"]
                    bg_hist_counts      = gs["bg_hist_counts"]
                    mask_bg_hist_counts = gs["mask_bg_hist"]
    
                    mask_bg_mean = gs["mask_bg_mean"]
                    mask_bg_std  = gs["mask_bg_std"]
    
                    # Per-mask median/MAD: reuse bg sample (matches original code)
                    mask_bg_median = np.tile(bg_median, (num_masks, 1))
                    mask_bg_mad    = np.tile(bg_mad,    (num_masks, 1))
                    tqdm.write("  Histograms and mask backgrounds done.")
    
                    # Per-segment frame masks
                    segment_frame_bool = {}
                    for _windows in stim_windows_by_mask.values():
                        for _w in _windows:
                            _lbl = _w["segmentLabel"]
                            if _lbl not in segment_frame_bool:
                                segment_frame_bool[_lbl] = np.zeros(
                                    n_frames, dtype=bool)
                            segment_frame_bool[_lbl][
                                _w["on"] - 1 : _w["off"]] = True
                else:
                    segment_frame_bool = {}
    
                # -- Build per-blob worker arg dicts -------------------------------
                common = dict(
                    filename             = local_input,
                    h                    = h,
                    w                    = w,
                    n_frames             = n_frames,
                    fast                 = fast,
                    global_mean          = global_mean,
                    eps                  = eps,
                    stim_windows_by_mask = stim_windows_by_mask,
                    dmd_masks            = dmd_masks,
                    flat_labels          = flat_labels,
                    qsm_dir              = _QSM_DIR,
                )
                if not fast:
                    common.update(dict(
                        global_std         = global_std,
                        global_median      = global_median,
                        global_mad         = global_mad,
                        bg_mean            = bg_mean,
                        bg_std             = bg_std,
                        bg_median          = bg_median,
                        bg_mad             = bg_mad,
                        global_edges       = global_edges,
                        num_bins           = num_bins,
                        segment_frame_bool = segment_frame_bool,
                        mask_bg_mean       = mask_bg_mean,
                        mask_bg_std        = mask_bg_std,
                        mask_bg_median     = mask_bg_median,
                        mask_bg_mad        = mask_bg_mad,
                    ))
    
                worker_args = []
                for target_label in all_labels:
                    a                = dict(common)
                    a["target_label"] = target_label
                    a["flat_mask"]    = (flat_labels == target_label)
                    worker_args.append(a)
    
                # -- Parallel blob loop --------------------------------------------
                tqdm.write(
                    f"  Processing {len(all_labels)} blobs"
                    f" ({n_workers} workers)...")
                blob_data = {}
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    futures = {
                        pool.submit(_process_blob_worker, a): a["target_label"]
                        for a in worker_args
                    }
                    for fut in tqdm(
                            as_completed(futures),
                            total=len(futures),
                            desc="    blobs", unit="blob",
                            position=1, leave=False):
                        lbl, record = fut.result()
                        blob_data[lbl] = record
    
                # -- Assemble final output dict ------------------------------------
                if fast:
                    final_output = {
                        "metadata": {
                            "h":                 h,
                            "w":                 w,
                            "numFramesTotal":    n_frames,
                            "globalPowerTraces": global_power_traces,
                        },
                        "masks": {
                            "labeledBlobs": labeled_blobs,
                        },
                        "blobData": blob_data,
                    }
                else:
                    final_output = {
                        "metadata": {
                            "h":                 h,
                            "w":                 w,
                            "numFramesTotal":    n_frames,
                            "numBins":           num_bins,
                            "globalEdges":       global_edges,
                            "globalPowerTraces": global_power_traces,
                        },
                        "masks": {
                            "labeledBlobs":   labeled_blobs,
                            "stimPixelMask":  stim_pixel_mask,
                            "backgroundMask": background_mask,
                        },
                        "globalStats": {
                            "mean":       global_mean,
                            "std":        global_std,
                            "median":     global_median,
                            "mad":        global_mad,
                            "histCounts": global_hist_counts,
                        },
                        "backgroundStats": {
                            "mean":       bg_mean,
                            "std":        bg_std,
                            "median":     bg_median,
                            "mad":        bg_mad,
                            "min":        bg_min,
                            "max":        bg_max,
                            "histCounts": bg_hist_counts,
                        },
                        "maskBackgrounds": {
                            "mean":       mask_bg_mean,
                            "std":        mask_bg_std,
                            "median":     mask_bg_median,
                            "mad":        mask_bg_mad,
                            "histCounts": mask_bg_hist_counts,
                        },
                        "segmentStats": {
                            lbl: {
                                "globalStats": {
                                    "mean":       global_mean[sf],
                                    "std":        global_std[sf],
                                    "median":     global_median[sf],
                                    "mad":        global_mad[sf],
                                    "histCounts": global_hist_counts[:, sf],
                                },
                                "backgroundStats": {
                                    "mean":       bg_mean[sf],
                                    "std":        bg_std[sf],
                                    "median":     bg_median[sf],
                                    "mad":        bg_mad[sf],
                                    "min":        bg_min[sf],
                                    "max":        bg_max[sf],
                                    "histCounts": bg_hist_counts[:, sf],
                                },
                                "maskBackgrounds": {
                                    "mean":       mask_bg_mean[:, sf],
                                    "std":        mask_bg_std[:, sf],
                                    "median":     mask_bg_median[:, sf],
                                    "mad":        mask_bg_mad[:, sf],
                                    "histCounts": mask_bg_hist_counts[:, sf, :],
                                },
                            }
                            for lbl, sf in segment_frame_bool.items()
                        },
                        "blobData": blob_data,
                    }
    
                tqdm.write(f"  Saving HDF5 (local): {local_output}")
                save_as_hdf5(local_output, final_output)
                tqdm.write(f"  Done: {base_name}")
                del blob_data, labeled_blobs

        # -- end file loop -----------------------------------------------------
        total_done += len(batch)

        # -- 3. Push outputs back to network -----------------------------------
        print("  Pushing outputs to network...")
        for net_path, loc_h5 in local_outputs.items():
            net_h5 = net_path + output_suffix
            bname  = os.path.basename(net_path)
            if os.path.isfile(loc_h5):
                print(f"    {bname}{output_suffix}...")
                shutil.copy2(loc_h5, net_h5)
            else:
                print(f"    [missing] {bname} - processing may have failed")
        print("  Push done.")

        # -- 4. Clean up local scratch for this batch --------------------------
        print("  Cleaning up local scratch...")
        for net_path in batch:
            for local_path in (local_inputs[net_path],
                               local_outputs.get(net_path, "")):
                if local_path and os.path.isfile(local_path):
                    os.remove(local_path)
        print("  Cleanup done.")

    print("\nAll files processed.")


def reindex_matlab_to_python(mp, h, w):
    """Convert MATLAB column-major flat indices to Python row-major flat indices."""
    col = mp % h
    row = mp // h
    return row * w + col


# =============================================================================

if __name__ == "__main__":
    # Required on Windows to prevent worker processes re-executing module body
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        description="Optogenetic blob trace analyzer")
    parser.add_argument(
        "top_dir", nargs="*", default=[],
        help=("One or more root directories to search for .qsm files. "
              "Omit to use a GUI picker (selects multiple directories; "
              "Cancel to finish)."))
    parser.add_argument(
        "--fast", action="store_true",
        help=("Fast mode: compute mean trace + stim trials only. "
              "Output: *.blobtraces.fast.h5"))
    parser.add_argument(
        "--workers", type=int, default=None,
        help=("Worker processes for parallel blob loop "
              "(default: os.cpu_count())"))
    parser.add_argument(
        "--chunk-frames", type=int, default=None,
        help=("Frames per streaming chunk (default: 1024). "
              "Lower this if RAM is tight on large files."))
    parser.add_argument(
        "--regenerate", "--force", action="store_true",
        help=("Reprocess .qsm files even if their .h5 output already exists "
              "(overwrites existing outputs)."))
    args = parser.parse_args()
    analyze_blobs(args.top_dir, fast=args.fast,
                  n_workers=args.workers,
                  chunk_frames=args.chunk_frames,
                  regenerate=args.regenerate)