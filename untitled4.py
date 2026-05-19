# -*- coding: utf-8 -*-
"""
Created on Wed May  6 13:40:37 2026

@author: dana.phillips
"""

import scipy.io   as sio
import h5py
import hdf5storage
import h5py
import numpy as np
import matplotlib.pyplot as plt

plt.close('all')
blobtrace_file = 'C:/Users/dana.phillips/source/movies/2026-05-02_17_51_02_177-FireflyOne-10g.qsm.blobtraces.h5'

def build_power_trace(trials, n_frames, power_key='BluePower'):
    out = np.zeros(n_frames, dtype=float)
    for trial_id in sorted(trials.keys(), key=int):
        t = trials[trial_id]
        if power_key not in t:
            continue
        p = np.asarray(t[power_key])
        for win in t['stimWindows']:
            start, end = int(win[0]), int(win[1])  # 1-based, inclusive
            n  = end - start + 1
            sl = slice(start - 1, end)
            if p.ndim == 0:
                out[sl] = float(p)
            elif p.size == n:
                out[sl] = p
            else:
                # Should not happen post-fix; safe fallback
                edges = np.linspace(0, p.size, n + 1).astype(int)
                out[sl] = [p[edges[i]:edges[i+1]].max() if edges[i+1] > edges[i] else 0
                           for i in range(n)]
    return out    

def unpack_group(group):
    """Recursively turn an h5py Group into a nested dict of numpy arrays / strings."""
    result = {}
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Dataset):
            data = item[()]
            # MATLAB strings are uint16 char codes
            mclass = item.attrs.get('MATLAB_class', b'').decode('utf-8', 'ignore')
            if mclass == 'char' and data.dtype == np.uint16:
                data = ''.join(chr(c) for c in data.flatten())
            elif mclass == 'logical':
                data = data.astype(bool)
            result[key] = data
        else:  # nested group
            result[key] = unpack_group(item)
    return result


with h5py.File(blobtrace_file, 'r') as f:
    blobData = unpack_group(f['blobData'])
    masks    = unpack_group(f['masks'])
    metadata = unpack_group(f['metadata'])

# Now you have three nested dicts in memory
print('blobData fields:', list(blobData.keys()))
print('masks fields:   ', list(masks.keys()))
print('metadata fields:', list(metadata.keys()))



keys = sorted(blobData.keys(), key=int)[:5]
keys = ['1', '2', '3']
for k in keys:
    
    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    
    ax1.plot(np.log10(blobData[k]['medianTrace']),     color='tab:red',  alpha=0.5)
    T = len(blobData[k]['medianTrace'])
#    ax2.plot(blobData[k]['correctedTrace'], color='tab:blue')
    
    # Overlay stim windows from all trials
    trials = blobData[k]['trials']
    gpt = metadata['globalPowerTraces']
    ptr = blobData[k]['powerTraces']
    ax2.plot(ptr['BluePower'].astype(float), color='blue')
    ax2.plot(ptr['RedPower'].astype(float), color='red')
    breakpoint()
    
        # Nx2 array of [start, end]
    
    # Overlay stim windows from all trials
    
    for trial_id in sorted(trials.keys(), key=int):
        windows = trials[trial_id]['stimWindows']  # Nx2 array of [start, end]
        
        for win in windows:
            start, end = win[0], win[1]
            ax2.axvspan(start, end, color='tab:green', alpha=0.15)
            # Or as edges only:
            # ax2.axvline(start, color='tab:green', linestyle='--', alpha=0.5)
            # ax2.axvline(end,   color='tab:green', linestyle='--', alpha=0.5)
    
    ax1.set_xlabel('time (samples)')
    ax1.set_ylabel('median trace',            color='tab:red')
    ax2.set_ylabel('stim', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_title(f'Blob {k}  ({len(trials)} trials)')
    
    fig.tight_layout()
    
    
    
