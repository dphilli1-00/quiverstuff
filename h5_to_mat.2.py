# -*- coding: utf-8 -*-
"""
Created on Mon May  4 09:56:51 2026

@author: dana.phillips
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import hdf5storage
import h5py
import hdf5storage
import numpy as np
import re
import os
import sys
import time
import keyword
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

def to_fieldname(raw):
    name = re.sub(r'[^a-zA-Z0-9_]', '_', raw)
    name = re.sub(r'^(\d)', r'f_\1', name)
    if keyword.iskeyword(name):
        name = 'kw_' + name
    if not name:
        name = 'unnamed__'
    return name

def read_group(group, visited=None):
    if visited is None:
        visited = set()

    obj_id = group.id.id
    if obj_id in visited:
        print(f'  WARNING: circular link at "{group.name}" — skipping')
        return {}
    visited.add(obj_id)

    out = {}

    for key in group.keys():
        item = group[key]
        safe_key = to_fieldname(key)
        try:
            if isinstance(item, h5py.Dataset):
                if item.shape == ():          # scalar
                    out[safe_key] = item[()]
                else:
                    out[safe_key] = item[:]
            elif isinstance(item, h5py.Group):
                out[safe_key] = read_group(item, visited)
        except Exception as e:
            print(f'  SKIP {item.name}: {e}')

    if group.attrs:
        attrs = {}
        for k, v in group.attrs.items():
            attrs[to_fieldname(k)] = v
        out['attributes__'] = attrs

    return out


def convert_file(src, dst):
    with h5py.File(src, 'r') as f:
        data = read_group(f)
    opts = hdf5storage.Options(
        matlab_compatible=True,
        compress=True,
        compress_size_threshold=1024,
    )
    hdf5storage.savemat(dst, data, format='7.3', options=opts)
    return src

def convert_directory(input_dir, max_workers=6):
    extensions = {'.h5', '.hdf5', '.he5', '.h4', '.hdf'}
    files = [p for p in Path(input_dir).rglob('*') if p.suffix.lower() in extensions]
    
    jobs = []
    for src in files:
        dst = src.with_suffix('.mat')
        if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
            continue
        jobs.append((src, dst))
    
    print(f'Converting {len(jobs)} files with {max_workers} workers')
    
    n_ok = n_err = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(convert_file, str(s), str(d)): s for s, d in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            src = futures[fut]
            try:
                fut.result()
                print(f'[{i}/{len(jobs)}] OK: {src.name}')
                n_ok += 1
            except Exception as e:
                print(f'[{i}/{len(jobs)}] ERROR {src.name}: {e}')
                n_err += 1
    
    print(f'\nConverted: {n_ok}, Errors: {n_err}')
    
    
def pick_directory():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    folder = filedialog.askdirectory(title='Select folder containing HDF5 files')
    root.destroy()
    return folder

if __name__ == '__main__':
    if len(sys.argv) > 1:
        input_dir = sys.argv[1]
    else:
        input_dir = pick_directory()
    if not input_dir:
        print('No folder selected. Exiting.')
        sys.exit(0)
    convert_directory(input_dir)    