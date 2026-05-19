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
    print(f'\n{src}\n  -> {dst}')

    t0 = time.time()
    with h5py.File(src, 'r') as f:
        data = read_group(f)
    t_read = time.time() - t0
    print(f'  read:  {t_read:.1f}s')

    t1 = time.time()
    hdf5storage.savemat(dst, data, format='7.3', matlab_compatible=True)
    t_save = time.time() - t1
    print(f'  save:  {t_save:.1f}s')
    print(f'  total: {t_read + t_save:.1f}s  OK')


def convert_directory(input_dir):
    extensions = {'.h5', '.hdf5', '.he5', '.h4', '.hdf'}
    files = [p for p in Path(input_dir).rglob('*') if p.suffix.lower() in extensions]

    if not files:
        print('No HDF5 files found.')
        return

    print(f'Found {len(files)} file(s) in {input_dir}\n')
    n_ok = n_skip = n_err = 0

    for i, src in enumerate(files, 1):
        dst = src.with_suffix('.mat')
        print(f'[{i}/{len(files)}]', end=' ')

        if dst.exists() and dst.stat().st_mtime > src.stat().st_mtime:
            print(f'SKIPPED (up to date): {src.name}')
            n_skip += 1
            continue

        try:
            convert_file(str(src), str(dst))
            n_ok += 1
        except Exception as e:
            print(f'  ERROR: {e}')
            n_err += 1

    print(f'\n----------------------------------------')
    print(f'Converted : {n_ok}')
    print(f'Skipped   : {n_skip}')
    print(f'Errors    : {n_err}')
    print(f'Folder    : {input_dir}')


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