import os

import h5py
import numpy as np


def simulate_hdf_data(data_dir, shape, dataset_name='traceTensor',
                      filename='data', dtype=np.float32, chunk_size=20000):
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
    filename = os.path.join(data_dir, filename + '.h5')
    if os.path.exists(filename):
        os.remove(filename)

    sample_size, t_shape = shape

    if sample_size > chunk_size:
        with h5py.File(filename, 'a') as f:
            f.create_dataset(
                dataset_name,
                data=np.random.rand(chunk_size, t_shape),
                shape=(chunk_size, t_shape),
                chunks=(1, t_shape),
                maxshape=(None, t_shape),
                dtype=dtype
                )
            remaining = sample_size - chunk_size
        while remaining > 0:
            tmp = remaining - chunk_size
            if tmp >= 0:
                with h5py.File(filename, 'r+') as f:
                    L = f[dataset_name].shape[0]
                    f[dataset_name].resize((L + chunk_size), axis=0)
                    f[dataset_name][-chunk_size:] = \
                        np.random.rand(chunk_size, t_shape)
            else:
                with h5py.File(filename, 'r+') as f:
                    L = f[dataset_name].shape[0]
                    f[dataset_name].resize((L + remaining), axis=0)
                    f[dataset_name][-remaining:] = \
                        np.random.rand(remaining, t_shape)
            remaining = tmp
    else:
        with h5py.File(filename, 'a') as f:
            f.create_dataset(
                dataset_name,
                data=np.random.rand(sample_size, t_shape),
                dtype=dtype)
