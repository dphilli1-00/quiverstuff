import array
import math
import numpy as np
import struct
import sys
from sklearn.decomposition import PCA


def read_qsm_info(info_filename):
    sizes, frames = np.empty(shape=(0, ), dtype=int), np.empty(shape=(0, ),
                                                               dtype=int)
    with open(info_filename, 'r') as fd:
        for line in fd:
            tokens = line.split(":")
            if tokens[0] == 'datMatSize':  # order: x/y/t, t frames of x/y
                # NOTE - this assumes ordering above, if timeDim isn't third it will fail, see SD-5573
                sizes = np.asarray(tokens[1].split()).astype(int)
            elif tokens[0] == 'frames2Spare':
                frames = np.asarray(tokens[1].split()).astype(int)
    return sizes, frames


def read_orig_qsm_data(qsm_filename, sizes):
    nElements = np.prod(sizes[0:3], dtype='int64')
    bytes2read = nElements * 2
    with open(qsm_filename, 'rb') as binary_file:
        data_bin = binary_file.read(bytes2read)
        data_meta = binary_file.read()

    #data=array.array('H', data_bin)
    #data=np.array(data).reshape(np.flip(sizes)) # native ordering (sizes put in reverse order)
    # below is thousand times faster than above. May still need above to handle endian cross OS
    data = np.frombuffer(data_bin, dtype='uint16')
    data = data.reshape(
        np.flip(sizes))  # native ordering (sizes put in reverse order)
    return data, data_meta


def pwPCA_compress(data, nComponents, patch_size, usingGpu):
    if usingGpu:
        from raleigh.interfaces.pca import pca as myPCA

    if usingGpu:
        raw_min = 2**16
        raw_max = 0
    else:
        raw_min = np.min(data, axis=(0, 1, 2))
        raw_max = np.max(data, axis=(0, 1, 2))

    (dim_t, dim_y, dim_x) = data.shape
    nx_blocks = math.ceil(dim_x / patch_size)
    ny_blocks = math.ceil(dim_y / patch_size)

    data_new = np.zeros((ny_blocks, nx_blocks, dim_t, nComponents))
    data_components = np.zeros(
        (ny_blocks, nx_blocks, nComponents, patch_size * patch_size))
    data_mean = np.zeros((ny_blocks, nx_blocks, patch_size * patch_size))

    divisible = patch_size * nx_blocks == dim_x and patch_size * ny_blocks == dim_y
    for i in range(ny_blocks):
        for j in range(nx_blocks):
            if not divisible and (i == ny_blocks - 1 or j == nx_blocks - 1):
                # pad with current min
                subdata = np.full((dim_t, patch_size, patch_size), raw_min,
                                   dtype='uint16')
                dx = min((j + 1) * patch_size, dim_x) - j * patch_size
                dy = min((i + 1) * patch_size, dim_y) - i * patch_size
                subdata[:, 0:dy, 0:dx] = data[:, i *
                                              patch_size:(i * patch_size +
                                                          dy), j *
                                              patch_size:(j * patch_size + dx)]
            else:
                subdata = data[:, i * patch_size:(i + 1) * patch_size, j *
                               patch_size:(j + 1) * patch_size]
            subdata = subdata.reshape(dim_t, -1)

            if usingGpu:
                raw_max = max(raw_max, np.max(subdata, axis=(0, 1)))
                raw_min = min(raw_min, np.min(subdata, axis=(0, 1)))

                X_mean, T, P = myPCA(subdata.astype(np.float32), npc=nComponents, arch='gpu')
                # it returns more/less than requested
                data_new[i, j, :, 0:min(nComponents,T.shape[1])] = T[:, 0:min(nComponents,T.shape[1])] 
                data_components[i, j, 0:min(nComponents,T.shape[1]), :] = P[0:min(nComponents,P.shape[0]), :] 
                data_mean[i, j, :] = X_mean[:]
            else:
                pca = PCA(n_components=nComponents,
                          svd_solver='randomized',
                          random_state=43)
                subdata_new = pca.fit_transform(subdata)  # compressed data

                data_new[i, j, :, :] = subdata_new[:, :]
                data_components[i, j, :, :] = pca.components_[:, :]
                data_mean[i, j, :] = pca.mean_[:]

    return data_new, data_components, data_mean, raw_min, raw_max


def pwPCA_decompress(data_comp, data_components, data_mean, raw_min, raw_max,
                     data_shape):
    # sizes are comparable since they are read back from files
    patch_size = int(math.sqrt(data_mean.shape[2]))
    data_comp_shape = data_comp.shape
    nx_blocks = data_comp_shape[1]
    ny_blocks = data_comp_shape[0]
    dim_t, dim_y, dim_x = data_shape

    data_pca = np.zeros(data_shape, dtype='uint16')
    divisible = patch_size * nx_blocks == dim_x and patch_size * ny_blocks == dim_y
    for i in range(ny_blocks):
        for j in range(nx_blocks):
            filtered = data_comp[i, j, :, :].dot(
                data_components[i, j, :, :]) + data_mean[i, j, :]
            filtered[filtered < raw_min] = raw_min
            filtered[filtered > raw_max] = raw_max
            filtered = filtered.reshape(dim_t, patch_size, patch_size)
            if not divisible and (i == ny_blocks - 1 or j == nx_blocks - 1):
                dx = min((j + 1) * patch_size, dim_x) - j * patch_size
                dy = min((i + 1) * patch_size, dim_y) - i * patch_size
                data_pca[:, i*patch_size:i*patch_size+dy, j*patch_size:j*patch_size+dx]=\
                filtered.astype('uint16')[:, 0:dy, 0:dx]
            else:
                data_pca[:, i * patch_size:(i + 1) * patch_size, j *
                         patch_size:(j + 1) *
                         patch_size] = filtered.astype('uint16')

    return data_pca


def separate_goodbad_frames(data, bad_frame_idx):
    data_bf = data[bad_frame_idx, :, :]

    ind = np.ones((data.shape[0], ), bool)
    ind[bad_frame_idx] = False
    data_gf = data[ind, :, :]
    return data_bf, data_gf


def combine_goodbad_frames(data_gf, data_bf, bad_frame_idx):
    gf_shape = data_gf.shape
    bf_shape = data_bf.shape
    data = np.zeros((gf_shape[0] + bf_shape[0], gf_shape[1], gf_shape[2]),
                    dtype='uint16')

    cur, cur2 = 0, 0  # cur points to data_gf, cur2 to data
    for i in range(bf_shape[0]):
        n_frames2copy = bad_frame_idx[i] - cur2
        if n_frames2copy > 0:
            data[cur2:(cur2 + n_frames2copy), :, :] = data_gf[cur:(
                cur + n_frames2copy), :, :]
            cur = cur + n_frames2copy
            cur2 = cur2 + n_frames2copy
        data[bad_frame_idx[i], :, :] = data_bf[i, :, :]
        cur2 = cur2 + 1
    data[cur2:data.shape[0], :, :] = data_gf[cur:data_gf.shape[0], :, :]
    return data

def save_compressed_qsm(comp_qsm_fn, data_new, data_components, data_mean, raw_min, raw_max, data_shape, \
                        data_bf, frames, meta, usingFloat32):
    '''
    Takes pwPCA parameters and saves them as a compressed QSM file.
        Parameters:
            comp_qsm_fn (str): qsm filename for compressed movie
            data_new (ndarray): PCA compressed data
            data_components (ndarray): PCA component vectors
            data_mean (ndarray): mean values before PCA compression
            raw_min (ushort): min value of all elements before compression
            raw_max (ushort): max value of all elements before compression
            data_shape: the shape of the movie data before compression
            data_bf: a list of bad frames in the movie excluded in PCA, each a 2d array of ushort
            frames: frame sequence numbers of those data_bf in the original frame stacks
            meta (byte array): origial metadata of the QSM file
            usingFloat32 (bool): if true, PCA data will be stored as 32-bit floats, otherwise 64-bit
        Returns:
            None
    '''
    with open(comp_qsm_fn, 'wb') as f:
        if usingFloat32:
            np.save(f, data_new.astype('float32'))
            np.save(f, data_components.astype('float32'))
            np.save(f, data_mean.astype('float32'))
        else:
            np.save(f, data_new)
            np.save(f, data_components)
            np.save(f, data_mean)
        np.save(f, np.array([raw_min, raw_max]))
        np.save(f, data_shape)
        np.save(f, data_bf)
        np.save(f, frames)
        cur_pos = f.tell(
        ) + 128  # header info (change it if not using np.save)
        meta_update = bytearray(meta)  # meta data immutable
        meta_update[-8:] = struct.pack('Q', cur_pos)  # metadata start position
        np.save(f, meta_update)
    return


def read_compressed_qsm(comp_qsm_fn):
    with open(comp_qsm_fn, 'rb') as f:
        data_new = np.load(f)
        data_components = np.load(f)
        data_mean = np.load(f)
        raw_min, raw_max = np.load(f)
        data_shape = np.load(f)
        data_bf = np.load(f)
        frames = np.load(f)
        # meta data might be changed. So read to the end (skip header)
        header = f.read(128)
        meta = f.read()
        #meta=np.load(f) # whoever uses it should update metadata start position as needed
    return data_new, data_components, data_mean, raw_min, raw_max, data_shape, data_bf, frames, meta


def compute_patch_size(dim):
    defaultPatchSize, defaultnComponents = 40, 20
    patchSize, nComponents = defaultPatchSize, defaultnComponents
    if dim % patchSize != 0:
        frac = dim % patchSize / patchSize
        while frac < 0.5 and dim % patchSize != 0:
            patchSize = patchSize + 1
            frac = dim % patchSize / patchSize
        nComponents = int(nComponents * patchSize / defaultPatchSize)
    return patchSize, nComponents


def compress_save_qsm(qsmFilepath, compressedFilepath, usingFloat32=True, usingGpu=False):
    infoPath = qsmFilepath + '.txt'
    sizes, frames = read_qsm_info(infoPath)
    data, data_meta = read_orig_qsm_data(qsmFilepath, sizes)
    data_bf, data_gf = separate_goodbad_frames(data, frames - 1)

    patchSize, nComponents = compute_patch_size(sizes.min())
    data_new, data_components, data_mean, raw_min, raw_max = pwPCA_compress(
        data_gf, nComponents, patchSize, usingGpu)
    save_compressed_qsm(compressedFilepath, \
                        data_new, data_components, data_mean, raw_min, raw_max, data_gf.shape, \
                        data_bf, frames, data_meta, usingFloat32)
    return


def load_decompress_qsm(compressedFilepath):
    data_new, data_components, data_mean, raw_min, raw_max, data_shape, data_bf, frames, data_meta=\
        read_compressed_qsm(compressedFilepath)
    data_gf_pca = pwPCA_decompress(data_new, data_components, data_mean,
                                   raw_min, raw_max, data_shape)
    data_pca = combine_goodbad_frames(data_gf_pca, data_bf, frames - 1)
    return data_pca, data_meta


def load_decompress_save_qsm(compressedFilepath, qsmFilepath):
    data_pca, data_meta = load_decompress_qsm(compressedFilepath)

    with open(qsmFilepath, 'wb') as f:
        f.write(data_pca.tobytes())
        meta_update = bytearray(data_meta)  # meta data immutable
        meta_update[-8:] = struct.pack('Q', data_pca.size *
                                       2)  # metadata start position
        f.write(meta_update)
    return


# python pwPCA.py compress [gpu] qsm_file compressed_qsm_file
# python pwPCA.py decompress compressed_qsm_file qsm_file
if __name__ == '__main__':
    argv = sys.argv
    if len(argv) != 4 and len(argv) != 5:
        print(
            'Incorrect call - expect python pwPCA.py [de]compress [gpu] path1 path2')
    else:
        if argv[1] == 'compress':
            if len(argv) == 4:
                compress_save_qsm(argv[2], argv[3], usingFloat32=True, usingGpu=False)
            elif argv[2] == 'gpu':
                compress_save_qsm(argv[3], argv[4], usingFloat32=True, usingGpu=True)
            else:
                print('unknown args for compression')
        elif argv[1] == 'decompress':
            load_decompress_save_qsm(argv[2], argv[3])
        else:
            print('no compress or decompress specified')

