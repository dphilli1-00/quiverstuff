from datetime import datetime
import hashlib
import math
import numpy as np
import os
from os import path
import pandas as pd
import unittest

import sys
sys.path.insert(1, '../.')
import pwPCA


class TestpwPCA(unittest.TestCase):
# TODO: make it easy to toggle gpu/cpu unit testing

    def test_read_qsm_info(self):
        print('executing test_read_qsm_info ...')
        print('test case with nonempty badframes ...')
        filename = 'tmp.txt'
        with open(filename, 'w') as fd:
            fd.write('datMatSize: 	800	80	9274\n')
            fd.write('frames2Spare: 	1	2	2073	2074	3109	3110')

        sizes, frames = pwPCA.read_qsm_info(filename)
        self.assertEqual(sizes.tolist(), [800, 80, 9274])
        self.assertEqual(frames.tolist(), [1, 2, 2073, 2074, 3109, 3110])
        os.remove(filename)

        print('test case with empty badframes ...')
        filename = 'tmp.txt'
        with open(filename, 'w') as fd:
            fd.write('datMatSize: 	800	80	9274\n')
            fd.write('frames2Spare:')

        sizes, frames = pwPCA.read_qsm_info(filename)
        self.assertEqual(sizes.tolist(), [800, 80, 9274])
        self.assertEqual(frames.tolist(), [])
        os.remove(filename)

        print('test case with missing badframes info ...')
        filename = 'tmp.txt'
        with open(filename, 'w') as fd:
            fd.write('datMatSize: 	800	80	9274\n')

        sizes, frames = pwPCA.read_qsm_info(filename)
        self.assertEqual(sizes.tolist(), [800, 80, 9274])
        self.assertEqual(frames.tolist(), [])
        os.remove(filename)
        return

    def util_get_qsm_info(self):
        # if this is to change, make sure to change hexdigest as well.
        qsm = os.path.join("S:", "SoftwareTesting", "testpwPCA",
                           "2020-01-22_12_38_40_685.qsm")
        #qsm = '/home/yzhu/testdata/2020-01-22_12_38_40_685.qsm' # 1G data
        #qsm = '/home/yzhu/testdata/2020-08-20_15_48_49_609.qsm' # 5G data
        infoPath = qsm + '.txt'
        sizes, frames = pwPCA.read_qsm_info(infoPath)
        return qsm, sizes, frames

    def util_load_data(self):
        qsm, sizes, frames = self.util_get_qsm_info()
        return pwPCA.read_orig_qsm_data(qsm, sizes)

    def test_read_orig_qsm_data(self):
        print('executing test_read_orig_qsm_data ...')
        data, data_meta = self.util_load_data()
        self.assertEqual(
            hashlib.sha224(data).hexdigest(),
            'd680fa4d192e04b24883a5fab581f0447dbeb27cb822da7a92279be6')
        self.assertEqual(
            hashlib.sha224(data_meta).hexdigest(),
            '8ae94e2b0bdb85bc8a7d0b1a5ae381a4fe4f893de704f41f6007f0b4')

    def util_compress_test(self, data, nComponents, patchSize):
        print('testing patch size', patchSize, ', nr of components',
              nComponents, '...')
        tdim, ydim, xdim = data.shape
        ny, nx = math.ceil(ydim / patchSize), math.ceil(xdim / patchSize)

        data_new, data_components, data_mean, raw_min, raw_max = pwPCA.pwPCA_compress(
            data, nComponents, patchSize, usingGpu=False)
        self.assertEqual(data_new.shape, (ny, nx, tdim, nComponents))
        self.assertEqual(data_components.shape,
                         (ny, nx, nComponents, patchSize * patchSize))
        self.assertEqual(data_mean.shape, (ny, nx, patchSize * patchSize))
        return

    def test_pwPCA_compress(self):
        print('executing test_pwPCA_compress ...')
        data = self.util_load_filter_data()  # bad frames removed

        nComponents, patchSize = 20, 40
        self.util_compress_test(data, nComponents, patchSize)

        nComponents, patchSize = 15, 30
        self.util_compress_test(data, nComponents, patchSize)

        nComponents, patchSize = 25, 50
        self.util_compress_test(data, nComponents, patchSize)
        return

    def util_decompress_test(self, data, nComponents, patchSize, maxDelta,
                             meanDelta):
        print('testing patch size', patchSize, ', nr of components',
              nComponents, '...')
        tdim, ydim, xdim = data.shape

        ny, nx = math.ceil(ydim / patchSize), math.ceil(xdim / patchSize)
        data_new, data_components, data_mean, raw_min, raw_max = pwPCA.pwPCA_compress(
            data, nComponents, patchSize, usingGpu=False)
        data_pca = pwPCA.pwPCA_decompress(data_new, data_components, data_mean,
                                          raw_min, raw_max, data.shape)
        self.assertEqual(data.shape, data_pca.shape)

        # more or less accuracy testing
        data_avg = data.mean(axis=0)
        data_pca_avg = data_pca.mean(axis=0)
        diff = np.abs(data_avg - data_pca_avg)
        print('max=', diff.max(), 'mean=', diff.mean())
        self.assertTrue(diff.max() <= maxDelta and diff.mean() <= meanDelta)
        return

    def util_load_filter_data(self):
        qsm, sizes, frames = self.util_get_qsm_info()
        data, data_meta = pwPCA.read_orig_qsm_data(qsm, sizes)
        data_bf, data_gf = pwPCA.separate_goodbad_frames(data, frames - 1)
        return data_gf

    def test_pwPCA_decompress(self):
        print('executing test_pwPCA_decompress ...')
        data = self.util_load_filter_data()  # bad frames removed

        nComponents, patchSize = 20, 40
        self.util_decompress_test(data,
                                  nComponents,
                                  patchSize,
                                  maxDelta=4.0, # 1.0 for cpu
                                  meanDelta=1.0)

        nComponents, patchSize = 15, 30  # not evenly tile the image, thus higher max delta
        self.util_decompress_test(data,
                                  nComponents,
                                  patchSize,
                                  maxDelta=4.0,
                                  meanDelta=1.0)

        nComponents, patchSize = 25, 50  # not evenly tile the image, thus higher max delta
        self.util_decompress_test(data,
                                  nComponents,
                                  patchSize,
                                  maxDelta=4.0,
                                  meanDelta=1.0)
        return

    def test_separate_goodbad_frames(self):
        print('executing test_separate_goodbad_frames ...')
        data = np.random.choice(range(200), size=(200, 10, 10))
        bad_frame_idx = sorted(np.random.choice(range(200), size=(5)))

        data_bf, data_gf = pwPCA.separate_goodbad_frames(data, bad_frame_idx)
        self.assertEqual(data_bf.shape[0], 5)
        self.assertEqual(data_gf.shape[0], 200 - 5)
        for i in range(data_bf.shape[0]):
            self.assertEqual(data_bf[i, :, :].tolist(),
                             data[bad_frame_idx[i], :, :].tolist())
        return

    def test_combine_goodbad_frames(self):
        print('executing test_combine_goodbad_frames ...')
        data = np.random.choice(range(200), size=(200, 10, 10))
        bad_frame_idx = sorted(np.random.choice(range(200), size=(5)))
        data_bf, data_gf = pwPCA.separate_goodbad_frames(data, bad_frame_idx)
        newdata = pwPCA.combine_goodbad_frames(data_gf, data_bf, bad_frame_idx)
        self.assertEqual(data.tolist(), newdata.tolist())
        return

    def util_collect_compression_data(self):
        qsm, sizes, frames = self.util_get_qsm_info()
        data, data_meta = pwPCA.read_orig_qsm_data(qsm, sizes)
        data_bf, data_gf = pwPCA.separate_goodbad_frames(data, frames - 1)
        patchSize, nComponents = pwPCA.compute_patch_size(sizes.min())
        data_new, data_components, data_mean, raw_min, raw_max = pwPCA.pwPCA_compress(
            data_gf, nComponents, patchSize, usingGpu=False)
        return data_new, data_components, data_mean, raw_min, raw_max, data_gf.shape, data_bf, frames, data_meta

    def test_save_compressed_qsm(self):
        print('executing test_save_compressed_qsm ...')

        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, data_bf, frames, data_meta = \
            self.util_collect_compression_data()

        pwPCA.save_compressed_qsm('tmp_comp32.qsm', \
                        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, \
                        data_bf, frames, data_meta, True)
        pwPCA.save_compressed_qsm('tmp_comp64.qsm', \
                        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, \
                        data_bf, frames, data_meta, False)

        self.assertTrue(
            path.exists('tmp_comp32.qsm') and path.exists('tmp_comp64.qsm'))

        file_stats = os.stat('tmp_comp32.qsm')
        filesize32 = file_stats.st_size
        file_stats = os.stat('tmp_comp64.qsm')
        filesize64 = file_stats.st_size
        self.assertEqual(math.ceil(filesize64 / filesize32), 2)
        os.remove('tmp_comp32.qsm')
        os.remove('tmp_comp64.qsm')
        return

    def test_read_compressed_qsm(self):
        print('executing test_read_compressed_qsm ...')
        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, data_bf, frames, data_meta = \
            self.util_collect_compression_data()

        print('testing 32-bit floats ...')
        pwPCA.save_compressed_qsm('tmp_comp32.qsm', \
                        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, \
                        data_bf, frames, data_meta, True)
        data_new2, data_components2, data_mean2, raw_min2, raw_max2, gf_shape2, data_bf2, frames2, meta2 = \
            pwPCA.read_compressed_qsm('tmp_comp32.qsm')

        np.testing.assert_array_almost_equal(data_new, data_new2, decimal=2)
        np.testing.assert_array_almost_equal(data_components,
                                             data_components2,
                                             decimal=2)
        np.testing.assert_array_almost_equal(data_mean, data_mean2, decimal=2)
        self.assertEqual(raw_min, raw_min2)
        self.assertEqual(raw_max, raw_max2)
        self.assertEqual(np.asarray(gf_shape).tolist(), gf_shape2.tolist())
        self.assertEqual(data_bf.tolist(), data_bf2.tolist())
        self.assertEqual(frames.tolist(), frames2.tolist())
        self.assertEqual(
            hashlib.sha224(data_meta[:-8]).hexdigest(),
            hashlib.sha224(meta2[:-8]).hexdigest())
        os.remove('tmp_comp32.qsm')

        print('testing 64-bit floats ...')
        pwPCA.save_compressed_qsm('tmp_comp64.qsm', \
                        data_new, data_components, data_mean, raw_min, raw_max, gf_shape, \
                        data_bf, frames, data_meta, False)
        data_new2, data_components2, data_mean2, raw_min2, raw_max2, gf_shape2, data_bf2, frames2, meta2 = \
            pwPCA.read_compressed_qsm('tmp_comp64.qsm')

        #self.assertEqual(data_new.tolist(), data_new2.tolist()) # slow
        #self.assertEqual(data_components.tolist(), data_components2.tolist())
        #self.assertEqual(data_mean.tolist(), data_mean2.tolist())
        np.testing.assert_array_almost_equal(data_new, data_new2,
                                             decimal=7)  # should be equal.
        np.testing.assert_array_almost_equal(data_components,
                                             data_components2,
                                             decimal=7)
        np.testing.assert_array_almost_equal(data_mean, data_mean2, decimal=7)
        os.remove('tmp_comp64.qsm')
        return

    def test_compute_patch_size(self):
        print('executing test_compute_patch_size ...')
        # table-driven testing
        spec = pd.read_csv('patchSizeSpec.csv')
        for idx in spec.index:
            print('testing dim size', spec['dimSize'][idx], '...')
            self.assertEqual(pwPCA.compute_patch_size(spec['dimSize'][idx]), \
                            (spec['patchSize'][idx], spec['nComponents'][idx]))
        return

    def test_compress_save_qsm(self):
        print('executing test_compress_save_qsm ...')
        qsm, sizes, frames = self.util_get_qsm_info()
        then = datetime.now()
        pwPCA.compress_save_qsm(qsm, 'tmp_comp32.qsm', usingFloat32=True, usingGpu=False)
        now = datetime.now()
        perftime = (now - then).total_seconds()
        print('load, compress, and save in sec: ', perftime)
        self.assertLess(perftime, 30)  # really depending on platform

        self.assertTrue(path.exists('tmp_comp32.qsm'))
        os.remove('tmp_comp32.qsm')
        return

    def test_load_decompress_qsm(self):
        print('executing test_load_decompress_qsm ...')
        qsm, sizes, frames = self.util_get_qsm_info()
        pwPCA.compress_save_qsm(qsm, 'tmp_comp32.qsm', usingFloat32=True, usingGpu=False)
        data_pca, data_meta = pwPCA.load_decompress_qsm('tmp_comp32.qsm')
        os.remove('tmp_comp32.qsm')
        self.assertEqual(
            np.asarray(data_pca.shape).tolist(),
            np.flip(sizes).tolist())
        return

    def test_load_decompress_save_qsm(self):
        print('executing test_load_decompress_save_qsm ...')
        qsm, sizes, frames = self.util_get_qsm_info()
        pwPCA.compress_save_qsm(qsm, 'tmp_comp32.qsm', usingFloat32=True, usingGpu=False)

        then = datetime.now()
        pwPCA.load_decompress_save_qsm('tmp_comp32.qsm', 'tmp_decomp32.qsm')
        now = datetime.now()
        perftime = (now - then).total_seconds()
        print('load, decompress, and save in sec: ', perftime)
        self.assertLess(perftime, 30)  # really depending on platform
        self.assertTrue(path.exists('tmp_decomp32.qsm'))
        os.remove('tmp_comp32.qsm')
        os.remove('tmp_decomp32.qsm')
        return

    def test_temp_file_creation(self):
        self.assertTrue(self.util_matlab_engine_import(), 'matlab engine import failed')

        import matlab.engine
        engine = matlab.engine.start_matlab('-nodesktop')
        qsm, sizes, frames = self.util_get_qsm_info()

        origQsm = qsm
        compQsm = 'comp_qsm.qsm'
        patchFile = ''

        origQsm, compQsm, patchFile = engine.CreateTempFileForPCA( origQsm, compQsm, nargout=3)
        self.assertTrue(os.path.exists(patchFile), 'file does not exist')

        pwPCA.compress_save_qsm(origQsm, compQsm, usingFloat32=True, usingGpu=False)
        self.assertTrue(os.path.exists(compQsm))
        os.remove(compQsm)
        os.remove(patchFile)
        # no need to check metadata contents here; contents are checked in TestLoadMovie.m

    def util_matlab_engine_import(self):
        try:
            import matlab.engine
        except ImportError as ex:
            return False
        return True


if __name__ == '__main__':
    unittest.main()

