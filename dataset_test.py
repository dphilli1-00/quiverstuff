import os
import unittest

import h5py
import torch
import numpy as np

from quivercrl.dataset.dataset import traceTensorDataSet, MLPDataset


class TestDatasetMethods(unittest.TestCase):

    def setUp(self):
        self.shape = (20, 100)
        self.data = np.random.rand(self.shape[0], self.shape[1])
        self.filename = 'test.h5'
        with h5py.File(self.filename, 'w') as f:
            f.create_dataset('traceTensor', data=self.data)
        self.indices = list(range(self.shape[0]))
        self.labels = np.random.randint(
            0, self.shape[0], size=(self.shape[0],))

    def tearDown(self):
        os.remove(self.filename)

    def test_traceTensorDataSet_getitem(self):
        dataset = traceTensorDataSet(
            self.filename,
            self.indices,
            normalization_method='z-score'
        )
        x_i, x_j = dataset[0]
        self.assertIsInstance(x_i, torch.Tensor)
        self.assertIsInstance(x_j, torch.Tensor)
        self.assertEqual(x_i.shape, torch.Size([1, self.shape[1]]))
        self.assertEqual(x_j.shape, torch.Size([1, self.shape[1]]))

    def test_MLPDataset_getitem(self):
        dataset = MLPDataset(
            self.filename,
            self.indices,
            self.labels,
            normalization_method='z-score'
        )
        x, y = dataset[0]
        self.assertIsInstance(x, torch.Tensor)
        self.assertIsInstance(y, torch.Tensor)
        self.assertEqual(x.shape, torch.Size([self.shape[1]]))
        self.assertEqual(y.shape, torch.Size([]))


if __name__ == '__main__':
    unittest.main()
