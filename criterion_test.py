import unittest

import torch

from quivercrl.model.criterion import NT_Xent


class TestNTXent(unittest.TestCase):
    def setUp(self):
        self.batch_size = 10
        self.temperature = 0.5
        self.world_size = 1
        self.nt_xent = NT_Xent(self.batch_size,
                               self.temperature,
                               self.world_size)

    def test_forward(self):
        z_i = torch.randn(self.batch_size, 128)
        z_j = torch.randn(self.batch_size, 128)
        loss = self.nt_xent(z_i, z_j)
        self.assertIsInstance(loss, torch.Tensor)

    def test_mask_correlated_samples(self):
        mask = self.nt_xent.mask_correlated_samples()
        self.assertIsInstance(mask, torch.Tensor)
        self.assertEqual(mask.shape, (2 * self.nt_xent.n, 2 * self.nt_xent.n))


if __name__ == '__main__':
    unittest.main()
