import unittest

import numpy as np

from quivercrl.dataset.tforms import (
    create_transforms,
    Identity,
    GaussianNoise,
    Jitter,
    Normalize
)


class TestTransforms(unittest.TestCase):

    def setUp(self):
        self.x = np.random.rand(100)

    def test_identity(self):
        tform = Identity()
        np.testing.assert_array_equal(tform(self.x), self.x)

    def test_gaussian_noise(self):
        tform = GaussianNoise()
        self.assertNotEqual(tform(self.x).mean(), self.x.mean())

    def test_jitter(self):
        tform = Jitter(scale=2)
        self.assertEqual(tform(self.x).shape, self.x.shape)

    def test_normalize(self):
        tform = Normalize(method='z-score')
        normalized_x = tform(self.x)
        self.assertAlmostEqual(normalized_x.mean(), 0, places=5)
        self.assertAlmostEqual(normalized_x.std(), 1, places=5)

        tform = Normalize(method='min-max')
        normalized_x = tform(self.x)
        self.assertAlmostEqual(normalized_x.min(), 0, places=5)
        self.assertAlmostEqual(normalized_x.max(), 1, places=5)

    def test_create_transforms(self):
        tform_dict = {'GaussianNoise': 0.5, 'Jitter': 0.5}
        tforms = create_transforms(tform_dict, normalization_method='z-score')
        self.assertEqual(
            len(tforms.transforms),
            len(tform_dict) + 1)  # +1 for Normalize


if __name__ == '__main__':
    unittest.main()
