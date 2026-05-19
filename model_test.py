import unittest
import torch
from quivercrl.model.model import (
    MLPClassifier,
    ConvNextModel,
    ConvNextStem,
    ConvNextBackbone,
    ConvNextHeadClassifier,
    LayerNorm,
    BottleNeckBlock,
    ConvNexStage)


class TestModels(unittest.TestCase):

    def setUp(self):
        self.x_crl = torch.rand(10, 1, 1000)
        self.x_mlp = torch.rand(10, 200)

    def test_mlp_classifier(self):
        model = MLPClassifier(200, [80, 20], 2)
        out = model(self.x_mlp)
        self.assertEqual(out.shape, (10, 2))

    def test_conv_next_model(self):
        model = ConvNextModel(1, [16, 32, 64, 128], [3, 3, 9, 3])
        out_i, out_j = model(self.x_crl, self.x_crl)
        self.assertEqual(out_i.shape, (10, 32))
        self.assertEqual(out_j.shape, (10, 32))

    # def test_conv_next_stem(self):
    #     model = ConvNextStem(3)
    #     out = model(self.x)
    #     self.assertEqual(out.shape, (1, 20, 112, 112))

    # def test_conv_next_backbone(self):
    #     model = ConvNextBackbone([64, 128, 256], [2, 2, 2])
    #     out = model(self.x)
    #     self.assertEqual(out.shape, (1, 50))

    # def test_conv_next_head_classifier(self):
    #     model = ConvNextHeadClassifier()
    #     out = model(self.x)
    #     self.assertEqual(out.shape, (1, 32))

    # def test_layer_norm(self):
    #     model = LayerNorm(3)
    #     out = model(self.x)
    #     self.assertEqual(out.shape, self.x.shape)

    # def test_bottle_neck_block(self):
    #     model = BottleNeckBlock(3)
    #     out = model(self.x)
    #     self.assertEqual(out.shape, self.x.shape)

    # def test_conv_nex_stage(self):
    #     model = ConvNexStage(3, 64, 2)
    #     out = model(self.x)
    #     self.assertEqual(out.shape, (1, 64, 112, 112))

if __name__ == '__main__':
    unittest.main()