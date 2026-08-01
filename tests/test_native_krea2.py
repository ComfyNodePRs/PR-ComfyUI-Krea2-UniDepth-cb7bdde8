import unittest

import torch

import comfy.ops
from comfy.ldm.krea2.model import SingleStreamDiT


class NativeKrea2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        cls.model = SingleStreamDiT(
            features=128,
            tdim=32,
            txtdim=32,
            heads=1,
            kvheads=1,
            multiplier=1,
            layers=1,
            patch=2,
            channels=16,
            txtlayers=2,
            txtheads=1,
            txtkvheads=1,
            device="cpu",
            dtype=torch.float32,
            operations=comfy.ops.disable_weight_init,
        )
        for parameter in cls.model.parameters():
            parameter.data.normal_(0.0, 0.01)

    def test_native_model_accepts_clean_timestep_reference(self):
        target = torch.randn(1, 16, 8, 8)
        reference = torch.randn(1, 16, 1, 8, 8)
        context = torch.randn(1, 3, 64)
        output = self.model._forward(
            target,
            torch.tensor([0.5]),
            context,
            ref_latents=[reference],
            ref_latents_method="index_timestep_zero",
            transformer_options={},
        )
        self.assertEqual(tuple(output.shape), tuple(target.shape))
        self.assertTrue(torch.isfinite(output).all())

    def test_native_model_accepts_shared_timestep_reference(self):
        target = torch.randn(1, 16, 8, 8)
        reference = torch.randn(1, 16, 1, 8, 8)
        context = torch.randn(1, 3, 64)
        output = self.model._forward(
            target,
            torch.tensor([0.5]),
            context,
            ref_latents=[reference],
            ref_latents_method="index",
            transformer_options={},
        )
        self.assertEqual(tuple(output.shape), tuple(target.shape))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
