import unittest
from unittest.mock import patch

import torch

from ..nodes import (
    Krea2UniDepthApplyReferences,
    Krea2UniDepthCalibrate,
    Krea2UniDepthConditioning,
    Krea2UniDepthLoRALoader,
    Krea2UniDepthReferenceStack,
)
from .. import nodes as node_module


class FakeVAE:
    def encode(self, image):
        batch, height, width, _ = image.shape
        return torch.zeros(batch, 16, 1, height // 8, width // 8)


def conditioning():
    return [[torch.ones(1, 2, 3), {}]]


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.target = {
            "samples": torch.zeros(1, 16, 64, 80),
            "downscale_ratio_spacial": 8,
        }

    def test_depth_node_matches_target_geometry(self):
        output = Krea2UniDepthConditioning.execute(
            conditioning(),
            conditioning(),
            FakeVAE(),
            torch.rand(1, 120, 200, 3),
            1024,
            1024,
            1,
            "center_crop",
            "same reference",
            0.0,
            1.0,
            0.0,
            target_latent=self.target,
        )
        self.assertEqual(tuple(output[3].shape), (1, 512, 640, 3))
        self.assertEqual(tuple(output[4]["samples"].shape), (1, 16, 1, 64, 80))
        self.assertEqual(tuple(output[2]["samples"].shape), (1, 16, 1, 64, 80))
        self.assertEqual(output[0][0][1]["reference_latents_method"], "index_timestep_zero")

    def test_depth_node_does_not_reinterpret_ready_depth_by_default(self):
        depth = torch.zeros(1, 16, 16, 3)
        depth[..., 0] = 0.2
        depth[..., 1] = 0.4
        depth[..., 2] = 0.6
        output = Krea2UniDepthConditioning.execute(
            conditioning(), conditioning(), FakeVAE(), depth,
            16, 16, 1, "stretch", "same reference", 0.0, 1.0, 0.0,
        )
        self.assertTrue(torch.allclose(output[3], depth))

    def test_depth_node_can_calibrate_internally(self):
        depth = torch.linspace(0.2, 0.8, 256).reshape(1, 16, 16, 1).repeat(1, 1, 1, 3)
        output = Krea2UniDepthConditioning.execute(
            conditioning(), conditioning(), FakeVAE(), depth,
            16, 16, 1, "stretch", "same reference", 0.0, 1.0, 0.0,
            calibrate=True,
        )
        self.assertAlmostEqual(float(output[3].amin()), 0.0, places=5)
        self.assertAlmostEqual(float(output[3].amax()), 1.0, places=5)

    def test_stack_and_apply_support_multiple_references(self):
        first = Krea2UniDepthReferenceStack.execute(
            torch.rand(1, 64, 96, 3), "center_crop", "rgb", 0.0
        )[0]
        refs = Krea2UniDepthReferenceStack.execute(
            torch.rand(1, 96, 64, 3), "letterbox", "rgb", 0.5, references=first
        )[0]
        output = Krea2UniDepthApplyReferences.execute(
            conditioning(),
            conditioning(),
            FakeVAE(),
            self.target,
            refs,
            "edit / shared timestep",
            "same reference",
            0.0,
            1.0,
        )
        self.assertEqual(output[4], 2)
        self.assertEqual(len(output[0][0][1]["reference_latents"]), 2)
        self.assertEqual(tuple(output[3].shape), (2, 512, 640, 3))
        self.assertEqual(tuple(output[2]["samples"].shape), (1, 16, 1, 64, 80))

    def test_depth_node_appends_image_and_stacked_references(self):
        refs = Krea2UniDepthReferenceStack.execute(
            torch.rand(1, 16, 16, 3), "stretch", "rgb", 0.0
        )[0]
        output = Krea2UniDepthConditioning.execute(
            conditioning(), conditioning(), FakeVAE(), torch.rand(1, 16, 16, 3),
            16, 16, 1, "stretch", "same reference", 0.0, 1.0, 0.0,
            image=torch.rand(1, 16, 16, 3), references=refs,
        )
        self.assertEqual(len(output[0][0][1]["reference_latents"]), 3)

    def test_calibration_node_returns_neutral_rgb(self):
        output = Krea2UniDepthCalibrate.execute(
            torch.rand(1, 32, 48, 3), 1.0, 99.0, 1.0, "keep", 0, 0.0, 0.01
        )
        self.assertEqual(tuple(output[0].shape), (1, 32, 48, 3))
        self.assertTrue(torch.allclose(output[0][..., 0], output[0][..., 2]))

    def test_lora_file_cache_does_not_mutate_locked_node_class(self):
        first_state = {"first": torch.tensor(1.0)}
        second_state = {"second": torch.tensor(2.0)}
        node_module._LORA_CACHE.clear()
        with patch.object(
            node_module.comfy.utils,
            "load_torch_file",
            side_effect=[(first_state, {"id": "one"}), (second_state, {"id": "two"})],
        ) as loader:
            state, metadata = node_module._load_lora_state("first.safetensors")
            self.assertIs(state, first_state)
            self.assertEqual(metadata, {"id": "one"})
            cached_state, _ = node_module._load_lora_state("first.safetensors")
            self.assertIs(cached_state, first_state)
            replacement_state, replacement_metadata = node_module._load_lora_state(
                "second.safetensors"
            )
            self.assertIs(replacement_state, second_state)
            self.assertEqual(replacement_metadata, {"id": "two"})
            self.assertEqual(loader.call_count, 2)
        self.assertNotIn("_loaded_lora", Krea2UniDepthLoRALoader.__dict__)


if __name__ == "__main__":
    unittest.main()
