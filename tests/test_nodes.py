import unittest
from unittest.mock import patch

import torch

from ..nodes import (
    Krea2UniDepthApplyReferences,
    Krea2UniDepthCalibrate,
    Krea2UniDepthConditioning,
    Krea2UniDepthGroundedPrompt,
    Krea2UniDepthLoRALoader,
    Krea2UniDepthReferenceStack,
)
from .. import nodes as node_module


class FakeVAE:
    def encode(self, image):
        batch, height, width, _ = image.shape
        return torch.zeros(batch, 16, 1, height // 8, width // 8)


class FakeClip:
    def __init__(self):
        self.calls = []

    def tokenize(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return {"prompt": prompt, **kwargs}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.ones(1, 2, 3), {"tokens": tokens}]]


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
            "depth_grayscale",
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

    def test_stack_and_apply_support_multiple_references(self):
        first = Krea2UniDepthReferenceStack.execute(
            torch.rand(1, 64, 96, 3), "center_crop", "rgb", True, 0.0
        )[0]
        refs = Krea2UniDepthReferenceStack.execute(
            torch.rand(1, 96, 64, 3), "letterbox", "rgb", False, 0.5, references=first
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

    def test_grounded_prompt_uses_explicit_krea2_image_template(self):
        clip = FakeClip()
        output = Krea2UniDepthGroundedPrompt.execute(
            clip,
            "make the chair blue",
            "",
            768,
            True,
            "",
            image=torch.rand(1, 600, 800, 3),
        )
        self.assertEqual(len(clip.calls), 2)
        self.assertEqual(len(clip.calls[0][1]["images"]), 1)
        self.assertIn("<|vision_start|>", clip.calls[0][1]["llama_template"])
        self.assertEqual(output[0][0][1]["tokens"]["prompt"], "make the chair blue")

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
