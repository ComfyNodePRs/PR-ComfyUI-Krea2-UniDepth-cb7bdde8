import unittest

import torch

from ..conditioning import apply_references


def conditioning():
    return [[torch.ones(1, 2, 3), {"tag": "kept"}]]


class ConditioningTests(unittest.TestCase):
    def test_depth_mode_uses_native_timestep_zero_method(self):
        ref = torch.zeros(1, 16, 1, 8, 8)
        positive, negative = apply_references(
            conditioning(),
            conditioning(),
            [ref],
            "depth / clean t=0",
            "same reference",
        )
        for result in (positive, negative):
            metadata = result[0][1]
            self.assertEqual(metadata["reference_latents_method"], "index_timestep_zero")
            self.assertIs(metadata["reference_latents"][0], ref)
            self.assertEqual(metadata["tag"], "kept")

    def test_edit_mode_uses_shared_timestep_reference(self):
        ref = torch.zeros(1, 16, 1, 8, 8)
        positive, _ = apply_references(
            conditioning(),
            conditioning(),
            [ref],
            "edit / shared timestep",
            "positive only",
        )
        self.assertEqual(positive[0][1]["reference_latents_method"], "index")

    def test_reference_window_keeps_unmodified_conditioning_after_end(self):
        ref = torch.zeros(1, 16, 1, 8, 8)
        positive, _ = apply_references(
            conditioning(),
            conditioning(),
            [ref],
            "depth / clean t=0",
            "positive only",
            start_percent=0.0,
            end_percent=0.5,
        )
        self.assertEqual(len(positive), 2)
        self.assertIn("reference_latents", positive[0][1])
        self.assertNotIn("reference_latents", positive[1][1])

    def test_invalid_window_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "0 <= start < end"):
            apply_references(
                conditioning(),
                conditioning(),
                [torch.zeros(1)],
                "depth / clean t=0",
                "same reference",
                start_percent=0.8,
                end_percent=0.2,
            )


if __name__ == "__main__":
    unittest.main()
