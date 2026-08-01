import unittest

import torch

from ..geometry import calibrate_depth, fit_image, latent_pixel_size, prepare_reference_image


class GeometryTests(unittest.TestCase):
    def test_center_crop_is_exact_target_size(self):
        image = torch.rand(1, 80, 160, 3)
        out = fit_image(image, width=64, height=64, fit_mode="center_crop")
        self.assertEqual(tuple(out.shape), (1, 64, 64, 3))

    def test_rounding_never_breaks_exact_geometry(self):
        image = torch.rand(1, 333, 517, 3)
        for mode in ("center_crop", "letterbox"):
            out = fit_image(image, width=1008, height=1376, fit_mode=mode)
            self.assertEqual(tuple(out.shape), (1, 1376, 1008, 3))

    def test_letterbox_is_centered_and_uses_pad_value(self):
        image = torch.ones(1, 40, 80, 3)
        out = fit_image(image, width=80, height=80, fit_mode="letterbox", pad_value=0.25)
        self.assertEqual(tuple(out.shape), (1, 80, 80, 3))
        self.assertTrue(torch.allclose(out[:, :20], torch.full_like(out[:, :20], 0.25)))
        self.assertTrue(torch.allclose(out[:, 20:60], torch.ones_like(out[:, 20:60])))

    def test_depth_normalization_is_per_image(self):
        first = torch.linspace(0.2, 0.6, 16).reshape(1, 4, 4, 1).repeat(1, 1, 1, 3)
        second = torch.linspace(0.4, 0.9, 16).reshape(1, 4, 4, 1).repeat(1, 1, 1, 3)
        out = prepare_reference_image(
            torch.cat([first, second]),
            width=16,
            height=16,
            fit_mode="stretch",
            image_mode="depth_normalize",
        )
        mins = out.flatten(1).amin(dim=1)
        maxs = out.flatten(1).amax(dim=1)
        self.assertTrue(torch.allclose(mins, torch.zeros_like(mins), atol=1e-5))
        self.assertTrue(torch.allclose(maxs, torch.ones_like(maxs), atol=1e-5))

    def test_latent_pixel_size_uses_metadata(self):
        latent = {
            "samples": torch.zeros(1, 16, 1, 40, 64),
            "downscale_ratio_spacial": (4, 8, 8),
        }
        self.assertEqual(latent_pixel_size(latent), (512, 320))

    def test_calibration_clips_outliers_per_image(self):
        image = torch.linspace(0.2, 0.8, 100).reshape(1, 10, 10, 1).repeat(1, 1, 1, 3)
        image[:, 0, 0] = 0.0
        image[:, -1, -1] = 1.0
        out = calibrate_depth(image, low_percent=5.0, high_percent=95.0)
        self.assertEqual(tuple(out.shape), (1, 10, 10, 3))
        self.assertTrue(torch.allclose(out[..., 0], out[..., 1]))
        self.assertEqual(float(out.amin()), 0.0)
        self.assertEqual(float(out.amax()), 1.0)

    def test_calibration_gamma_and_polarity(self):
        image = torch.tensor([[[[0.0], [0.5], [1.0]]]]).repeat(1, 1, 1, 3)
        kept = calibrate_depth(image, low_percent=0.0, high_percent=100.0, gamma=2.0)
        inverted = calibrate_depth(
            image, low_percent=0.0, high_percent=100.0, gamma=2.0, polarity="invert"
        )
        self.assertAlmostEqual(float(kept[0, 0, 1, 0]), 0.25, places=5)
        self.assertTrue(torch.allclose(inverted, 1.0 - kept))

    def test_edge_preserving_smoothing_is_finite(self):
        image = torch.zeros(1, 32, 32, 3)
        image[:, :, 16:] = 1.0
        image[:, 8, 8] = 1.0
        out = calibrate_depth(
            image,
            low_percent=0.0,
            high_percent=100.0,
            smoothing_radius=2,
            smoothing_strength=1.0,
            edge_epsilon=0.001,
        )
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(out[0, 16, 14, 0]), 0.1)
        self.assertGreater(float(out[0, 16, 17, 0]), 0.9)


if __name__ == "__main__":
    unittest.main()
