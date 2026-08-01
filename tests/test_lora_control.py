import unittest

from ..lora_control import component_for_key, group_patches, section_for_key


class LoRAControlTests(unittest.TestCase):
    def test_krea2_sections_cover_28_blocks(self):
        self.assertEqual(section_for_key("diffusion_model.blocks.0.attn.wq.weight", 28), "early")
        self.assertEqual(section_for_key("diffusion_model.blocks.10.attn.wq.weight", 28), "middle")
        self.assertEqual(section_for_key("diffusion_model.blocks.27.mlp.up.weight", 28), "late")
        self.assertEqual(
            section_for_key("diffusion_model.txtfusion.refiner_blocks.1.attn.wq.weight", 28),
            "text_fusion",
        )

    def test_attention_and_mlp_classification(self):
        self.assertEqual(component_for_key("diffusion_model.blocks.0.attn.wq.weight"), "attention")
        self.assertEqual(component_for_key("diffusion_model.blocks.0.mlp.up.weight"), "mlp")

    def test_grouping_multiplies_section_and_component_controls(self):
        patches = {
            "diffusion_model.blocks.0.attn.wq.weight": object(),
            "diffusion_model.blocks.10.mlp.up.weight": object(),
            "diffusion_model.blocks.27.attn.wo.weight": object(),
            "diffusion_model.txtfusion.layerwise_blocks.0.mlp.down.weight": object(),
        }
        sections = {"early": 0.5, "middle": 1.0, "late": 1.5, "text_fusion": 0.75, "other": 1.0}
        components = {"attention": 0.8, "mlp": 1.2, "other": 1.0}
        buckets, counts, block_count = group_patches(patches, 1.0, sections, components)
        self.assertEqual(block_count, 28)
        self.assertIn(0.4, buckets)
        self.assertIn(1.2, buckets)
        self.assertIn(0.9, buckets)
        self.assertEqual(sum(counts.values()), 4)

    def test_zero_strength_omits_patch_but_keeps_report_count(self):
        patches = {"diffusion_model.blocks.0.attn.wq.weight": object()}
        sections = {"early": 0.0}
        components = {"attention": 1.0}
        buckets, counts, _ = group_patches(patches, 1.0, sections, components)
        self.assertEqual(buckets, {})
        self.assertEqual(sum(counts.values()), 1)


if __name__ == "__main__":
    unittest.main()
