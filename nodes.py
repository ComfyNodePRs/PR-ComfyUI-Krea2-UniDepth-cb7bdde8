import logging

import torch
from typing_extensions import override

import comfy.model_management
import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

from .conditioning import REFERENCE_METHODS, apply_references
from .geometry import (
    DEPTH_MODES,
    DEPTH_POLARITIES,
    FIT_MODES,
    calibrate_depth,
    latent_pixel_size,
    prepare_reference_image,
)
from .lora_control import group_patches


K2References = io.Custom("KREA2_UNIDEPTH_REFERENCES")
MAX_RESOLUTION = 16384
_LORA_CACHE = {}


def _load_lora_state(lora_path):
    cached = _LORA_CACHE.get("entry")
    if cached is None or cached[0] != lora_path:
        state, metadata = comfy.utils.load_torch_file(
            lora_path, safe_load=True, return_metadata=True
        )
        cached = (lora_path, state, metadata)
        _LORA_CACHE.clear()
        _LORA_CACHE["entry"] = cached
    return cached[1], cached[2]


def _empty_krea2_latent(width, height, batch_size):
    if width % 16 or height % 16:
        raise ValueError(f"Krea2 width and height must be divisible by 16; got {width}x{height}")
    samples = torch.zeros(
        [batch_size, 16, 1, height // 8, width // 8],
        device=comfy.model_management.intermediate_device(),
        dtype=comfy.model_management.intermediate_dtype(),
    )
    return {"samples": samples, "downscale_ratio_spacial": 8}


def _normalize_target_latent(latent):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("Expected a LATENT dictionary containing 'samples'")
    samples = latent["samples"]
    latent = latent.copy()
    if samples.ndim == 4:
        latent["samples"] = samples.unsqueeze(2)
    elif samples.ndim != 5:
        raise ValueError(f"Krea2 target latent must be 4D or 5D, got shape {tuple(samples.shape)}")
    latent.setdefault("downscale_ratio_spacial", 8)
    return latent


def _reference_items(references):
    if references is None:
        return []
    if not isinstance(references, (tuple, list)):
        raise ValueError("Krea2 references must come from a Krea2 Reference Stack node")
    return list(references)


def _encode_reference_stack(vae, references, target_latent):
    width, height = latent_pixel_size(target_latent)
    images = []
    latents = []
    for reference in references:
        image = prepare_reference_image(
            reference["image"],
            width,
            height,
            reference["fit_mode"],
            reference["image_mode"],
            reference["pad_value"],
        )
        images.append(image)
        latents.append(vae.encode(image))
    return images, latents


class Krea2UniDepthReferenceStack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2UniDepthReferenceStack",
            display_name="Krea2-UniDepth Reference Stack",
            category="Krea2-UniDepth",
            description=(
                "Adds an image to an ordered Krea2 reference stack. Chain this node for any number "
                "of references; the first image becomes RoPE frame 1, the next frame 2, and so on."
            ),
            inputs=[
                io.Image.Input("image"),
                K2References.Input("references", optional=True),
                io.Combo.Input("fit_mode", options=list(FIT_MODES), default="center_crop"),
                io.Combo.Input(
                    "image_mode",
                    options=["rgb", *DEPTH_MODES],
                    default="rgb",
                ),
                io.Float.Input("pad_value", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
            ],
            outputs=[
                K2References.Output(display_name="references"),
                io.Int.Output(display_name="count"),
            ],
        )

    @classmethod
    def execute(cls, image, fit_mode, image_mode, pad_value, references=None):
        items = _reference_items(references)
        items.append(
            {
                "image": image,
                "fit_mode": fit_mode,
                "image_mode": image_mode,
                "pad_value": float(pad_value),
            }
        )
        return io.NodeOutput(tuple(items), len(items))


class Krea2UniDepthApplyReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2UniDepthApplyReferences",
            display_name="Krea2-UniDepth Apply References",
            category="Krea2-UniDepth",
            description=(
                "VAE-encodes an ordered reference stack at the target's exact pixel geometry and "
                "adds it to standard ComfyUI conditioning. Uses Krea2's native reference path; "
                "the diffusion model is not replaced or wrapped."
            ),
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Vae.Input("vae"),
                io.Latent.Input("target_latent"),
                K2References.Input("references"),
                io.Combo.Input(
                    "reference_mode",
                    options=list(REFERENCE_METHODS),
                    default="depth / clean t=0",
                ),
                io.Combo.Input(
                    "negative_policy",
                    options=["same reference", "positive only"],
                    default="same reference",
                ),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=0.99, step=0.01, advanced=True),
                io.Float.Input("end_percent", default=1.0, min=0.01, max=1.0, step=0.01, advanced=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="target_latent"),
                io.Image.Output(display_name="prepared_references"),
                io.Int.Output(display_name="reference_count"),
            ],
        )

    @classmethod
    def execute(
        cls,
        positive,
        negative,
        vae,
        target_latent,
        references,
        reference_mode,
        negative_policy,
        start_percent,
        end_percent,
    ):
        target_latent = _normalize_target_latent(target_latent)
        items = _reference_items(references)
        if not items:
            raise ValueError("Krea2 Apply References requires at least one stacked reference")
        images, latents = _encode_reference_stack(vae, items, target_latent)
        positive, negative = apply_references(
            positive,
            negative,
            latents,
            reference_mode,
            negative_policy,
            start_percent,
            end_percent,
        )
        return io.NodeOutput(positive, negative, target_latent, torch.cat(images, dim=0), len(latents))


class Krea2UniDepthConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2UniDepthConditioning",
            display_name="Krea2-UniDepth Conditioning",
            category="Krea2-UniDepth",
            description=(
                "Consumes a ready-made depth map, fits it to exact target geometry, VAE-encodes "
                "it as clean timestep-zero reference tokens, and creates the target latent. "
                "An optional image and reference stack are appended as native inference-time "
                "reference tokens. Calibration is built in and disabled by default."
            ),
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Vae.Input("vae"),
                io.Image.Input("depth_image"),
                io.Image.Input("image", optional=True),
                K2References.Input("references", optional=True),
                io.Int.Input("width", default=1024, min=16, max=MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=1024, min=16, max=MAX_RESOLUTION, step=16),
                io.Int.Input("batch_size", default=1, min=1, max=4096),
                io.Combo.Input("fit_mode", options=list(FIT_MODES), default="center_crop"),
                io.Combo.Input(
                    "negative_policy",
                    options=["same reference", "positive only"],
                    default="same reference",
                ),
                io.Latent.Input("target_latent", optional=True, advanced=True),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=0.99, step=0.01, advanced=True),
                io.Float.Input("end_percent", default=1.0, min=0.01, max=1.0, step=0.01, advanced=True),
                io.Float.Input("pad_value", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Boolean.Input("calibrate", default=False, advanced=True),
                io.Float.Input("low_percent", default=1.0, min=0.0, max=49.0, step=0.1, advanced=True),
                io.Float.Input("high_percent", default=99.0, min=51.0, max=100.0, step=0.1, advanced=True),
                io.Float.Input("gamma", default=1.0, min=0.1, max=4.0, step=0.05, advanced=True),
                io.Combo.Input("polarity", options=list(DEPTH_POLARITIES), default="keep", advanced=True),
                io.Int.Input("smoothing_radius", default=0, min=0, max=32, step=1, advanced=True),
                io.Float.Input("smoothing_strength", default=0.0, min=0.0, max=1.0, step=0.05, advanced=True),
                io.Float.Input("edge_epsilon", default=0.01, min=0.0001, max=0.25, step=0.001, advanced=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="target_latent"),
                io.Image.Output(display_name="prepared_depth"),
                io.Latent.Output(display_name="reference_latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        positive,
        negative,
        vae,
        depth_image,
        width,
        height,
        batch_size,
        fit_mode,
        negative_policy,
        start_percent,
        end_percent,
        pad_value,
        calibrate=False,
        low_percent=1.0,
        high_percent=99.0,
        gamma=1.0,
        polarity="keep",
        smoothing_radius=0,
        smoothing_strength=0.0,
        edge_epsilon=0.01,
        target_latent=None,
        image=None,
        references=None,
    ):
        if target_latent is None:
            target_latent = _empty_krea2_latent(width, height, batch_size)
        else:
            target_latent = _normalize_target_latent(target_latent)
        target_width, target_height = latent_pixel_size(target_latent)
        guide = calibrate_depth(
            depth_image, low_percent, high_percent, gamma, polarity,
            smoothing_radius, smoothing_strength, edge_epsilon,
        ) if calibrate else depth_image
        prepared = prepare_reference_image(
            guide,
            target_width,
            target_height,
            fit_mode,
            "rgb",
            pad_value,
        )
        reference = vae.encode(prepared)
        reference_latents = [reference]
        if image is not None:
            source_image = prepare_reference_image(
                image, target_width, target_height, fit_mode, "rgb", pad_value
            )
            reference_latents.append(vae.encode(source_image))
        items = _reference_items(references)
        if items:
            _, stacked_latents = _encode_reference_stack(vae, items, target_latent)
            reference_latents.extend(stacked_latents)
        positive, negative = apply_references(
            positive,
            negative,
            reference_latents,
            "depth / clean t=0",
            negative_policy,
            start_percent,
            end_percent,
        )
        return io.NodeOutput(
            positive,
            negative,
            target_latent,
            prepared,
            {"samples": reference, "downscale_ratio_spacial": 8},
        )


class Krea2UniDepthCalibrate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2UniDepthCalibrate",
            display_name="Krea2-UniDepth Calibrate Guide",
            category="Krea2-UniDepth",
            description=(
                "Calibrates a depth guide per image with percentile clipping, gamma, explicit "
                "polarity, and optional edge-preserving denoising. Geometry is unchanged."
            ),
            inputs=[
                io.Image.Input("depth_image"),
                io.Float.Input("low_percent", default=1.0, min=0.0, max=49.0, step=0.1),
                io.Float.Input("high_percent", default=99.0, min=51.0, max=100.0, step=0.1),
                io.Float.Input("gamma", default=1.0, min=0.1, max=4.0, step=0.05),
                io.Combo.Input("polarity", options=list(DEPTH_POLARITIES), default="keep"),
                io.Int.Input("smoothing_radius", default=0, min=0, max=32, step=1, advanced=True),
                io.Float.Input(
                    "smoothing_strength", default=0.0, min=0.0, max=1.0, step=0.05, advanced=True
                ),
                io.Float.Input(
                    "edge_epsilon", default=0.01, min=0.0001, max=0.25, step=0.001, advanced=True
                ),
            ],
            outputs=[io.Image.Output(display_name="calibrated_depth")],
        )

    @classmethod
    def execute(
        cls,
        depth_image,
        low_percent,
        high_percent,
        gamma,
        polarity,
        smoothing_radius,
        smoothing_strength,
        edge_epsilon,
    ):
        calibrated = calibrate_depth(
            depth_image,
            low_percent,
            high_percent,
            gamma,
            polarity,
            smoothing_radius,
            smoothing_strength,
            edge_epsilon,
        )
        return io.NodeOutput(calibrated)


class Krea2UniDepthLoRALoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Krea2UniDepthLoRALoader",
            display_name="Krea2-UniDepth Functional LoRA Loader",
            category="Krea2-UniDepth",
            description=(
                "Loads any LoRA compatible with the connected model through ComfyUI's native patcher, with independent "
                "strengths for early/middle/late blocks, text fusion, attention, and MLP adapters."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Float.Input("base_strength", default=1.0, min=-4.0, max=4.0, step=0.01),
                io.Float.Input("early_blocks", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("middle_blocks", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("late_blocks", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("text_fusion", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Float.Input("attention", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True),
                io.Float.Input("mlp", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True),
                io.Float.Input("other", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
                io.String.Output(display_name="patch_report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        lora_name,
        base_strength,
        early_blocks,
        middle_blocks,
        late_blocks,
        text_fusion,
        attention,
        mlp,
        other,
    ):
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        state, metadata = _load_lora_state(lora_path)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        converted = comfy.lora_convert.convert_lora(state)
        patches = comfy.lora.load_lora(converted, key_map, log_missing=True)
        if not patches:
            logging.warning(
                "Krea2-UniDepth: selected LoRA has no patches compatible with the connected model"
            )
            return io.NodeOutput(
                model.clone(),
                "0 adapters applied: the selected LoRA has no compatible model patches.",
            )

        section_strengths = {
            "early": early_blocks,
            "middle": middle_blocks,
            "late": late_blocks,
            "text_fusion": text_fusion,
            "other": 1.0,
        }
        component_strengths = {"attention": attention, "mlp": mlp, "other": other}
        buckets, counts, block_count = group_patches(
            patches,
            base_strength,
            section_strengths,
            component_strengths,
        )

        patched_model = model.clone()
        applied = set()
        for strength, bucket in buckets.items():
            applied.update(patched_model.add_patches(bucket, strength))
        if metadata:
            patched_model.set_attachments("lora_metadata", metadata)
        enabled = {key for bucket in buckets.values() for key in bucket}
        missed = enabled - applied
        for key in sorted(missed):
            logging.warning("Krea2-UniDepth LoRA patch not applied: %s", key)

        summary = ", ".join(
            f"{section}/{component}: {count}"
            for (section, component), count in sorted(counts.items())
        )
        report = (
            f"{len(applied)}/{len(patches)} adapters applied; {len(patches) - len(enabled)} disabled; "
            f"{block_count} image blocks detected. "
            f"{summary}"
        )
        return io.NodeOutput(patched_model, report)


class Krea2UniDepthExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            Krea2UniDepthLoRALoader,
            Krea2UniDepthCalibrate,
            Krea2UniDepthConditioning,
            Krea2UniDepthReferenceStack,
            Krea2UniDepthApplyReferences,
        ]
