# Krea2-UniDepth

Krea2-UniDepth is a clean-room ComfyUI implementation for functional Krea2 depth LoRAs and reference-image editing. It uses the native Krea2 reference-token path in current ComfyUI and adds inference controls designed specifically for depth fidelity.

It does not replace the Krea2 forward pass. ComfyUI remains responsible for model execution, quantized operations, attention, memory management, LoRA patching, and offloading.

## What is improved without training

The learned capability inside a LoRA cannot be expanded without training, but its usable result can be improved by presenting a cleaner signal and applying its adapters more selectively. Krea2-UniDepth adds:

- robust per-image percentile calibration, so a few outliers do not flatten the useful depth range;
- gamma and explicit near/far polarity control;
- optional edge-preserving denoising before VAE encoding;
- exact target-size fitting in pixel space, with no latent interpolation;
- independent LoRA strengths for early, middle, late, and text-fusion sections;
- independent attention and MLP adapter strengths;
- exact conditioning start/end ranges;
- optional Qwen3-VL grounding alongside VAE reference tokens;
- ordered multi-reference edit conditioning.

All LoRA section controls at `1.0` reproduce the ordinary native model-only LoRA application. This is the correct baseline before tuning.

## Requirements

- ComfyUI 0.29.2 or newer with native Krea2 reference-latent support.
- Krea2 FP8 base weights are recommended.
- Native Krea2 INT8 base weights are the supported minimum for depth and edit functions.
- Krea2 CLIP loaded with type `krea2` and a complete Qwen3-VL 4B text encoder.
- Qwen Image VAE.
- A compatible functional Krea2 LoRA.

No additional Python packages are required.

Version 0.2.1 stores the large LoRA file cache at module scope, which is compatible with ComfyUI's locked V3 node clones.

The validated functional depth adapter contains 512 BF16 LoRA tensors, rank 128, and covers all 28 Krea2 image-transformer blocks plus both layerwise and both refiner text-fusion blocks.

## Installation

Copy this folder to:

```text
ComfyUI/custom_nodes/ComfyUI-Krea2-UniDepth
```

Restart ComfyUI. Six nodes appear in the `Krea2-UniDepth` category.

## Recommended depth workflow

```text
UNETLoader (Krea2 FP8 recommended)
  -> Krea2-UniDepth Functional LoRA Loader
  -> KSampler.model

LoadImage (depth map)
  -> Krea2-UniDepth Calibrate Guide
  -> Krea2-UniDepth Conditioning.depth_image

CLIPLoader (type: krea2)
  -> Krea2-UniDepth Grounded Prompt
  -> Krea2-UniDepth Conditioning
  -> KSampler positive / negative / latent_image
```

Use the calibrated guide for both grounded prompting and depth conditioning. The depth-conditioning node VAE-encodes it at the target's exact dimensions and attaches it as clean timestep-zero reference tokens.

Suggested Turbo baseline:

- 8 steps, CFG 1, Euler, simple scheduler;
- LoRA base and every section/component strength at `1.0`;
- calibration at 1st/99th percentiles, gamma `1.0`, polarity `keep`;
- smoothing disabled initially;
- reference range `0.0-1.0`.

## Tuning order

Change one family at a time on a fixed seed.

1. Confirm polarity. If depth appears reversed, use `invert` in the calibration node.
2. Adjust percentile clipping. Try 0.5/99.5 for gentle calibration or 2/98 for stronger contrast recovery.
3. Adjust gamma. Below `1.0` lifts darker depth levels; above `1.0` suppresses them.
4. For noisy or banded maps, try smoothing radius 2-4, strength 0.25-0.5, epsilon 0.005-0.02.
5. Adjust `end_percent` in Depth Conditioning. A range around 0.65-0.85 can preserve structure while allowing more late texture freedom.
6. Only then tune LoRA sections in small steps, normally 0.05-0.15.

Layer controls are multipliers, not separate LoRAs. Effective strength is:

```text
base_strength × section_strength × component_strength
```

For example, base `1.0`, early `1.1`, and attention `0.9` applies early attention adapters at `0.99`.

## Geometry

- `center_crop`: preserves aspect ratio, fills the target, then crops centrally. Recommended default.
- `letterbox`: preserves the full map and pads to the target aspect ratio.
- `stretch`: forces the map to target geometry. Use only when aspect ratios are already close or distortion is intentional.

If `target_latent` is connected, it determines output geometry. Otherwise Krea2-UniDepth creates a native image-like Krea2 latent shaped `B,C,1,H,W`. Connected 4D latents are promoted automatically.

### Empirical depth outpainting

Krea2-UniDepth can also produce useful prompt-led outpainting without a dedicated positional outpainting path. A confirmed starting recipe is:

- set the UniDepth LoRA strength to `0.9`;
- add padding around the depth guide to create unconstrained canvas; `letterbox` is one convenient option, but other padding methods are also expected to work;
- prompt the complete intended scene and make the continuation spatially coherent with the known composition.

The padded area gives the model unconstrained canvas beyond the preserved depth composition, while the reduced LoRA strength leaves more freedom for prompt-driven continuation. This is an empirical behavior rather than registered or mask-aware outpainting, so consistency still depends on the source composition, padding method and direction, prompt, and seed.

## Native edit mode

The same package supports functional edit LoRAs:

```text
LoadImage -> Krea2-UniDepth Reference Stack
          -> Krea2-UniDepth Apply References

Krea2-UniDepth Grounded Prompt -> Apply References
EmptySD3LatentImage -----------> Apply References.target_latent
VAELoader ---------------------> Apply References.vae
```

Select `edit / shared timestep` when the edit LoRA was trained with the source reference on the live diffusion timestep. Select `depth / clean t=0` for depth-style functional LoRAs trained with clean reference tokens.

The stack is ordered and chainable. Reference one receives frame index 1, reference two receives frame index 2, and so on. References are fitted and encoded independently at the final target geometry.

## Nodes

- **Krea2-UniDepth Functional LoRA Loader** — native ComfyUI model cloning and patching with section/component multipliers and a patch report.
- **Krea2-UniDepth Calibrate Guide** — robust contrast, gamma, polarity, and edge-preserving smoothing.
- **Krea2-UniDepth Conditioning** — exact geometry, VAE encode, clean timestep-zero reference conditioning, and target latent creation.
- **Krea2-UniDepth Reference Stack** — typed ordered references for edit workflows.
- **Krea2-UniDepth Apply References** — native clean- or shared-timestep reference application.
- **Krea2-UniDepth Grounded Prompt** — positive and negative Qwen3-VL grounding with explicit Krea2 image placeholders.

## Example workflows

- `workflows/krea2_unidepth_depth.json`
- `workflows/krea2_unidepth_edit.json`

The depth example is pre-wired through calibration and the section-aware LoRA loader. Model dropdown values reflect the validation machine; select equivalent files if your configured names differ.

## Testing

From the ComfyUI root:

```powershell
$env:PYTHONPATH = (Get-Location).Path
& .\.venv\Scripts\python.exe <project>\tests\run.py
```

## License

Krea2-UniDepth code, documentation, tests, and workflows are licensed under the Apache License 2.0. Model weights are not distributed by this repository and retain their respective licenses.
