# Krea2-UniDepth validation record

Validated on 2026-08-01 against ComfyUI 0.29.2, commit `322122449c9d2ba8b8df1bb517364527dd0615f1`.

## Extension registration

ComfyUI's own V3 custom-node loader registered all six node IDs:

- `Krea2UniDepthLoRALoader`
- `Krea2UniDepthCalibrate`
- `Krea2UniDepthConditioning`
- `Krea2UniDepthReferenceStack`
- `Krea2UniDepthApplyReferences`
- `Krea2UniDepthGroundedPrompt`

Every custom node embedded in both example workflows was compared with the live registered input schema. All names and ordering match.

## Depth LoRA audit

Artifact: validated Krea2 functional depth adapter

- 512 BF16 tensors;
- 256 LoRA A/B module pairs;
- rank 128 throughout;
- all 28 Krea2 image-transformer blocks;
- both text-fusion layerwise blocks;
- both text-fusion refiner blocks.

All 256 adapters mapped through ComfyUI's current generic LoRA adapter loader and the Krea2-UniDepth grouping code:

| Section | Attention | MLP |
|---|---:|---:|
| Early blocks | 45 | 27 |
| Middle blocks | 45 | 27 |
| Late blocks | 50 | 30 |
| Text fusion | 20 | 12 |

With every control at `1.0`, all 256 patches share effective strength `1.0`, matching ordinary model-only LoRA application.

The A/B matrix dimensions were previously checked against both validated base files. All modules are shape-compatible with the FP8 base and native INT8 base.

## Calibration and geometry

Tests cover:

- per-image robust percentile clipping;
- gamma and polarity behavior;
- finite edge-preserving filtering with strong boundary retention;
- exact center-crop, letterbox, and stretch geometry;
- per-image legacy normalization;
- target-latent metadata and 4D-to-5D promotion.

The installed Qwen Image VAE encoded a 64x64 RGB guide on CPU to a finite latent shaped `[1,16,1,8,8]`. Krea2-UniDepth creates target and reference latents using that image-like 5D convention.

## Native reference path

A reduced Krea2 `SingleStreamDiT` instantiated from the active ComfyUI source completed finite forwards for both native methods:

- `index_timestep_zero` for clean depth references;
- `index` for shared-timestep edit references.

Both returned only the target prediction at its original shape.

## Automated suite

23 tests pass. In addition to calibration and grouping, they cover:

- positive/negative reference policy;
- exact conditioning-range scheduling;
- single and multi-reference VAE paths;
- explicit Qwen3-VL image templates;
- both native Krea2 reference modes.
- V3-safe module-level LoRA caching without locked-class mutation.

Both workflow JSON files parse, contain valid link graphs, and match current custom-node schemas. Python compilation and Git whitespace checks also pass.

## Empirical image-quality QA

No full-size sample was launched because the Desktop installation is actively in use and was intentionally left untouched. Interface correctness, adapter mapping, native forwards, VAE shape, and preprocessing behavior are validated; final image-quality presets still require fixed-seed A/B renders on the user's preferred depth maps.

Recommended first matrix:

1. FP8 Turbo, every LoRA control `1.0`, calibration 1/99, full reference range.
2. Compare gamma `0.8`, `1.0`, and `1.2` on the same seed.
3. Compare `end_percent` `0.65`, `0.8`, and `1.0`.
4. Only if structure remains weak, compare early/middle/late strengths one section at a time in 0.1 increments.
