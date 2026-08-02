# Krea2-UniDepth architecture

## Native conditioning boundary

The project prepares pixels, encodes references, attaches standard conditioning metadata, and optionally controls native LoRA patch strengths. It does not replace Krea2 execution.

```text
depth IMAGE + optional source IMAGE + optional reference stack
  -> optional robust depth calibration
  -> exact pixel-space fit to target geometry
  -> Qwen Image VAE
  -> ordered reference latent list (depth first, then image, then stack)
  -> CONDITIONING metadata
       reference_latents
       reference_latents_method
  -> native ComfyUI Krea2 model
```

Krea2 assigns frame 0 to target tokens and positive frame indices to references. `index_timestep_zero` uses clean-timestep modulation for depth references. `index` keeps reference tokens on the sampling timestep for edit LoRAs trained with that convention.

## Calibration

Calibration is deterministic and per image:

1. convert RGB input to luminance;
2. optionally apply a self-guided edge-preserving filter;
3. compute low/high quantiles and clip outliers;
4. normalize the useful range;
5. apply gamma and explicit polarity;
6. replicate to neutral RGB for the VAE.

The guided filter uses local mean and variance rather than an ordinary blur, reducing isolated noise while retaining strong depth boundaries. It is optional and disabled by default.

## Section-aware LoRA patching

The loader uses current ComfyUI APIs to map the LoRA, clone the model patcher, and add adapters. It groups mapped patches by their effective scalar:

```text
effective = base × section × component
```

Image blocks are split dynamically into thirds after detecting the highest mapped block index. Text-fusion adapters form a separate section. Attention, MLP, and other modules form component groups. Values of `1.0` exactly preserve ordinary model-only loader strength.

The supplied depth LoRA maps to 28 image blocks and four text-fusion blocks, with distinct attention and MLP projections. The loader reports applied/mapped adapter counts instead of silently presenting controls that did not map.

## Why the model forward remains native

Current Krea2 already handles multiple reference latents, 4D and 5D inputs, batch repetition, 3-axis frame IDs, clean reference modulation, target-only prediction output, memory estimation, wrappers, and quantized operations. Duplicating that path would create version drift and weaker composition with ComfyUI.

## Exact scheduling

Reference start/end control is represented by ordinary ComfyUI conditioning intervals. Outside the interval, original conditioning is active and reference metadata is absent. No approximate attention state is reused.

## Precision policy

FP8 is recommended. Native INT8 is the supported floor for functional depth and edit paths. Lower tiers are outside the correctness target because quantization error can overwhelm low-rank updates and reference-token attention.

## Independent implementation

Krea2-UniDepth is independently implemented against ComfyUI's public extension and conditioning interfaces. Its focused V3 nodes use typed data, native conditioning, exact geometry, and native model patching. No third-party custom-node source is vendored or required.
