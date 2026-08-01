import node_helpers


REFERENCE_METHODS = {
    "depth / clean t=0": "index_timestep_zero",
    "edit / shared timestep": "index",
}


def _set_window(conditioning, reference_latents, method, start_percent, end_percent):
    values = {
        "reference_latents": list(reference_latents),
        "reference_latents_method": method,
    }
    if start_percent <= 0.0 and end_percent >= 1.0:
        return node_helpers.conditioning_set_values(conditioning, values)
    return node_helpers.conditioning_set_values_with_timestep_range(
        conditioning,
        values,
        start_percent=start_percent,
        end_percent=end_percent,
    )


def apply_references(
    positive,
    negative,
    reference_latents,
    reference_mode,
    negative_policy,
    start_percent=0.0,
    end_percent=1.0,
):
    if not reference_latents:
        raise ValueError("At least one reference latent is required")
    if reference_mode not in REFERENCE_METHODS:
        raise ValueError(f"Unknown reference mode: {reference_mode}")
    if not 0.0 <= start_percent < end_percent <= 1.0:
        raise ValueError(
            f"Reference window must satisfy 0 <= start < end <= 1; got {start_percent}, {end_percent}"
        )

    method = REFERENCE_METHODS[reference_mode]
    positive_out = _set_window(positive, reference_latents, method, start_percent, end_percent)
    if negative_policy == "same reference":
        negative_out = _set_window(negative, reference_latents, method, start_percent, end_percent)
    elif negative_policy == "positive only":
        negative_out = negative
    else:
        raise ValueError(f"Unknown negative policy: {negative_policy}")
    return positive_out, negative_out
