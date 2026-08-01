import re


_BLOCK_PATTERN = re.compile(r"(?:^|\.)blocks\.(\d+)(?:\.|$)")


def image_block_count(keys):
    indices = []
    for key in keys:
        if ".txtfusion." in key:
            continue
        match = _BLOCK_PATTERN.search(key)
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def section_for_key(key, block_count=28):
    if ".txtfusion." in key:
        return "text_fusion"
    match = _BLOCK_PATTERN.search(key)
    if not match or block_count <= 0:
        return "other"
    index = int(match.group(1))
    first_cut = block_count // 3
    second_cut = (block_count * 2) // 3
    if index < first_cut:
        return "early"
    if index < second_cut:
        return "middle"
    return "late"


def component_for_key(key):
    if ".attn." in key:
        return "attention"
    if ".mlp." in key:
        return "mlp"
    return "other"


def effective_strength(key, base_strength, section_strengths, component_strengths, block_count=28):
    section = section_for_key(key, block_count)
    component = component_for_key(key)
    return (
        float(base_strength)
        * float(section_strengths.get(section, 1.0))
        * float(component_strengths.get(component, 1.0))
    )


def group_patches(patches, base_strength, section_strengths, component_strengths):
    # Krea2 has 28 image blocks. Keeping that floor makes partial functional LoRAs
    # land in the same semantic thirds as full-coverage LoRAs.
    block_count = max(28, image_block_count(patches))
    buckets = {}
    counts = {}
    for key, patch in patches.items():
        section = section_for_key(key, block_count)
        component = component_for_key(key)
        strength = round(effective_strength(
            key,
            base_strength,
            section_strengths,
            component_strengths,
            block_count,
        ), 12)
        counts[(section, component)] = counts.get((section, component), 0) + 1
        if strength != 0.0:
            buckets.setdefault(strength, {})[key] = patch
    return buckets, counts, block_count
