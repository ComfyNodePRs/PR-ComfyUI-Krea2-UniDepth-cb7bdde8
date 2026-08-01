from .nodes import Krea2UniDepthExtension


async def comfy_entrypoint() -> Krea2UniDepthExtension:
    return Krea2UniDepthExtension()
