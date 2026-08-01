import torch
import torch.nn.functional as F


DEPTH_MODES = (
    "depth_grayscale",
    "depth_normalize",
    "depth_invert",
    "depth_normalize_invert",
)
FIT_MODES = ("center_crop", "letterbox", "stretch")
DEPTH_POLARITIES = ("keep", "invert")


def _as_rgb(image):
    if not torch.is_tensor(image) or image.ndim != 4:
        raise ValueError(f"Expected an IMAGE tensor shaped [B,H,W,C], got {type(image).__name__}")
    if image.shape[-1] == 1:
        image = image.repeat(1, 1, 1, 3)
    elif image.shape[-1] < 3:
        raise ValueError(f"Expected at least one image channel, got shape {tuple(image.shape)}")
    return image[..., :3].float().clamp(0.0, 1.0)


def _depth_image(image, mode):
    gray = 0.2126 * image[..., 0:1] + 0.7152 * image[..., 1:2] + 0.0722 * image[..., 2:3]
    if mode in ("depth_normalize", "depth_normalize_invert"):
        flat = gray.flatten(1)
        low = flat.amin(dim=1).view(-1, 1, 1, 1)
        high = flat.amax(dim=1).view(-1, 1, 1, 1)
        span = high - low
        gray = torch.where(span > 1e-6, (gray - low) / span.clamp_min(1e-6), gray)
    if mode in ("depth_invert", "depth_normalize_invert"):
        gray = 1.0 - gray
    return gray.repeat(1, 1, 1, 3)


def _box_filter(image, radius):
    if radius <= 0:
        return image
    kernel = radius * 2 + 1
    padded = F.pad(image, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=kernel, stride=1)


def _guided_filter(gray, radius, epsilon):
    """Fast self-guided filter for [B,1,H,W] depth maps."""
    if radius <= 0:
        return gray
    mean_i = _box_filter(gray, radius)
    corr_i = _box_filter(gray * gray, radius)
    variance = (corr_i - mean_i * mean_i).clamp_min(0.0)
    a = variance / (variance + float(epsilon))
    b = mean_i - a * mean_i
    return _box_filter(a, radius) * gray + _box_filter(b, radius)


def calibrate_depth(
    image,
    low_percent=1.0,
    high_percent=99.0,
    gamma=1.0,
    polarity="keep",
    smoothing_radius=0,
    smoothing_strength=0.0,
    edge_epsilon=0.01,
):
    """Robustly calibrate depth contrast per image without changing geometry."""
    image = _as_rgb(image)
    if polarity not in DEPTH_POLARITIES:
        raise ValueError(f"Unknown depth polarity: {polarity}")
    if not 0.0 <= low_percent < high_percent <= 100.0:
        raise ValueError("Depth percentiles must satisfy 0 <= low < high <= 100")
    if gamma <= 0.0:
        raise ValueError("Depth gamma must be greater than zero")
    if smoothing_radius < 0:
        raise ValueError("Depth smoothing radius cannot be negative")
    if not 0.0 <= smoothing_strength <= 1.0:
        raise ValueError("Depth smoothing strength must be between 0 and 1")
    if edge_epsilon <= 0.0:
        raise ValueError("Depth edge epsilon must be greater than zero")

    gray = 0.2126 * image[..., 0:1] + 0.7152 * image[..., 1:2] + 0.0722 * image[..., 2:3]
    channels_first = gray.movedim(-1, 1)
    filtered = _guided_filter(channels_first, int(smoothing_radius), float(edge_epsilon))
    gray = torch.lerp(channels_first, filtered, float(smoothing_strength)).movedim(1, -1)

    flat = gray.flatten(1)
    low = torch.quantile(flat, float(low_percent) / 100.0, dim=1).view(-1, 1, 1, 1)
    high = torch.quantile(flat, float(high_percent) / 100.0, dim=1).view(-1, 1, 1, 1)
    span = high - low
    normalized = ((gray - low) / span.clamp_min(1e-6)).clamp(0.0, 1.0)
    gray = torch.where(span > 1e-6, normalized, gray.clamp(0.0, 1.0))
    gray = gray.pow(float(gamma))
    if polarity == "invert":
        gray = 1.0 - gray
    return gray.repeat(1, 1, 1, 3).clamp(0.0, 1.0)


def convert_image(image, image_mode):
    image = _as_rgb(image)
    if image_mode == "rgb":
        return image
    if image_mode not in DEPTH_MODES:
        raise ValueError(f"Unknown image mode: {image_mode}")
    return _depth_image(image, image_mode)


def _resize(image, height, width):
    if image.shape[1:3] == (height, width):
        return image
    channels_first = image.movedim(-1, 1)
    resized = F.interpolate(
        channels_first,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return resized.movedim(1, -1)


def fit_image(image, width, height, fit_mode="center_crop", pad_value=0.0):
    if fit_mode not in FIT_MODES:
        raise ValueError(f"Unknown fit mode: {fit_mode}")
    if width < 16 or height < 16:
        raise ValueError(f"Target size must be at least 16x16, got {width}x{height}")

    source_height, source_width = image.shape[1:3]
    if fit_mode == "stretch":
        return _resize(image, height, width)

    scale = (
        max(width / source_width, height / source_height)
        if fit_mode == "center_crop"
        else min(width / source_width, height / source_height)
    )
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    if fit_mode == "center_crop":
        resized_width = max(width, resized_width)
        resized_height = max(height, resized_height)
    else:
        resized_width = min(width, resized_width)
        resized_height = min(height, resized_height)
    resized = _resize(image, resized_height, resized_width)

    if fit_mode == "center_crop":
        x = max(0, (resized_width - width) // 2)
        y = max(0, (resized_height - height) // 2)
        return resized[:, y:y + height, x:x + width, :]

    canvas = torch.full(
        (resized.shape[0], height, width, 3),
        float(pad_value),
        dtype=resized.dtype,
        device=resized.device,
    )
    x = max(0, (width - resized_width) // 2)
    y = max(0, (height - resized_height) // 2)
    canvas[:, y:y + resized_height, x:x + resized_width, :] = resized
    return canvas


def prepare_reference_image(image, width, height, fit_mode, image_mode, pad_value=0.0):
    converted = convert_image(image, image_mode)
    return fit_image(converted, int(width), int(height), fit_mode, pad_value).clamp(0.0, 1.0)


def latent_pixel_size(latent):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("Expected a LATENT dictionary containing 'samples'")
    samples = latent["samples"]
    if not torch.is_tensor(samples) or samples.ndim < 4:
        raise ValueError(f"Invalid latent samples shape: {getattr(samples, 'shape', None)}")

    ratio = latent.get("downscale_ratio_spacial", 8)
    if isinstance(ratio, (tuple, list)):
        ratio_h, ratio_w = ratio[-2], ratio[-1]
    else:
        ratio_h = ratio_w = ratio
    return int(samples.shape[-1] * ratio_w), int(samples.shape[-2] * ratio_h)


def cap_longest_edge(image, longest_edge):
    image = _as_rgb(image)
    if longest_edge <= 0:
        return image
    height, width = image.shape[1:3]
    if max(height, width) <= longest_edge:
        return image
    scale = float(longest_edge) / max(height, width)
    return _resize(image, max(1, round(height * scale)), max(1, round(width * scale)))
