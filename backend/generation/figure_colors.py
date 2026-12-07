"""Small, position-labelled measurements for explicit questions about background color."""

from colorsys import rgb_to_hsv
import re
from statistics import median

from PIL import Image, ImageStat

_BACKGROUND = re.compile(r"\bbackground\b", re.I)
_COLOR = re.compile(r"\bcolou?rs?\b", re.I)
_OVERALL = re.compile(r"\b(?:overall|on average|predominantly|as a whole|average|mean)\b", re.I)
_BRIGHTNESS = re.compile(r"\b(?:lighter|darker|brighter|dimmer|brightness|lightness|luminance|intensity)\b", re.I)
_POSITIONS = {
    "upper left": (0.08, 0.08),
    "upper right": (0.92, 0.08),
    "lower left": (0.08, 0.92),
    "lower right": (0.92, 0.92),
}
_HUES = (
    (15, "red"),
    (40, "orange"),
    (65, "yellow"),
    (155, "green"),
    (180, "turquoise"),
    (195, "cyan"),
    (252, "blue"),
    (290, "purple"),
    (335, "magenta"),
    (360, "red"),
)


def _color(rgb):
    h, saturation, value = rgb_to_hsv(*(v / 255 for v in rgb))
    if value < 0.13:
        return "black"
    if saturation < 0.14:
        return "white" if value > 0.90 else "gray"
    return next(name for end, name in _HUES if h * 360 < end)


def add_brightness_comparison(question, images, locations):
    """Add comparable whole-picture luma readings to an explicitly global appearance question."""
    if len(images) != 2 or not _BRIGHTNESS.search(question) or not _OVERALL.search(question):
        return ""
    values = []
    for path in images:
        try:
            with Image.open(path, formats=["JPEG"]) as image:
                if min(image.size) < 16 or max(image.size) > 1440:
                    return ""
                image.draft("L", (96, 96))
                with image.convert("L") as gray:
                    values.append(round(ImageStat.Stat(gray).mean[0], 1))
        except (OSError, ValueError, Image.DecompressionBombError):
            return ""
    for location, value in zip(locations, values, strict=True):
        location["mean_image_luma_0_to_255"] = value
    return (
        " Each attachment has its measured whole-image mean luma on the same scale, from black (0) "
        "to white (255). For overall brightness, identify the higher reading with its own attachment "
        "and printed caption. For an individual object or region, use the actual pixels of that region."
    )


def add_edge_measurements(question, images, locations):
    if not (_BACKGROUND.search(question) and _COLOR.search(question)):
        return ""
    for path, location in zip(images, locations, strict=True):
        try:
            with Image.open(path, formats=["JPEG"]) as image:
                if min(image.size) < 32 or max(image.size) > 1440:
                    continue
                image.draft("RGB", (48, 48))
                with image.convert("RGB").resize((49, 49), Image.Resampling.BOX) as thumbnail:
                    samples = {}
                    for region, (x, y) in _POSITIONS.items():
                        cx, cy = round(x * 48), round(y * 48)
                        colors = [
                            thumbnail.getpixel((cx + dx, cy + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                        ]
                        rgb = tuple(int(median(channel)) for channel in zip(*colors))
                        samples[region] = f"{_color(rgb)} #{bytes(rgb).hex()}"
                    location["near_corner_color_samples"] = samples
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    if not any("near_corner_color_samples" in loc for loc in locations):
        return ""
    return (
        " Color names beside the sRGB samples describe small measured regions of each original. "
        "Read the actual image to distinguish its background, frame and subject. Describe clearly visible "
        "changes of background color across the requested image."
    )
