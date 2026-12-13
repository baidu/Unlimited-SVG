def normalize_grayscale_depth(image):
    """Scale unsigned 16-bit grayscale to 8 bits before conversion to RGB."""
    if image.mode not in ("I;16", "I;16L", "I;16B", "I;16N"):
        return image

    samples = image.convert("I")
    # Apply the PNG transparency key at the original sample depth.
    key = samples.info.pop("transparency", None)
    levels = [(value + 128) // 257 for value in range(65536)]
    if key is not None:
        levels[key] = 255
    return samples.point(levels, mode="L")
