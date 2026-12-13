"""Deterministic, box-aware augmentation for normalized CHW training samples."""

import numpy as np


FIELDS = ("horizontal_flip_prob", "rotation_prob", "brightness", "contrast", "saturation")


def validate_augmentation(config):
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) - set(FIELDS):
        raise ValueError(f"augmentation must be an object with only: {', '.join(FIELDS)}")
    for name in FIELDS:
        value = config.get(name, 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"augmentation.{name} must be a finite number between 0 and 1")
    return config


def augment_sample(sample, config, rng):
    """Return a transformed copy; never modify the decoded/cached sample."""
    if not config:
        return sample
    flip = rng.random() < config.get("horizontal_flip_prob", 0)
    rotate = rng.random() < config.get("rotation_prob", 0)
    brightness = config.get("brightness", 0)
    contrast = config.get("contrast", 0)
    saturation = config.get("saturation", 0)
    if not flip and not rotate and not (brightness or contrast or saturation):
        return sample

    image = np.asarray(sample["image"], dtype=np.float32).copy()
    transformed = dict(sample)
    boxes = np.asarray(sample["boxes"], dtype=np.float32).copy()
    if flip:
        image = image[:, :, ::-1].copy()
        width = image.shape[2]
        old_left = boxes[:, 0].copy()
        boxes[:, 0] = width - boxes[:, 2]
        boxes[:, 2] = width - old_left
    if rotate:
        turns = int(rng.integers(1, 4))  # Counterclockwise: 90, 180, or 270 degrees.
        for _ in range(turns):
            width = image.shape[2]
            image = np.rot90(image, axes=(1, 2)).copy()
            old_left = boxes[:, 0].copy()
            old_right = boxes[:, 2].copy()
            boxes[:, 0] = boxes[:, 1]
            boxes[:, 2] = boxes[:, 3]
            boxes[:, 1] = width - old_right
            boxes[:, 3] = width - old_left
    if flip or rotate:
        transformed["boxes"] = boxes
    if contrast:
        factor = np.float32(rng.uniform(1 - contrast, 1 + contrast))
        image = (image - np.float32(0.5)) * factor + np.float32(0.5)
    if saturation:
        factor = np.float32(rng.uniform(1 - saturation, 1 + saturation))
        gray = (image[0] * np.float32(0.299) + image[1] * np.float32(0.587)
                + image[2] * np.float32(0.114))
        image = gray[None, :, :] + (image - gray[None, :, :]) * factor
    if brightness:
        factor = np.float32(rng.uniform(1 - brightness, 1 + brightness))
        image *= factor
    transformed["image"] = np.clip(image, 0, 1).astype(np.float32, copy=False)
    return transformed
