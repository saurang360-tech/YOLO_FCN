import numpy as np
import pytest

from augmentation import augment_sample, validate_augmentation


def sample():
    return {
        "image": np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6) / 72,
        "boxes": np.array([[1, 0, 3, 2], [0, 1, 6, 4]], dtype=np.float32),
        "labels": np.array([1, 2]),
        "image_id": "example",
    }


def test_horizontal_flip_moves_boxes_without_changing_cached_sample():
    original = sample()
    original_image = original["image"].copy()
    original_boxes = original["boxes"].copy()
    augmented = augment_sample(original, {"horizontal_flip_prob": 1}, np.random.default_rng(1))
    np.testing.assert_array_equal(augmented["image"], original_image[:, :, ::-1])
    np.testing.assert_array_equal(augmented["boxes"], [[3, 0, 5, 2], [0, 1, 6, 4]])
    np.testing.assert_array_equal(augmented["labels"], original["labels"])
    np.testing.assert_array_equal(original["image"], original_image)
    np.testing.assert_array_equal(original["boxes"], original_boxes)


def test_color_jitter_is_seeded_and_keeps_boxes_and_pixels_valid():
    original = sample()
    settings = {"brightness": 0.15, "contrast": 0.15, "saturation": 0.1}
    first = augment_sample(original, settings, np.random.default_rng(42))
    second = augment_sample(original, settings, np.random.default_rng(42))
    np.testing.assert_array_equal(first["image"], second["image"])
    np.testing.assert_array_equal(first["boxes"], original["boxes"])
    assert first["image"].dtype == np.float32
    assert first["image"].min() >= 0 and first["image"].max() <= 1
    assert not np.array_equal(first["image"], original["image"])


@pytest.mark.parametrize("config", [
    {"horizontal_flip_prob": 1.2}, {"brightness": -0.1},
    {"contrast": float("nan")}, {"saturation": True}, {"rotation": 5},
])
def test_invalid_augmentation_settings_fail_fast(config):
    with pytest.raises(ValueError):
        validate_augmentation(config)
