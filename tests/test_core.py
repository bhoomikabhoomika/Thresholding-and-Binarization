import numpy as np
import pytest

from document_thresholding import binarize
from document_thresholding.validation import validate


def test_fixed_threshold_separates_pixels_at_boundary() -> None:
    image = np.array([[99, 100, 101, 200]], dtype=np.uint8)

    binary, used_threshold = binarize(image, method="fixed", threshold=100)

    np.testing.assert_array_equal(binary, [[0, 0, 255, 255]])
    assert used_threshold == 100


def test_otsu_finds_split_for_two_level_image() -> None:
    image = np.array([[30] * 8 + [220] * 8], dtype=np.uint8)

    binary, used_threshold = binarize(image, method="otsu")

    np.testing.assert_array_equal(binary, [[0] * 8 + [255] * 8])
    assert used_threshold == 30


def test_otsu_recovers_foreground_on_low_contrast_scan() -> None:
    image = np.full((100, 200), 210, dtype=np.uint8)
    image[20:30, 20:180] = 145

    binary, _ = binarize(image, method="otsu")

    np.testing.assert_array_equal(binary[20:30, 20:180], 0)
    np.testing.assert_array_equal(binary[:20], 255)


def test_synthetic_quality_matrix_meets_expected_foreground_accuracy() -> None:
    reports = validate(iterations=1, size=200)
    scores = {
        (str(report["scan"]), str(report["method"])): float(report["dark_iou"])
        for report in reports
    }

    assert scores[("clean", "fixed")] == 1.0
    assert scores[("noisy", "fixed")] == 1.0
    assert scores[("low-contrast", "fixed")] == 0.0
    assert all(
        scores[(scan, "otsu")] >= 0.98
        for scan in ("clean", "low-contrast", "noisy")
    )


@pytest.mark.parametrize(
    ("image", "method", "threshold"),
    [
        (np.array([], dtype=np.uint8), "fixed", 127),
        (np.zeros((2, 2, 3), dtype=np.uint8), "fixed", 127),
        (np.zeros((2, 2), dtype=np.float32), "fixed", 127),
        (np.zeros((2, 2), dtype=np.uint8), "adaptive", 127),
        (np.zeros((2, 2), dtype=np.uint8), "fixed", 256),
    ],
)
def test_invalid_inputs_are_rejected(
    image: np.ndarray, method: str, threshold: int
) -> None:
    with pytest.raises(ValueError):
        binarize(image, method=method, threshold=threshold)  # type: ignore[arg-type]