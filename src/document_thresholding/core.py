"""Grayscale thresholding operations."""

from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

ThresholdMethod = Literal["fixed", "otsu"]
GrayscaleImage = NDArray[np.uint8]


def binarize(
    image: GrayscaleImage,
    method: ThresholdMethod = "otsu",
    threshold: int = 127,
) -> tuple[GrayscaleImage, float]:
    """Return a binary image and the threshold value used."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or image.size == 0:
        raise ValueError("image must be a non-empty 2D grayscale array")
    if image.dtype != np.uint8:
        raise ValueError("image must use uint8 pixel values")
    if method not in ("fixed", "otsu"):
        raise ValueError("method must be 'fixed' or 'otsu'")
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")

    threshold_type = cv2.THRESH_BINARY
    threshold_value = threshold
    if method == "otsu":
        threshold_type |= cv2.THRESH_OTSU
        threshold_value = 0

    used_threshold, binary = cv2.threshold(
        image, threshold_value, 255, threshold_type
    )
    return binary, used_threshold