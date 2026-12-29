"""Repeatability and throughput checks using synthetic scan-like images."""

import argparse
import time

import cv2
import numpy as np
from numpy.typing import NDArray

from document_thresholding.core import ThresholdMethod, binarize


def _synthetic_scans(
    size: int,
) -> dict[str, tuple[NDArray[np.uint8], NDArray[np.bool_]]]:
    height = size
    width = size
    clean = np.full((height, width), 245, dtype=np.uint8)
    for row in range(40, height - 20, 50):
        cv2.rectangle(clean, (30, row), (width - 30, row + 5), 35, -1)
    clean_foreground = clean < 128

    low_contrast = np.full((height, width), 210, dtype=np.uint8)
    for row in range(40, height - 20, 50):
        cv2.rectangle(low_contrast, (30, row), (width - 30, row + 5), 145, -1)
    low_contrast_foreground = low_contrast < 200

    rng = np.random.default_rng(2026)
    noisy = np.clip(
        clean.astype(np.int16) + rng.normal(0, 12, clean.shape), 0, 255
    ).astype(np.uint8)
    return {
        "clean": (clean, clean_foreground),
        "low-contrast": (low_contrast, low_contrast_foreground),
        "noisy": (noisy, clean_foreground),
    }


def validate(iterations: int = 5, size: int = 1200) -> list[dict[str, float | str]]:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if size < 100:
        raise ValueError("size must be at least 100 pixels")

    reports: list[dict[str, float | str]] = []
    methods: tuple[ThresholdMethod, ...] = ("fixed", "otsu")
    for scan_name, (image, expected_foreground) in _synthetic_scans(size).items():
        for method in methods:
            durations: list[float] = []
            reference: NDArray[np.uint8] | None = None
            used_threshold = 0.0
            for _ in range(iterations):
                started = time.perf_counter()
                output, used_threshold = binarize(image, method)
                durations.append(time.perf_counter() - started)
                if not np.isin(output, (0, 255)).all():
                    raise AssertionError(f"{scan_name}/{method} output is not binary")
                if reference is not None and not np.array_equal(reference, output):
                    raise AssertionError(f"{scan_name}/{method} output is not repeatable")
                reference = output

            median_seconds = float(np.median(durations))
            actual_foreground = reference == 0
            intersection = np.count_nonzero(actual_foreground & expected_foreground)
            union = np.count_nonzero(actual_foreground | expected_foreground)
            reports.append(
                {
                    "scan": scan_name,
                    "method": method,
                    "threshold": used_threshold,
                    "dark_iou": intersection / union if union else 1.0,
                    "median_ms": median_seconds * 1000,
                    "megapixels_per_second": image.size / median_seconds / 1_000_000,
                }
            )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--size", type=int, default=1200)
    args = parser.parse_args()

    print("scan,method,threshold,dark_iou,median_ms,megapixels_per_second")
    for report in validate(args.iterations, args.size):
        print(
            f"{report['scan']},{report['method']},{report['threshold']:.0f},"
            f"{report['dark_iou']:.4f},"
            f"{report['median_ms']:.3f},{report['megapixels_per_second']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())