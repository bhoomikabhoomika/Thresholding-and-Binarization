"""Command-line interface for binarizing scanned images."""

import argparse
from pathlib import Path

import cv2

from document_thresholding.core import ThresholdMethod, binarize


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Binarize a grayscale document scan.")
    parser.add_argument("input", type=Path, help="input image path")
    parser.add_argument(
        "--method",
        choices=("fixed", "otsu"),
        default="otsu",
        help="thresholding method (default: otsu)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=127,
        help="fixed threshold from 0 to 255 (used only with --method fixed)",
    )
    parser.add_argument("--output", type=Path, help="output image path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    image = cv2.imread(str(args.input), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise SystemExit(f"Could not read input image: {args.input}")

    method: ThresholdMethod = args.method
    try:
        binary, used_threshold = binarize(image, method, args.threshold)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    output_path = args.output or args.input.with_name(
        f"{args.input.stem}_{method}.png"
    )
    if not cv2.imwrite(str(output_path), binary):
        raise SystemExit(f"Could not write output image: {output_path}")

    print(f"Method: {method}; threshold: {used_threshold:g}; output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())