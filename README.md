# Document Thresholding and Binarization

A small Python/OpenCV project for turning grayscale scans into binary images with either a fixed global threshold or Otsu's automatic threshold selection.

## Install

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

## Binarize a scan

Otsu's method is the default:

```powershell
document-threshold scan.png
```

Choose a fixed threshold and output path explicitly:

```powershell
document-threshold scan.png --method fixed --threshold 150 --output results\scan-binary.png
```

The command reads the source as grayscale and writes an 8-bit PNG containing only black and white pixels. If `--output` is omitted, it writes `<input>_<method>.png` beside the input. Otsu's selected threshold is printed to the console.

## Open the visual screen

```powershell
document-threshold-ui
```

Open `http://127.0.0.1:8000` in your browser. The screen opens with a sample scan. Use the sidebar to upload a scan, switch methods, adjust a fixed threshold, and download the binary PNG. Stop the local server with `Ctrl+C`.

## Test and validate

```powershell
python -m pytest
validate-binarization --iterations 5
```

The validation command creates deterministic synthetic document-like images at several quality levels. It checks that each method returns a binary image and produces identical pixels on repeated runs, then reports foreground intersection-over-union (IoU), median processing time, and throughput. Timings are informational because they vary by machine; no hardware-specific speed target is assumed.