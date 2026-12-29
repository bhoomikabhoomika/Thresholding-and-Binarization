"""Local browser interface for document thresholding."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from document_thresholding.core import binarize

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class ThresholdRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        page = files("document_thresholding").joinpath("static/index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self) -> None:
        request = urlparse(self.path)
        if request.path != "/api/binarize":
            self.send_error(404)
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
                raise ValueError("Image must be smaller than 20 MB.")
            image_bytes = self.rfile.read(content_length)
            encoded = np.frombuffer(image_bytes, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Could not read this image format.")

            options = parse_qs(request.query)
            method = options.get("method", ["otsu"])[0]
            threshold = int(options.get("threshold", ["127"])[0])
            binary, used_threshold = binarize(image, method, threshold)
            success, result = cv2.imencode(".png", binary)
            if not success:
                raise ValueError("Could not encode the binarized result.")

            response = json.dumps(
                {
                    "image": __import__("base64").b64encode(result).decode("ascii"),
                    "threshold": used_threshold,
                    "dark_percent": float(np.count_nonzero(binary == 0) / binary.size * 100),
                    "width": int(binary.shape[1]),
                    "height": int(binary.shape[0]),
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)
        except (ValueError, cv2.error) as error:
            self._send_json_error(str(error))

    def _send_json_error(self, message: str) -> None:
        response = json.dumps({"error": message}).encode("utf-8")
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format_string: str, *args: object) -> None:
        print(f"{self.address_string()} - {format_string % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the document thresholding screen.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ThresholdRequestHandler)
    print(f"Threshold Lab is running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Threshold Lab.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()