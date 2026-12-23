"""Safe image intake: size limits and format checks before any decoder runs."""

from __future__ import annotations

import struct

import cv2
import numpy as np

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000


class ImageRejected(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def peek_size(data: bytes) -> tuple[int, int]:
    """Width and height read from the file header, without decoding pixels. PNG and JPEG only."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7 or marker == 0xFF:
                i += 1 if marker == 0xFF else 2
                continue
            seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            i += 2 + seg_len
        raise ImageRejected("could not read the JPEG header")
    raise ImageRejected("only PNG and JPEG images are accepted", 415)


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise ImageRejected(f"image is larger than {MAX_BYTES // (1024 * 1024)} MB", 413)
    w, h = peek_size(data)
    if w < 1 or h < 1 or w * h > MAX_PIXELS:
        raise ImageRejected(
            f"image dimensions {w}x{h} are outside the accepted range (at most {MAX_PIXELS // 1_000_000} megapixels)", 413
        )
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ImageRejected("the file could not be decoded as an image")
    return img


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
