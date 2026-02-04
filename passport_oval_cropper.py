#!/usr/bin/env python3
"""Bulk passport-size oval face cropper.

Copyright (c) 2026
Made with <3 by r4j3sh (Rajesh Mondal)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Tuple

import cv2
try:
    import mediapipe as mp
except Exception:
    mp = None
from PIL import Image, ImageDraw
from tqdm import tqdm

# --------------------
# Default configuration
# --------------------
# Output size in pixels (example values for 35x45mm @ ~300 DPI)
OUT_W = 413
OUT_H = 531

# Expand around detected face for framing
EXPAND_X = 1.4
EXPAND_Y = 1.9

# Oval mask sizes relative to output
OVAL_RX = 0.42
OVAL_RY = 0.48

# Outside area style
OUTSIDE_MODE = "transparent"  # "transparent" or "white"
WHITE_BG = (255, 255, 255)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------
# Helpers
# --------------------

def list_images(folder: str) -> Iterable[Path]:
    base = Path(folder)
    if not base.exists():
        return []
    return [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def largest_detection(detections) -> object | None:
    best = None
    best_area = 0.0
    for det in detections:
        bb = det.location_data.relative_bounding_box
        area = bb.width * bb.height
        if area > best_area:
            best_area = area
            best = det
    return best


def expand_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    scale_x: float,
    scale_y: float,
) -> Tuple[int, int, int, int]:
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * scale_x
    h = (y2 - y1) * scale_y

    nx1 = int(max(0, cx - w / 2.0))
    ny1 = int(max(0, cy - h / 2.0))
    nx2 = int(min(img_w, cx + w / 2.0))
    ny2 = int(min(img_h, cy + h / 2.0))
    return nx1, ny1, nx2, ny2


def apply_oval_mask(
    pil_img: Image.Image,
    oval_rx: float,
    oval_ry: float,
    outside_mode: str,
    white_bg: Tuple[int, int, int],
    circle: bool,
) -> Image.Image:
    """Return RGBA image with oval mask."""
    w, h = pil_img.size
    rgba = pil_img.convert("RGBA")

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)

    cx, cy = w / 2.0, h / 2.0
    rx = w * oval_rx
    ry = h * oval_ry
    if circle:
        r = min(rx, ry)
        rx = r
        ry = r
    bbox = (cx - rx, cy - ry, cx + rx, cy + ry)
    draw.ellipse(bbox, fill=255)

    if outside_mode == "transparent":
        rgba.putalpha(mask)
        return rgba

    if outside_mode == "white":
        bg = Image.new("RGBA", (w, h), (*white_bg, 255))
        return Image.composite(rgba, bg, mask)

    raise ValueError("outside_mode must be 'transparent' or 'white'")


def process_image(
    path_in: str,
    path_out: str,
    face_detector,
    out_w: int,
    out_h: int,
    expand_x: float,
    expand_y: float,
    oval_rx: float,
    oval_ry: float,
    outside_mode: str,
    white_bg: Tuple[int, int, int],
    circle: bool,
    pad_bottom: float,
) -> bool:
    img_bgr = cv2.imread(path_in)
    if img_bgr is None:
        return False

    img_h, img_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    boxes = face_detector.detect(img_rgb)
    if not boxes:
        return False
    x1, y1, x2, y2 = boxes[0]

    base_face_h = max(1, y2 - y1)
    pad_bottom_px = pad_bottom
    if 0.0 < pad_bottom < 1.0:
        pad_bottom_px = pad_bottom * base_face_h
    ex1, ey1, ex2, ey2 = expand_box(
        x1, y1, x2, y2, img_w, img_h, expand_x, expand_y
    )
    h = ey2 - ey1
    if h <= 0:
        return False
    shift = int(round(pad_bottom_px))
    if shift != 0:
        ny1 = ey1 + shift
        ny2 = ey2 + shift
        if ny2 > img_h:
            ny2 = img_h
            ny1 = img_h - h
        if ny1 < 0:
            ny1 = 0
            ny2 = h
        ey1, ey2 = ny1, ny2
    if ex2 <= ex1 or ey2 <= ey1:
        return False

    crop = img_rgb[ey1:ey2, ex1:ex2]
    if crop.size == 0:
        return False

    crop_resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)

    pil = Image.fromarray(crop_resized)
    pil_masked = apply_oval_mask(pil, oval_rx, oval_ry, outside_mode, white_bg, circle)

    pil_masked.save(path_out, format="PNG")
    return True


# --------------------
# CLI
# --------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Bulk passport oval face cropper")
    ap.add_argument("--input", default="input", help="Input folder")
    ap.add_argument("--output", default="output", help="Output folder")

    ap.add_argument("--out-w", type=int, default=OUT_W, help="Output width in pixels")
    ap.add_argument("--out-h", type=int, default=OUT_H, help="Output height in pixels")

    ap.add_argument("--expand-x", type=float, default=EXPAND_X, help="Expand factor X")
    ap.add_argument("--expand-y", type=float, default=EXPAND_Y, help="Expand factor Y")

    ap.add_argument("--oval-rx", type=float, default=OVAL_RX, help="Oval radius factor X")
    ap.add_argument("--oval-ry", type=float, default=OVAL_RY, help="Oval radius factor Y")

    ap.add_argument(
        "--outside-mode",
        choices=["transparent", "white"],
        default=OUTSIDE_MODE,
        help="Outside oval mode",
    )
    ap.add_argument(
        "--white-bg",
        type=int,
        nargs=3,
        default=WHITE_BG,
        metavar=("R", "G", "B"),
        help="White background color when outside-mode=white",
    )
    ap.add_argument(
        "--circle",
        action="store_true",
        help="Use a full circle mask instead of an oval",
    )
    ap.add_argument(
        "--pad-bottom",
        type=float,
        default=0.0,
        help="Shift crop down to add space below chin: pixels (>=1) or fraction of face height (<1)",
    )
    ap.add_argument(
        "--detector",
        choices=["auto", "mediapipe", "opencv"],
        default="auto",
        help="Face detector backend",
    )

    return ap.parse_args()


class MediaPipeDetector:
    def __init__(self) -> None:
        if mp is None:
            raise SystemExit(
                "mediapipe is not available in this Python environment.\n"
                "Install dependencies with:\n"
                "  python3 -m pip install -r requirements.txt"
            )
        if not hasattr(mp, "solutions"):
            mp_file = getattr(mp, "__file__", "unknown")
            mp_ver = getattr(mp, "__version__", "unknown")
            raise SystemExit(
                "Incompatible mediapipe package detected.\n"
                f"Found: {mp_file} (version {mp_ver}).\n"
                "This build lacks mp.solutions (common on Python 3.13).\n"
                "Fix options:\n"
                "  1) Use --detector opencv\n"
                "  2) Create a Python 3.11/3.12 venv and reinstall mediapipe"
            )
        self._mp_face = mp.solutions.face_detection
        self._fd = self._mp_face.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.6,
            static_image_mode=True,
        )

    def detect(self, img_rgb) -> list[tuple[int, int, int, int]]:
        img_h, img_w = img_rgb.shape[:2]
        res = self._fd.process(img_rgb)
        if not res.detections:
            return []
        det = largest_detection(res.detections)
        if det is None:
            return []
        bb = det.location_data.relative_bounding_box
        x1 = int(bb.xmin * img_w)
        y1 = int(bb.ymin * img_h)
        x2 = int((bb.xmin + bb.width) * img_w)
        y2 = int((bb.ymin + bb.height) * img_h)
        return [(x1, y1, x2, y2)]

    def close(self) -> None:
        self._fd.close()


class OpenCVDetector:
    def __init__(self) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cc = cv2.CascadeClassifier(cascade_path)
        if self._cc.empty():
            raise SystemExit(f"Failed to load Haar cascade: {cascade_path}")

    def detect(self, img_rgb) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        faces = self._cc.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )
        if len(faces) == 0:
            return []
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        return [(int(x), int(y), int(x + w), int(y + h))]

    def close(self) -> None:
        return None


def main() -> None:
    args = parse_args()
    print("Made with <3 by r4j3sh (Rajesh Mondal)")
    ensure_dir(args.output)

    images = list(list_images(args.input))
    if not images:
        print("No images found.")
        return

    if args.detector == "mediapipe":
        detector = MediaPipeDetector()
    elif args.detector == "opencv":
        detector = OpenCVDetector()
    else:
        if mp is not None and hasattr(mp, "solutions"):
            detector = MediaPipeDetector()
        else:
            detector = OpenCVDetector()

    ok = 0
    fail = 0
    for img_path in tqdm(images, desc="Processing"):
        out_name = img_path.stem + "_oval.png"
        out_path = str(Path(args.output) / out_name)
        done = process_image(
            str(img_path),
            out_path,
            detector,
            args.out_w,
            args.out_h,
            args.expand_x,
            args.expand_y,
            args.oval_rx,
            args.oval_ry,
            args.outside_mode,
            tuple(args.white_bg),
            args.circle,
            args.pad_bottom,
        )
        if done:
            ok += 1
        else:
            fail += 1

    detector.close()
    print(f"Done. Success: {ok}, Failed(no face): {fail}")


if __name__ == "__main__":
    main()
