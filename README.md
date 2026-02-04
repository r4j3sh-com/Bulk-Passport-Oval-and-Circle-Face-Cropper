# Bulk Passport Oval Face Cropper

Create consistent passport‑style oval face crops from a folder of photos. The tool detects the face, expands the crop for head/shoulders framing, resizes to a passport size, and applies an oval mask with either transparent or white background.

## What it does

- Detects the largest face in each image
- Expands the bounding box for passport framing
- Resizes to a fixed output size
- Applies an oval mask (transparent outside or white outside)
- Saves output PNGs to the target folder

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

## Run

Basic run:

```bash
python3 passport_oval_cropper.py --input images --output output
```

Run with all arguments:

```bash
python3 passport_oval_cropper.py \
  --input images \
  --output output \
  --out-w 413 \
  --out-h 531 \
  --expand-x 1.4 \
  --expand-y 1.9 \
  --oval-rx 0.42 \
  --oval-ry 0.48 \
  --outside-mode transparent \
  --white-bg 255 255 255 \
  --circle \
  --pad-bottom 0.08 \
  --detector opencv
```

## Arguments

- `--input` Input folder (default: `input`)
- `--output` Output folder (default: `output`)
- `--out-w` Output width in pixels (default: `413`)
- `--out-h` Output height in pixels (default: `531`)
- `--expand-x` Horizontal expand factor for framing (default: `1.4`)
- `--expand-y` Vertical expand factor for framing (default: `1.9`)
- `--oval-rx` Oval radius factor X (default: `0.42`)
- `--oval-ry` Oval radius factor Y (default: `0.48`)
- `--outside-mode` `transparent` or `white` (default: `transparent`)
- `--white-bg` RGB values when `--outside-mode white` (default: `255 255 255`)
- `--circle` Use a full circle mask instead of an oval
- `--pad-bottom` Shift crop down to add space below chin: pixels (>=1) or fraction of face height (<1) (default: `0`)
- `--detector` `auto`, `mediapipe`, or `opencv` (default: `auto`)

## Detector notes

- `auto` uses MediaPipe if available, otherwise OpenCV Haar cascade.
- On Python 3.13, some MediaPipe builds may not expose `mp.solutions`; use `--detector opencv` or a Python 3.11/3.12 venv for MediaPipe.

## Output

Outputs PNG files named `*_oval.png` in the output folder.

## Tuning tips

- Too tight or too wide: adjust `--expand-x` and `--expand-y`.
- Oval too small/large: adjust `--oval-rx` and `--oval-ry`.
- Need white background outside oval: use `--outside-mode white`.

## Copyright

Copyright (c) 2026  
Made with <3 by r4j3sh (Rajesh Mondal)
