#!/usr/bin/env python3
"""A blind copy of a benchmark: the same questions, every image replaced by mid-gray.

    python3 scripts/make_blind_images.py --src ~/data/kml-svd/lmudata --dst ~/data/kml-svd/lmudata_blind \
        [--dataset ScienceQA_TEST]

The evaluators read a question's image from <LMUData>/images/<dataset>/<index>.png
and keep a readable file they find there, so the blind root holds a link to the
original TSV (its md5 still matches) and a gray image of each original's size and
mode (dynamic-resolution models then see the same number of image tokens). The sizes
come from the original images dumped under --src, by any evaluation of the benchmark, or
else from the TSV, which holds them in base64. A run on the blind root (`vlmcurv.run --lmudata DST`) separates the
questions the model answers from the text alone from those that need the image.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import os
import sys
from pathlib import Path

from PIL import Image


def sizes(tsv: Path, dumped: Path):
    """(file name, size) of every image of the benchmark. In the TSV, a short `image` field is the index of the question whose
    image is the same."""
    if dumped.is_dir() and any(dumped.iterdir()):
        for f in sorted(dumped.iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg"):
                with Image.open(f) as im:
                    yield f.name, im.size
        return
    csv.field_size_limit(10 ** 9)
    known = {}
    with tsv.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            text = row["image"]
            if len(text) > 64:
                with Image.open(io.BytesIO(base64.b64decode(text))) as im:
                    known[row["index"]] = im.size
            else:
                known[row["index"]] = known[text]
            yield row.get("image_path") or f"{row['index']}.png", known[row["index"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--dataset", default="ScienceQA_TEST")
    ap.add_argument("--gray", type=int, default=128)
    a = ap.parse_args()
    src_img, dst_img = a.src / "images" / a.dataset, a.dst / "images" / a.dataset
    tsv = a.src / f"{a.dataset}.tsv"
    if not tsv.exists():
        print(f"need {tsv}", file=sys.stderr)
        return 1
    dst_img.mkdir(parents=True, exist_ok=True)
    link = a.dst / tsv.name
    if not link.exists():
        os.symlink(tsv.resolve(), link)
    n = 0
    for file, size in sizes(tsv, src_img):
        Image.new("RGB", size, (a.gray,) * 3).save(dst_img / file)
        n += 1
    print(f"wrote {n} gray images to {dst_img}; TSV linked at {link}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
