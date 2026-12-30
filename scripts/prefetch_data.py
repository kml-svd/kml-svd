#!/usr/bin/env python3
"""Fetch the evaluation and calibration data into a data root (needs internet access).

    python scripts/prefetch_data.py --root <DATA_ROOT> [--lmudata] [--scienceqa] [--coco]

Every download goes over verified TLS. Nothing is fetched from VLMEvalKit's own
server, whose certificate expired on 2026-04-16.

--lmudata   Benchmark TSVs (ScienceQA_TEST, SEEDBench_IMG, POPE, TextVQA_VAL)
            into <root>/lmudata, from the Hugging Face mirror
            `mm-eval/VLMEvalKit`. A file is kept only if its md5 equals the
            checksum VLMEvalKit itself carries for that benchmark (read from the
            vendored code), so it is byte-identical to the official file.
--scienceqa ScienceQA's train split into <root>/scienceqa (problems, splits and
            train images from the dataset authors' links), converted to LLaVA's
            QCM-LEA format by LSVD's script; the result's md5 is compared with
            the one LSVD publishes for the file its paper used.
--coco      One shard of COCO's 2017 test images (`lmms-lab-encoder/COCO-Caption2017`,
            parquet with embedded images) into <root>/coco_test2017/images, for
            the generic calibration set. No annotations are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TSV_MIRROR = "mm-eval/VLMEvalKit"
BENCHMARKS = ["ScienceQA_TEST", "SEEDBench_IMG", "POPE", "TextVQA_VAL"]
SQA_PROBLEMS = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json"
SQA_SPLITS = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json"
SQA_TRAIN_ZIP = "https://scienceqa.s3.us-west-1.amazonaws.com/images/train.zip"
SQA_CONVERTED_MD5 = "0d3eef744571645b9835ae6283fb23ab"   # LSVD scripts/setup/convert_sqa_train.sh
COCO_REPO = "lmms-lab-encoder/COCO-Caption2017"
COCO_SHARD = "data/test-00000-of-00014.parquet"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def official_md5() -> dict[str, str]:
    """The checksums VLMEvalKit's dataset classes carry (vendored commit)."""
    from vlmcurv import lsvd
    lsvd.setup_paths()
    from vlmeval.dataset import ImageMCQDataset, ImageYORNDataset, ImageVQADataset
    out = {}
    for cls in (ImageMCQDataset, ImageYORNDataset, ImageVQADataset):
        out.update(getattr(cls, "DATASET_MD5", {}))
    return out


def fetch_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kml-svd prefetch"})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    tmp.replace(dest)


def lmudata(root: Path) -> None:
    from huggingface_hub import hf_hub_download
    want = official_md5()
    out = root / "lmudata"
    out.mkdir(parents=True, exist_ok=True)
    for name in BENCHMARKS:
        dest = out / f"{name}.tsv"
        if dest.exists() and md5(dest) == want[name]:
            print(f"ok    {name} (present)")
            continue
        src = hf_hub_download(TSV_MIRROR, f"{name}.tsv", repo_type="dataset")
        got = md5(Path(src))
        if got != want[name]:
            raise SystemExit(f"{name}: md5 {got} differs from VLMEvalKit's {want[name]}; not used")
        shutil.copyfile(src, dest)
        print(f"ok    {name} md5 {got}")


def scienceqa(root: Path) -> None:
    base = root / "scienceqa"
    (base / "images").mkdir(parents=True, exist_ok=True)
    for url in (SQA_PROBLEMS, SQA_SPLITS):
        dest = base / Path(url).name
        if not dest.exists():
            fetch_url(url, dest)
        print(f"ok    {dest.name}")
    train_dir = base / "images" / "train"
    if not train_dir.is_dir():
        zpath = base / "images" / "train.zip"
        fetch_url(SQA_TRAIN_ZIP, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(base / "images")
        zpath.unlink()
    print(f"ok    train images: {sum(1 for _ in train_dir.iterdir())} problems")
    conv = base / "llava_train_QCM-LEA.json"
    if not conv.exists():
        subprocess.run([sys.executable, str(ROOT / "third_party/LSVD/scripts/setup/convert_sqa_to_llava.py"),
                        "convert_to_llava", "--base-dir", str(base), "--prompt-format", "QCM-LEA",
                        "--split", "train"], check=True)
    got = md5(conv)
    flag = "ok   " if got == SQA_CONVERTED_MD5 else "DIFF "
    print(f"{flag} {conv.name} md5 {got} (LSVD's paper file: {SQA_CONVERTED_MD5})")


def coco(root: Path) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = root / "coco_test2017" / "images"
    out.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(COCO_REPO, COCO_SHARD, repo_type="dataset")
    table = pq.read_table(src)
    cols = table.column_names
    img_col = "image" if "image" in cols else cols[0]
    id_col = next((c for c in ("question_id", "id", "image_id", "file_name") if c in cols), None)
    n = 0
    for i, row in enumerate(table.to_pylist()):
        img = row[img_col]
        data = img["bytes"] if isinstance(img, dict) else img
        name = str(row[id_col]) if id_col else f"{i:06d}"
        name = Path(name).stem
        dest = out / f"{name}.jpg"
        if not dest.exists():
            dest.write_bytes(data)
        n += 1
    (root / "coco_test2017" / "SOURCE.json").write_text(json.dumps(
        {"repo": COCO_REPO, "file": COCO_SHARD, "columns": cols, "images": n}, indent=2))
    print(f"ok    COCO test2017 shard: {n} images, columns {cols}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--lmudata", action="store_true")
    ap.add_argument("--scienceqa", action="store_true")
    ap.add_argument("--coco", action="store_true")
    args = ap.parse_args()
    if args.lmudata:
        lmudata(args.root)
    if args.scienceqa:
        scienceqa(args.root)
    if args.coco:
        coco(args.root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
