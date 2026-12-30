#!/usr/bin/env python3
"""IO-SVD's published VLM accuracies, from its arXiv LaTeX, into data/published/iosvd.csv.

    python3 scripts/extract_published_iosvd.py [sources/arXiv-2605.15626v1/main_arxiv.tex]

Reads the rows labelled "Ours" (IO-SVD) and "FP16" of Table tab:vlm_fp16 (Abbasi
et al., arXiv:2605.15626v1), for the two models of the paper that it has: LLaVA-1.5 7B
at rho1 = 90 to 50%, SmolVLM 2B at 90, 80 and 70% (its row spans two columns per ratio). Same CSV
columns as data/published/lsvd_fp16.csv; the table name is "iosvd-tab2".
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"LLaVA-v1.5 7B": "llava15-7b", "SmolVLM 2B": "smolvlm-2b"}


def numbers(line: str) -> list[float]:
    return [float(x) for x in re.findall(r"(?<![\w.])(\d+\.\d+)", line)]


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sources" / "arXiv-2605.15626v1" / "main_arxiv.tex"
    tex = src.read_text()
    table = tex[tex.index(r"\label{tab:vlm_fp16}"):]
    table = table[:table.index(r"\end{tabular}")]
    rows, model = [], None
    for line in table.splitlines():
        m = re.search(r"─+ (.+?) ─+", line)
        if m:
            model = MODELS.get(m.group(1))
            continue
        if model is None:
            continue
        label = line.split("&")[1].strip() if line.count("&") >= 2 else ""
        if label == "Ours":
            vals = numbers(line)[:-1]                      # the last number is the row's average
            ratios = [90, 80, 70, 60, 50] if len(vals) == 10 else [90, 80, 70]
            half = len(vals) // 2
            for bench, part in (("sqa-img", vals[:half]), ("seed-img", vals[half:])):
                for r, v in zip(ratios, part):
                    rows.append(("iosvd-tab2", model, "iosvd", bench, str(r), v))
        elif label == "FP16":
            vals = numbers(line)
            rows.append(("iosvd-tab2", model, "fp16", "sqa-img", "fp16", vals[0]))
            rows.append(("iosvd-tab2", model, "fp16", "seed-img", "fp16", vals[1]))
    out = ROOT / "data" / "published" / "iosvd.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "model", "method", "benchmark", "rho1", "accuracy"])
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
