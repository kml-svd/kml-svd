#!/usr/bin/env python3
"""Extract the published comparison numbers from the source paper's LaTeX.

    python3 scripts/extract_published.py [--source sources/arXiv-2606.00573v2/main_camera_ready.tex]
                                         [--out data/published/lsvd_fp16.csv]

Reads the FP16 table of LSVD (arXiv:2606.00573v2), the appendix table
`tab:appx-svd-result`: ScienceQA-IMG and SEED-Bench-IMG, five models, five
parameter ratios, four methods, plus each model's FP16 reference. Writes one
row per number, so that the paper's comparison is built from the source's own
LaTeX and no published number is retyped.

Columns: table, model, method, benchmark, rho1 (percent, or "fp16" for the
uncompressed reference), accuracy (percent), and bold (1 if the source
typeset the cell in bold).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "sources/arXiv-2606.00573v2/main_camera_ready.tex"
DEFAULT_OUT = ROOT / "data/published/lsvd_fp16.csv"
RATIOS = [90, 80, 70, 60, 50]
MODELS = {  # the rotated row label of each block, as typeset, to a stable id
    "SmolVLM\\\\2B": "smolvlm-2b",
    "Qwen2-VL\\\\7B": "qwen2vl-7b",
    "LLaVA-v1.5\\\\7B": "llava15-7b",
    "LLaVA-Next\\\\7B": "llavanext-7b",
    "LLaVA-Next\\\\13B": "llavanext-13b",
}
METHODS = {"SVD-LLM": "svd-llm", "QSVD-noQ": "qsvd-noq", "WSVD-noQ": "wsvd-noq", "LSVD-noQ": "lsvd-noq"}


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.split("\n"))


def table_body(tex: str, label: str) -> str:
    """The text of the table environment that carries \\label{label}."""
    at = tex.index(f"\\label{{{label}}}")
    start = max(tex.rfind("\\begin{table", 0, at), 0)
    end = tex.index("\\end{table", at)
    return tex[start:end]


def cells(row: str) -> list[tuple[float, bool]]:
    """Percent values of a row, in order, with whether each is bold."""
    out = []
    for m in re.finditer(r"(\\textbf\{)?\s*([0-9]+\.[0-9]+)\\%", row):
        out.append((float(m.group(2)), m.group(1) is not None))
    return out


def blocks(body: str):
    """(model id, block text) for each \\multirow model block of a table."""
    marks = [(m.start(), m.group(1)) for m in re.finditer(r"\\makecell\{([^}]*)\}", body)]
    for i, (pos, name) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(body)
        if name not in MODELS:
            raise SystemExit(f"unknown model block {name!r}")
        yield MODELS[name], body[pos:end]


def method_rows(block: str):
    """(method id, row text) for the method rows of one model block."""
    rows = re.split(r"\\\\", block)
    for row in rows:
        for label, mid in METHODS.items():
            if re.search(r"(?:^|[&\s{}])" + re.escape(label) + r"\b", row) and "textcolor{gray}" not in row:
                yield mid, row
                break


def fp16_values(block: str) -> list[float]:
    """The FP16 reference values (gray 'Accuracy: x%' cells) of one block."""
    row = block[block.index("FP16"):]
    return [float(v) for v in re.findall(r"Accuracy:\s*([0-9]+\.[0-9]+)\\%", row)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    tex = strip_comments(args.source.read_text())
    rows = []

    # ScienceQA-IMG and SEED-Bench-IMG: 5 ratios each, then the row average.
    body = table_body(tex, "tab:appx-svd-result")
    for model, block in blocks(body):
        seen = set()
        for method, row in method_rows(block):
            vals = cells(row)
            if len(vals) != 11:
                raise SystemExit(f"{model} {method}: expected 11 values, got {len(vals)}")
            seen.add(method)
            for bench, offset in (("sqa-img", 0), ("seed-img", 5)):
                for k, rho in enumerate(RATIOS):
                    acc, bold = vals[offset + k]
                    rows.append(("tab5", model, method, bench, rho, acc, int(bold)))
            rows.append(("tab5", model, method, "avg-sqa-seed", "all", vals[10][0], int(vals[10][1])))
        if seen != set(METHODS.values()):
            raise SystemExit(f"{model}: methods found {sorted(seen)}")
        ref = fp16_values(block)
        if len(ref) != 2:
            raise SystemExit(f"{model}: expected 2 FP16 references, got {ref}")
        rows.append(("tab5", model, "fp16", "sqa-img", "fp16", ref[0], 0))
        rows.append(("tab5", model, "fp16", "seed-img", "fp16", ref[1], 0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "model", "method", "benchmark", "rho1", "accuracy", "bold"])
        w.writerows(rows)
    print(f"{len(rows)} rows -> {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
