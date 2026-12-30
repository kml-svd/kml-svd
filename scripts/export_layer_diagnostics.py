#!/usr/bin/env python3
"""Write the per-layer image shares of the curvature figure to results/curvature_layers.csv.

For each model's first calibration pass (paper_runs.PASS0_DIAG), one row per layer
and projection: the image tokens' share of the tokens, of sum ||x||^2, of the
token-level Fisher trace and of the per-sample Fisher trace. The figure is built
from this file, so that rebuilding it needs neither torch nor the runs' tensors.

    python3 scripts/export_layer_diagnostics.py      # needs torch and out/runs/<run>/diagnostics_pass0.pt
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_runs as P  # noqa: E402

KEYS = ("share_tokens_image", "share_x2_image", "share_fisher_image", "seq_share_image")
OUT = P.ROOT / "results" / "curvature_layers.csv"


def main() -> int:
    import torch
    from analyze_diagnostics import layer_rows
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("model", "run", "layer", "proj") + KEYS)
        for m in P.ALL_MODELS:
            run = P.PASS0_DIAG[m]
            rows = layer_rows(P.RUNS / run, torch.load(P.RUNS / run / "diagnostics_pass0.pt", map_location="cpu"))
            for r in rows:
                w.writerow((m, run, r["layer"], r["proj"]) + tuple(repr(r.get(k, float("nan"))) for k in KEYS))
    print(f"wrote {OUT.relative_to(P.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
