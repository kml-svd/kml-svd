"""Headline numbers from the score tables LSVD's evaluators return (as stored in metrics.json).

VLMEvalKit's multiple-choice and yes/no scorers return a table whose rows are
splits and whose `Overall` column is the accuracy as a fraction. Everything is returned in percent.
"""

from __future__ import annotations

import json
from pathlib import Path


def _rows(table):
    """The rows of a stored DataFrame ({column: {row: value}}) or a list of row dicts."""
    if isinstance(table, dict) and table and all(isinstance(v, dict) for v in table.values()):
        keys = list(table)
        if all(k.isdigit() for k in keys):                      # {row: {column: value}}
            return [table[k] for k in sorted(keys, key=int)]
        cols = keys                                             # {column: {row: value}}
        idx = list(table[cols[0]])
        return [{c: table[c].get(i) for c in cols} for i in idx]
    return []


def headline(dataset: str, score) -> float | None:
    """Accuracy in percent, or None when it cannot be read."""
    if score is None:
        return None
    if isinstance(score, (int, float)):
        return 100.0 * score if score <= 1.0 else float(score)
    rows = _rows(score)
    for prefer in ("test", "none", None):
        for r in rows:
            if (prefer is None or str(r.get("split", "")).lower() == prefer) and "Overall" in r:
                v = float(r["Overall"])
                return 100.0 * v if v <= 1.0 else v
    if isinstance(score, dict) and "Overall" in score:
        v = score["Overall"]
        if isinstance(v, dict):
            v = next(iter(v.values()))
        v = float(v)
        return 100.0 * v if v <= 1.0 else v
    return None


def load_run(run_dir: Path) -> dict | None:
    """config + metrics of a finished run (metrics.json), or the partial metrics, else None."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return None
    complete = (run_dir / "metrics.json").exists()
    mpath = run_dir / ("metrics.json" if complete else "metrics.partial.json")
    if not mpath.exists():
        return None
    cfg, m = json.loads(cfg_path.read_text()), json.loads(mpath.read_text())
    r = cfg["runner"]
    return {
        "run": run_dir.name, "complete": complete, "model": r["model"], "variant": cfg["variant"],
        "ratio": None if r.get("fp16") else r["ratio"], "seed": r["seed"],
        "scores": {ds: headline(ds, s) for ds, s in m.get("scores", {}).items()},
        "metrics": m, "config": cfg,
    }
