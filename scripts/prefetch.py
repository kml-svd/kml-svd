#!/usr/bin/env python3
"""Download models and datasets into the Hugging Face cache, before the runs.

    python scripts/prefetch.py --model liuhaotian/llava-v1.5-7b [--model ...] [--load]

Model files are downloaded, not loaded: a 7B model built in fp32 takes about 28 GB
of RAM. `--load` also builds each model on CPU, to prove that its shards load.

The runs can then use `HF_HUB_OFFLINE=1`, so that they use exactly the revision
cached here, a cache miss fails immediately and names the missing entry, and a
campaign does not download the same files once per run. This refuses to run with
offline mode set, and from a host that cannot reach the hub.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys


def _has_internet(host: str = "huggingface.co", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def _model_patterns(name: str, revision: str | None) -> list[str]:
    """Config, tokenizer, remote code and ONE weight format: safetensors when the
    repo has them, else PyTorch .bin. Fetching both doubles the disk used, inside
    home quotas as small as 40 GiB."""
    from huggingface_hub import list_repo_files

    files = list_repo_files(name, revision=revision)
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin"
    return ["*.json", "*.txt", "*.model", "*.tiktoken", "*.py", weights]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", action="append", default=[],
                   help="HF repo id; repeatable")
    p.add_argument("--revision", default=None,
                   help="pin a revision; applies to every --model")
    p.add_argument("--dataset", action="append", default=[],
                   help="HF dataset as 'name' or 'name:config'; repeatable")
    p.add_argument("--tokenizer-only", action="store_true",
                   help="skip the weights (much faster when you only need configs)")
    p.add_argument("--load", action="store_true",
                   help="also build each model on CPU to prove it loads (under srun)")
    p.add_argument("--trust-remote-code", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.model and not args.dataset:
        print("nothing to do: pass --model and/or --dataset", file=sys.stderr)
        return 2

    if os.environ.get("HF_HUB_OFFLINE") == "1":
        print("REFUSING: HF_HUB_OFFLINE=1 is set, so nothing would be downloaded.\n"
              "          Unset it for the prefetch; jobs keep it set.", file=sys.stderr)
        return 2

    if not _has_internet():
        print("REFUSING: cannot reach huggingface.co:443 from this host.", file=sys.stderr)
        return 2

    failures = []

    for name in args.model:
        print(f"=== model: {name} ===", flush=True)
        try:
            from transformers import AutoConfig, AutoTokenizer

            kwargs = {"revision": args.revision, "trust_remote_code": args.trust_remote_code}
            config = AutoConfig.from_pretrained(name, **kwargs)
            AutoTokenizer.from_pretrained(name, **kwargs)
            if not args.tokenizer_only:
                from huggingface_hub import snapshot_download

                snapshot_download(name, revision=args.revision,
                                  allow_patterns=_model_patterns(name, args.revision))
                if args.load:
                    from transformers import AutoModelForCausalLM

                    AutoModelForCausalLM.from_pretrained(name, **kwargs)
            print(f"  ok: {config.model_type}, "
                  f"{getattr(config, 'num_hidden_layers', '?')} layers", flush=True)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    for spec in args.dataset:
        path, _, config_name = spec.partition(":")
        print(f"=== dataset: {spec} ===", flush=True)
        try:
            from datasets import load_dataset

            ds = load_dataset(path, config_name or None)
            for split, part in ds.items():
                print(f"  ok: {split}, {part.num_rows:,} rows", flush=True)
        except Exception as exc:
            failures.append(f"{spec}: {type(exc).__name__}: {exc}")
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    if failures:
        print(f"\n{len(failures)} failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print("\nAll cached. Run jobs with HF_HUB_OFFLINE=1 so a cache miss fails fast.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
