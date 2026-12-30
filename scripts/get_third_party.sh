#!/usr/bin/env bash
# Fetch the third-party code that KML-SVD runs on into third_party/, at the commits
# the experiments used, and apply this repository's patches (scripts/patches/):
#
#   LSVD        loss-aware low-rank compression: calibration, importance scores, rank
#               allocation, per-head SVD and the evaluation entry points. Patched so
#               that its outputs and ScienceQA data can live outside the code tree
#               (LSVD_EXPERIMENTS_DIR, LSVD_DATA_ROOT), the fast_hadamard_transform
#               CUDA extension is optional (used only by rotations, i.e. quantized
#               runs), and a projection keeps its own input factor when it has one.
#   LLaVA       the `llava` package that LSVD's LLaVA-1.5 entry point imports, with
#               LSVD's cache_position change.
#   VLMEvalKit  the benchmark classes and scoring, with LSVD's checksum change; TLS
#               verification stays on, and only the image benchmarks used here are
#               registered, so that importing it needs no extra packages.
#
# All three are Apache-2.0 and keep their LICENSE files. None is installed into the
# environment: src/vlmcurv/lsvd.py puts them on sys.path.
#
#     bash scripts/get_third_party.sh
set -euo pipefail
cd "$(dirname "$0")/.."

fetch() {   # name url commit
  local name=$1 url=$2 commit=$3
  local dir=third_party/$name patch
  patch=$PWD/scripts/patches/$(echo "$name" | tr '[:upper:]' '[:lower:]').patch
  if [ -d "$dir" ]; then
    echo "$dir exists; remove it to fetch it again"
    return
  fi
  mkdir -p third_party
  git init -q "$dir"
  git -C "$dir" fetch -q --depth 1 "$url" "$commit"
  git -C "$dir" checkout -q FETCH_HEAD
  git -C "$dir" apply "$patch"
  echo "$dir: $commit, patched"
}

fetch LSVD https://github.com/SAI-Lab-NYU/LSVD f5675bd02af1d0ed047eb733dc1e72256d4408a6
fetch LLaVA https://github.com/haotian-liu/LLaVA c121f0432da27facab705978f83c4ada465e46fd
fetch VLMEvalKit https://github.com/open-compass/VLMEvalKit 00804217f868058f871f5ff252a7b9623c3475d9
