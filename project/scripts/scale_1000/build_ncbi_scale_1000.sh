#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
mkdir -p data/ncbi_scale_1000 results/v6_1_scale_1000 logs
python3 -u scripts/scale_1000/build_ncbi_scale_1000.py 2>&1 | tee logs/scale_1000_stage1_build.log
