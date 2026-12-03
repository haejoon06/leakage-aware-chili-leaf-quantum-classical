#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/run_pipeline.py --stage "${1:-all}" --resume
