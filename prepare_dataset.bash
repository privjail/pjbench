#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

./scripts/download_adult.bash
./scripts/download_tdrive.bash
uv run python ./scripts/download_dataset_mnist.py
