#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

./decision_tree/run.bash
./drive_heatmap/run.bash
./aim/run.bash
./dpsgd/run.bash
