#!/bin/bash
set -eu
cd "$(dirname "$0")"

uv run decision_tree/analyze.py
uv run aim/analyze.py
uv run drive_heatmap/analyze.py
uv run dpsgd/analyze.py
uv run scripts/summary_table.py
