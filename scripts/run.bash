#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1

date

{ time uv run "$@"; } 2>&1
