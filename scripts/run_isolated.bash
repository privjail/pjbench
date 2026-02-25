#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1

date

port=12345
server_pid=
server_log=$(mktemp)

cleanup() {
  if [ -n "$server_pid" ]; then
    kill $server_pid 2> /dev/null || true
    wait $server_pid 2> /dev/null || true
    server_pid=
  fi
  rm -f "$server_log"
}
trap cleanup EXIT

uv run python -u -m privjail serve localhost $port > "$server_log" 2>&1 &
server_pid=$!

while ! grep -q "Server started" "$server_log" 2>/dev/null; do
  sleep 0.1
  if ! kill -0 $server_pid 2>/dev/null; then
    echo "Error: failed to start privjail server on port $port" >&2
    cat "$server_log" >&2
    exit 1
  fi
done

{ time uv run "$@" --remote --host localhost --port $port; } 2>&1
