#!/usr/bin/env bash
# Usage: ./measure.sh <label>      e.g. ./measure.sh baseline  ->  baseline-1, -2, -3
#
# Measures the build currently in agent/ three times with the eval gate only
# (--max-iterations 0: replay all sessions, score, wait for the judges, roll up — no
# coding agent). Three runs because same-build noise is about ±0.02; one run cannot
# tell a change from a different afternoon. Everything is appended to measure.log,
# which per_turn.py reads.
#
# Topic 8 (eval state leakage): the MCP server keeps its SQLite DB in memory, so access
# requests filed by one run used to leak into the next. This script now starts a FRESH
# server for every run and stops it afterwards — no manual restart. Stop any server you
# started yourself first; the script refuses to run if port 9877 is busy.
set -euo pipefail
cd "$(dirname "$0")/gate"
label=${1:?usage: ./measure.sh <label>}
PORT=9877
URL="http://127.0.0.1:$PORT/mcp"
SERVER_LOG=../server.log
server_pid=""

stop_server() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  server_pid=""
}
trap stop_server EXIT

start_server() {
  if curl -s -o /dev/null --max-time 2 "$URL"; then
    echo "[stop] something is already listening on port $PORT — stop your own MCP server first" >&2
    exit 2
  fi
  python ../agent/server/server.py >>"$SERVER_LOG" 2>&1 &
  server_pid=$!
  # Index build calls Bedrock (Titan) — allow up to 120 s, checking every 2 s.
  for _ in $(seq 1 60); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "[stop] MCP server exited during startup — see $SERVER_LOG" >&2
      exit 2
    fi
    if curl -s -o /dev/null --max-time 2 "$URL"; then
      return 0
    fi
    sleep 2
  done
  echo "[stop] MCP server not reachable at $URL after 120 s — see $SERVER_LOG" >&2
  exit 2
}

for i in ${RUN_NO:?set RUN_NO}; do
  echo "[server] fresh MCP server for $label-$i" | tee -a ../measure.log
  start_server
  python loop.py --manifest manifest.json --max-iterations 0 --baseline-label "$label-$i" \
    --agent-cmd "claude --setting-sources project --strict-mcp-config" 2>&1 \
    | tee -a ../measure.log | grep -E "^\[baseline\]|all scores|ERROR"
  stop_server
done
