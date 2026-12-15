#!/usr/bin/env bash
# Paired, interleaved: OLD snapshot then NEW snapshot, 3 times, back to back.
# Usage: ./paired_run.sh <old-snapshot> <old-label> <new-snapshot> <new-label>
#   e.g. ./paired_run.sh agent.round12b pair12b agent.round13 pair13
# Labels become <label>-N. The NEW snapshot is left in agent/ afterwards.
set -u
cd "$(dirname "$0")"
export PATH="$PWD/.venv/bin:$PATH"
OLD=snapshots/${1:?old snapshot}; OLDL=${2:?old label}; NEW=snapshots/${3:?new snapshot}; NEWL=${4:?new label}
put() { cp "$1/agent.py" "$1/graph.py" agent/; cp "$1/server/server.py" "$1/server/db.py" agent/server/; }
trap 'put "$NEW"' EXIT
for n in 1 2 3; do
  put "$OLD"; echo "[paired] $OLDL-$n (old)"; RUN_NO=$n ./measure_one.sh "$OLDL" || echo "[paired] $OLDL-$n FAILED"
  put "$NEW"; echo "[paired] $NEWL-$n (new)"; RUN_NO=$n ./measure_one.sh "$NEWL" || echo "[paired] $NEWL-$n FAILED"
done
echo "[paired] done"
