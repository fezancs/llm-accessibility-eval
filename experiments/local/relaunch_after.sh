#!/usr/bin/env bash
# Wait for the running pipeline pass (run_local.active.sh) to end, then start a new pass from the
# current run_local.sh; finished steps are skipped (their .done markers), so only new sections run.
#   nohup setsid experiments/local/relaunch_after.sh > /dev/null 2>&1 &
set -u
LOCAL=$(cd "$(dirname "$0")" && pwd)
while pgrep -f "run_local.active.sh" > /dev/null; do sleep 120; done
cp "$LOCAL/run_local.sh" "$LOCAL/run_local.active.sh"
exec "$LOCAL/run_local.active.sh"
