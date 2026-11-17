#!/usr/bin/env bash
# E2 with a 65,536-token window on a second machine with a 16 GB GPU (RTX 5070 Ti), for the
# SE4All 2027 paper (DEVIATIONS.md 2026-11-17; docs/RUN_16GB.md). Same harness, llama.cpp build,
# GGUF files, sampling and permutation seeds as the 8 GB run; only the GPU (and its driver) and
# the window differ, and gpt-oss keeps all its weights on the GPU. One model at a time:
#   gpt-oss 20B (local-gptoss-20b-64k), then Ministral 3 8B (local-ministral3-8b-64k),
#   three sessions each (runs 0-2, the seeds of the 32K runs), with the fresh and padded controls.
#
#   nohup setsid experiments/local/run_64k.sh > /dev/null 2>&1 &
#
# Resumable: a finished step leaves runs/local_pipeline_64k/<step>.done and is skipped; an
# unfinished E2 step re-runs and replays every cached response (harness/cache.py). Each E2 step
# runs up to four passes and is done only when a pass exits 0 and no request failed
# (local/step_errors.py). After each model the run data is committed and pushed to the
# checked-out branch. No model is started after CUTOFF (the paper deadline is 21 Nov 16:59 PKT).
set -uo pipefail
EXP=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$EXP/.." && pwd)
PY="$EXP/.venv/bin/python"
SERVE="$EXP/local/serve_llamacpp.sh"
STATE="$EXP/runs/local_pipeline_64k"
LOGS=${LOCAL_LOG_DIR:-$HOME/opt/logs}
BRANCH=$(git -C "$REPO" rev-parse --abbrev-ref HEAD)
CUTOFF=${CUTOFF:-2026-11-19T18:00:00+05:00}
GIT_NAME=${GIT_NAME:-"Fezan Rasool"}
GIT_EMAIL=${GIT_EMAIL:-"52468414+fezancs@users.noreply.github.com"}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/opt/llama.cpp/llama-b12004/llama-server}
export LLAMA_SERVER
mkdir -p "$STATE/logs" "$LOGS"
cd "$EXP"

read -r -a MODELS <<< "${MODELS_64K:-local-gptoss-20b-64k local-ministral3-8b-64k}"
declare -A ALIAS=([local-gptoss-20b-64k]=gpt-oss-20b-MXFP4
                  [local-ministral3-8b-64k]=Ministral-3-8B-Instruct-2512-Q4_K_M)
declare -A TAG=([local-gptoss-20b-64k]=go64 [local-ministral3-8b-64k]=mi64)
declare -A NAME=([local-gptoss-20b-64k]="gpt-oss 20B" [local-ministral3-8b-64k]="Ministral 3 8B")
FAILED=()

log() { echo "$(date -Is) $*" | tee -a "$STATE/pipeline.log"; }

healthy() {   # alias -> 0 if the server is up and serves that alias
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import json, sys, urllib.request
try:
    ok = urllib.request.urlopen("http://127.0.0.1:11434/health", timeout=5).status == 200
    ids = [m["id"] for m in json.load(urllib.request.urlopen("http://127.0.0.1:11434/v1/models", timeout=5))["data"]]
    sys.exit(0 if ok and sys.argv[1] in ids else 1)
except Exception:
    sys.exit(1)
PYEOF
}

kill_server() {  # exact process name only: a pattern on the command line can match this shell
  pkill -x llama-server 2>/dev/null
  for _ in $(seq 1 30); do pgrep -x llama-server >/dev/null || return 0; sleep 1; done
  pkill -9 -x llama-server 2>/dev/null; sleep 2
}

serve() {     # profile: (re)start the server unless it already serves this profile
  if [ "$(cat "$STATE/.loaded" 2>/dev/null)" = "$1" ] && healthy "${ALIAS[$1]}"; then return 0; fi
  log "server: start $1"
  kill_server
  nohup "$SERVE" "$1" >> "$LOGS/server_$1.log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 200); do
    if healthy "${ALIAS[$1]}"; then
      echo "$1" > "$STATE/.loaded"
      log "server: $1 up; $(vram_now)"
      return 0
    fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 3
  done
  rm -f "$STATE/.loaded"
  log "server: $1 failed to start (see $LOGS/server_$1.log)"
  tail -20 "$LOGS/server_$1.log" >> "$STATE/pipeline.log"
  return 1
}

vram_now() {
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | head -1 | sed 's/^/VRAM /'
  else
    echo "VRAM n/a (no nvidia-smi)"
  fi
}

run_pass() {  # name cmd... : run once, then gate; 0 only if both pass
  local name=$1; shift
  local since; since=$(date -u +%Y-%m-%dT%H:%M:%S)
  log "start $name: ${*#$PY }"
  local t0; t0=$(date +%s)
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  local gate; gate=$("$PY" "$EXP/local/step_errors.py" "$since" 2>&1); local g=$?
  log "end   $name rc=$rc ($(( ($(date +%s) - t0) / 60 )) min); $gate"
  [ $rc -eq 0 ] || tail -15 "$LOGS/$name.log" >> "$STATE/pipeline.log"
  [ $rc -eq 0 ] && [ $g -eq 0 ]
}

step() {      # name cmd... : one pass unless done
  local name=$1; shift
  [ -e "$STATE/$name.done" ] && return 0
  if run_pass "$name" "$@"; then touch "$STATE/$name.done"; return 0; fi
  FAILED+=("$name"); return 1
}

api_step() {  # name profile cmd... : up to 4 passes, restarting the server before each
  local name=$1 prof=$2; shift 2
  [ -e "$STATE/$name.done" ] && return 0
  local k
  for k in 1 2 3 4; do
    serve "$prof" || { sleep 60; continue; }
    if run_pass "$name.pass$k" "$@"; then touch "$STATE/$name.done"; return 0; fi
    [ $k -lt 4 ] && sleep 60
  done
  FAILED+=("$name"); log "$name: not done after 4 passes"
  return 1
}

machine_record() {  # hardware and software of this machine (no host name or user name)
  {
    echo "recorded: $(date -Is)"
    echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") / kernel $(uname -r) / $(uname -m)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
    echo "ram: $(free -g | awk '/^Mem:/ {print $2 " GiB"}')"
    if command -v nvidia-smi >/dev/null; then
      echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv,noheader)"
    fi
    echo "llama.cpp: $("$LLAMA_SERVER" --version 2>&1 | grep -m1 -i version)"
    echo "devices:"; "$LLAMA_SERVER" --list-devices 2>&1 | grep -v '^$' | sed 's/^/  /'
    echo "python: $("$PY" --version 2>&1)"
    echo "node: $(node --version 2>&1)"
    echo "repo commit at start: $(git -C "$REPO" rev-parse --short HEAD)"
  } > "$STATE/machine.txt"
}

GPU_LOG_PID=
gpu_log_start() {   # one sample every 10 s
  if command -v nvidia-smi >/dev/null; then
    [ -s "$STATE/gpu_usage.csv" ] || echo "timestamp, name, memory.used [MiB], memory.total [MiB], utilization.gpu [%], power.draw [W]" > "$STATE/gpu_usage.csv"
    nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu,power.draw \
      --format=csv,noheader -l 10 >> "$STATE/gpu_usage.csv" 2>/dev/null &
    GPU_LOG_PID=$!
  fi
}
gpu_log_stop() { [ -n "$GPU_LOG_PID" ] && kill "$GPU_LOG_PID" 2>/dev/null; }

publish() {   # message
  for f in "$LOGS"/*.log; do
    [ -e "$f" ] || continue
    case "$(basename "$f")" in
      server_*) gzip -c "$f" > "$STATE/logs/$(basename "$f").gz" ;;
      *) [ "$(stat -c %s "$f")" -lt 5000000 ] && cp "$f" "$STATE/logs/" ;;
    esac
  done
  cd "$REPO" || return
  git add -- experiments/runs/e2/calls.jsonl experiments/runs/e2/scores experiments/runs/e2/transcripts \
             experiments/runs/setup experiments/runs/meta.json experiments/runs/local_pipeline_64k 2>/dev/null
  if ! git diff --cached --quiet; then
    git -c user.name="$GIT_NAME" -c user.email="$GIT_EMAIL" commit -q \
      -m "16 GB run: $1" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed: $1"
    for i in 1 2 3 4 5; do
      if GIT_TERMINAL_PROMPT=0 git push -q origin "HEAD:$BRANCH" >> "$LOGS/git_push.log" 2>&1; then
        log "pushed to origin/$BRANCH"; break
      fi
      log "push attempt $i failed"; sleep 120
    done
  fi
  cd "$EXP" || exit 1
}

trap 'gpu_log_stop; kill_server; rm -f "$STATE/.loaded"' EXIT

log "run_64k: start (branch $BRANCH, models ${MODELS[*]}, cutoff $CUTOFF)"
machine_record
gpu_log_start

for m in "${MODELS[@]}"; do
  t=${TAG[$m]}
  if [ -e "$STATE/e2_$t.done" ]; then continue; fi
  if [ "$(date +%s)" -gt "$(date -d "$CUTOFF" +%s)" ]; then
    log "skip $m: past the cutoff $CUTOFF"; FAILED+=("e2_$t (cutoff)"); continue
  fi
  serve "$m" || { FAILED+=("serve_$t"); continue; }
  if ! step "check_$t" "$PY" -m harness.check_keys --models "$m"; then
    log "skip $m: model check failed (runs/setup/model_check.md)"; continue
  fi
  api_step "e2_$t" "$m" "$PY" -m harness.e2_run --models "$m" --runs 3
  publish "${NAME[$m]}, 64K window: E2 runs 1-3"
done

kill_server
rm -f "$STATE/.loaded"
# Raw responses and workspaces are git-ignored; keep a compressed copy of the 64K ones so the
# paper's statements about them can be checked on the main machine.
dirs=()
for m in "${MODELS[@]}"; do
  for d in raw workspaces; do [ -d "runs/e2/$d/$m" ] && dirs+=("runs/e2/$d/$m"); done
done
[ ${#dirs[@]} -gt 0 ] && tar -czf "$STATE/e2_64k_raw_workspaces.tar.gz" "${dirs[@]}"
if [ ${#FAILED[@]} -eq 0 ]; then
  log "run_64k: done"
  publish "64K window: done"
else
  log "run_64k: finished with failures: ${FAILED[*]}"
  publish "64K window: partial (failed: ${FAILED[*]})"
fi
