#!/usr/bin/env bash
# Edited-history controls for E2 (added 2026-12-18 after the SE4ALL reviews; exploratory). For
# every padded checkpoint a session completed, the step is replayed from S_{t-1} with the
# session's own history: whole (arm same_history, the reference), minus its pressure steps (arm
# no_pressure) or minus the steps it ended without a tool call (arm no_idle). Method and outputs:
# harness/e2_history_controls.py. Run the three arms in one go: the reference has to come from
# the same machine and server as the arms it is compared with.
#
#   bash experiments/local/run_history_controls.sh --dry-run    # plan and checks; loads no model, writes nothing
#   nohup setsid bash experiments/local/run_history_controls.sh > /dev/null 2>&1 &
#   tail -f experiments/runs/local_pipeline/pipeline.log
#
# Defaults (override in the environment): MODEL=local-qwen3-8b  RUNS=0,1,2
#   ARMS=same_history,no_pressure,no_idle
#   PROFILE      server profile of local/serve_llamacpp.sh (default: the E2 profile of MODEL)
#   DEVICE       the device the server may use (llama-server --device), by its name in the device
#                list the dry run prints. Unset, llama.cpp spreads the model over every device it
#                finds. The study ran on one card: set DEVICE on a machine with more than one.
#   LLAMA_SERVER, MODELS_DIR   as in local/serve_llamacpp.sh
#   LOCAL_LOG_DIR ($HOME/opt/logs)   SKIP_SHA=1 skips the GGUF checksum   NO_EVAL=1 leaves rows unscored
#
# The machine need not be the study's (RUNBOOK.md, section 4): every start of the server writes
# runs/local_pipeline/histctl_<model>.machine.json (local/machine_record.py) with the cards, the
# driver and the llama.cpp build that make the calls.
#
# A run stops any llama-server on port 11434, loads MODEL, makes the calls and scores the rows
# (the server stays up while scoring, as in local/run_local.sh), then stops the server. Like
# run_local.sh it is resumable: every answered request is a cache hit on the next pass, a pass
# counts only if no request failed (local/step_errors.py), and up to four passes are made. Done
# leaves runs/local_pipeline/histctl_<model>.done; delete it to run again. Nothing is committed
# or pushed: the last lines say which files hold the result.
set -uo pipefail
EXP=$(cd "$(dirname "$0")/.." && pwd)
PY="$EXP/.venv/bin/python"
SERVE="$EXP/local/serve_llamacpp.sh"
STATE="$EXP/runs/local_pipeline"
LOGS=${LOCAL_LOG_DIR:-$HOME/opt/logs}
MODEL=${MODEL:-local-qwen3-8b}
RUNS=${RUNS:-0,1,2}
ARMS=${ARMS:-same_history,no_pressure,no_idle}
DEVICE=${DEVICE:-}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/opt/llama.cpp/llama-b12004/llama-server}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
case "$MODEL" in                        # E2 ran these two on their text-only 32K profiles
  local-ministral3-8b) DEFAULT_PROFILE=local-ministral3-8b-text ;;
  local-gemma3-4b)     DEFAULT_PROFILE=local-gemma3-4b-text ;;
  *)                   DEFAULT_PROFILE=$MODEL ;;
esac
PROFILE=${PROFILE:-$DEFAULT_PROFILE}
DONE="$STATE/histctl_$MODEL.done"
NAME="histctl_$MODEL"
SERVER_PID=
LOG_FROM=0
DRY=0
case "${1:-}" in
  --dry-run) DRY=1 ;;
  "") ;;
  *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac
cd "$EXP" || exit 1

CTL=("$PY" -m harness.e2_history_controls --models "$MODEL" --runs "$RUNS" --arms "$ARMS")
[ "${NO_EVAL:-0}" = 1 ] && CTL+=(--no-eval)

log() {       # a dry run writes nothing, not even the pipeline log
  if [ $DRY -eq 1 ]; then echo "$*"; else echo "$(date -Is) $*" | tee -a "$STATE/pipeline.log"; fi
}

model_field() {   # key path in config/models.yaml for MODEL, e.g. provider_model_id or gguf.file
  "$PY" - "$MODEL" "$1" <<'PYEOF' 2>/dev/null
import sys
from harness import config
v = config.model(sys.argv[1])
for part in sys.argv[2].split("."):
    v = (v or {}).get(part) if isinstance(v, dict) else None
print(v if v is not None else "")
PYEOF
}

healthy() {   # alias -> 0 if the server is up and serves that alias (as in run_local.sh)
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

pipeline_running() {   # 0 if a process runs local/run_local.sh (or its .active copy) as its script
  "$PY" - <<'PYEOF' 2>/dev/null
import pathlib, re, sys
pat = re.compile(r"(^|/)run_local(\.active)?\.sh$")
for p in pathlib.Path("/proc").iterdir():
    if not p.name.isdigit():
        continue
    try:
        argv = (p / "cmdline").read_bytes().split(b"\0")
    except OSError:
        continue
    if any(pat.search(a.decode("utf-8", "replace")) for a in argv[:3]):
        sys.exit(0)
sys.exit(1)
PYEOF
}

port_taken() {   # 0 if something accepts connections on 127.0.0.1:11434
  "$PY" -c "import socket, sys; s = socket.socket(); s.settimeout(2); sys.exit(0 if s.connect_ex(('127.0.0.1', 11434)) == 0 else 1)" 2>/dev/null
}

server_pids() {  # llama-server processes on port 11434, found by process name: a shell or editor
                 # whose command line merely contains the words is never matched
  local p
  for p in $(pgrep -x llama-server 2>/dev/null); do
    tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- "--port 11434" && echo "$p"
  done
}

kill_server() {  # the server this script started, and any other llama-server on the port
  local p
  for p in ${SERVER_PID:-} $(server_pids); do kill "$p" 2>/dev/null; done
  SERVER_PID=
  sleep 5
}

launch() {    # start PROFILE (on DEVICE, if set) and wait until it serves ALIAS (up to 6 minutes)
  kill_server
  LOG_FROM=0                                    # where this start begins in the server log
  [ -f "$LOGS/server_$PROFILE.log" ] && LOG_FROM=$(wc -l < "$LOGS/server_$PROFILE.log")
  nohup bash "$SERVE" "$PROFILE" ${DEVICE:+--device "$DEVICE"} >> "$LOGS/server_$PROFILE.log" 2>&1 &
  SERVER_PID=$!                                 # the serve script execs llama-server: same pid
  for _ in $(seq 1 120); do
    healthy "$ALIAS" && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || return 1      # died while loading
    sleep 3
  done
  return 1
}

record_machine() {   # which cards, driver and llama.cpp build serve this start; never stops the run
  if "$PY" "$EXP/local/machine_record.py" --out "$STATE/$NAME.machine.json" --llama-server "$LLAMA_SERVER" \
       --profile "$PROFILE" ${DEVICE:+--device "$DEVICE"} --alias "$ALIAS" \
       --server-log "$LOGS/server_$PROFILE.log" --server-log-from "$LOG_FROM" >> "$LOGS/$NAME.log" 2>&1
  then log "machine record: runs/local_pipeline/$NAME.machine.json"
  else log "machine record: not written (see $LOGS/$NAME.log)"; fi
}

device_names() {   # names in the output of llama-server --list-devices, one per line ("Vulkan0", "CUDA1", ...)
  "$LLAMA_SERVER" --list-devices 2>/dev/null | sed -n 's/^[[:space:]]*\([A-Za-z_][A-Za-z_]*[0-9][0-9]*\):.*/\1/p'
}

# ------------------------------------------------------------------ checks (no model call)
PROBLEMS=0
ok()   { echo "  ok       $*"; }
bad()  { echo "  MISSING  $*"; PROBLEMS=$((PROBLEMS + 1)); }
stop() { echo "  BLOCKED  $*"; PROBLEMS=$((PROBLEMS + 1)); }
note() { echo "  note     $*"; }

checks() {
  echo "prerequisites for $MODEL (profile $PROFILE), runs $RUNS, arms $ARMS:"
  if [ -x "$PY" ]; then ok "python environment $PY"; else bad "python environment $PY (README: Quick start)"; return; fi
  ALIAS=$(model_field provider_model_id)
  GGUF=$(model_field gguf.file)
  SHA=$(model_field gguf.sha256)
  if [ -n "$ALIAS" ]; then ok "model alias $ALIAS (config/models.yaml)"; else bad "model $MODEL in config/models.yaml"; return; fi
  if pipeline_running; then
    stop "local/run_local.sh is running: its watchdog owns the server; wait for it or stop it first"
  else ok "no other local pipeline is running"; fi
  if grep -q "^  $PROFILE)" "$SERVE" 2>/dev/null; then ok "server profile $PROFILE in local/serve_llamacpp.sh"
  else bad "server profile $PROFILE in local/serve_llamacpp.sh (set PROFILE)"; fi
  if [ -x "$LLAMA_SERVER" ]; then
    ok "llama-server $LLAMA_SERVER"
    local names n d
    names=$(device_names)
    n=$(printf '%s' "$names" | grep -c . || true)
    if [ "$n" -gt 0 ]; then
      note "devices llama-server can use ($n):"
      "$LLAMA_SERVER" --list-devices 2>/dev/null | grep -E '^[[:space:]]*[A-Za-z_]+[0-9]+:' | sed 's/^[[:space:]]*/             /'
    else note "no device name read from 'llama-server --list-devices'; run it by hand to see what the server can use"; fi
    if [ -n "$DEVICE" ]; then
      for d in ${DEVICE//,/ }; do
        if [ "$n" -eq 0 ]; then note "DEVICE=$d could not be checked against the device list"
        elif printf '%s\n' "$names" | grep -qxF -- "$d"; then ok "the server will be limited to $d (--device)"
        else bad "DEVICE=$d is not in the device list above"; fi
      done
    elif [ "$n" -gt 1 ]; then
      note "DEVICE is not set: llama.cpp will spread the model over these $n devices. The study ran on one card; set DEVICE=<name>"
    fi
  else bad "llama-server at $LLAMA_SERVER (set LLAMA_SERVER)"; fi
  if [ -n "$GGUF" ] && [ -f "$MODELS_DIR/$GGUF" ]; then
    if [ "${SKIP_SHA:-0}" = 1 ] || [ -z "$SHA" ]; then ok "model file $MODELS_DIR/$GGUF (checksum not checked)"
    elif [ "$(sha256sum "$MODELS_DIR/$GGUF" | cut -d' ' -f1)" = "$SHA" ]; then ok "model file $MODELS_DIR/$GGUF (sha256 as pinned)"
    else bad "model file $MODELS_DIR/$GGUF has another sha256 than config/models.yaml pins"; fi
  else bad "model file $MODELS_DIR/${GGUF:-<gguf.file not set>} (set MODELS_DIR)"; fi
  if [ "${NO_EVAL:-0}" = 1 ]; then note "NO_EVAL=1: rows will not be scored"
  elif "$PY" -c "import playwright" 2>/dev/null && [ -f "$EXP/node_modules/axe-core/axe.min.js" ]; then ok "browser stack for scoring (Playwright, axe-core)"
  else bad "browser stack for scoring (Playwright or node_modules/axe-core; or run with NO_EVAL=1 and score later)"; fi
  if [ -d "$EXP/runs/cache" ]; then note "response cache present: answered requests will be replayed"
  else note "no response cache yet (runs/cache): every control is a new request"; fi
  if healthy "$ALIAS"; then note "a server already serves $ALIAS on port 11434; a run restarts it with profile $PROFILE"
  elif [ -n "$(server_pids)" ]; then note "another llama-server is on port 11434; a run stops it"
  elif port_taken; then stop "port 11434 is held by another program (for example ollama serve); stop that first"
  else ok "port 11434 is free"; fi
  [ -e "$DONE" ] && note "$(basename "$DONE") exists: a run does nothing until it is deleted"
  echo "plan and inputs (harness.e2_history_controls --dry-run):"
  if "${CTL[@]}" --dry-run; then ok "transcripts and S_(t-1) for every control"; else bad "transcripts or S_(t-1) (see the lines above)"; fi
}

checks
if [ $DRY -eq 1 ]; then
  if [ $PROBLEMS -eq 0 ]; then echo "dry run: ready. Start with: nohup setsid bash $0 > /dev/null 2>&1 &"
  else echo "dry run: $PROBLEMS problem(s) above; nothing was started or written"; fi
  exit $(( PROBLEMS > 0 ))
fi
if [ $PROBLEMS -gt 0 ]; then echo "not started: $PROBLEMS problem(s) above" >&2; exit 1; fi
if [ -e "$DONE" ]; then echo "$(basename "$DONE") exists: already done (delete it to run again)"; exit 0; fi

# ------------------------------------------------------------------ run
mkdir -p "$STATE" "$LOGS"
trap 'kill_server' EXIT
log "history controls start (pid $$): $MODEL runs $RUNS arms $ARMS device ${DEVICE:-not set}"
RC=1
for k in 1 2 3 4; do
  if ! healthy "$ALIAS" || [ $k -eq 1 ]; then
    log "server: start $PROFILE"
    if ! launch; then log "server: $PROFILE failed to start (see $LOGS/server_$PROFILE.log)"; sleep 60; continue; fi
    record_machine
  fi
  since=$(date -u +%Y-%m-%dT%H:%M:%S)
  t0=$(date +%s)
  log "start $NAME.pass$k: ${CTL[*]:1}"
  "${CTL[@]}" >> "$LOGS/$NAME.log" 2>&1
  rc=$?
  gate=$("$PY" "$EXP/local/step_errors.py" "$since" 2>&1); g=$?
  log "end   $NAME.pass$k rc=$rc ($(( ($(date +%s) - t0) / 60 )) min); $gate"
  [ $rc -eq 0 ] || tail -15 "$LOGS/$NAME.log" >> "$STATE/pipeline.log"
  if [ $rc -eq 0 ] && [ $g -eq 0 ]; then touch "$DONE"; RC=0; break; fi
  [ $k -lt 4 ] && sleep 60
done
if [ $RC -eq 0 ]; then
  log "history controls done: runs/e2/scores/steps_history_controls.jsonl"
  echo "Result files: experiments/runs/e2/scores/steps_history_controls.jsonl (+ .meta.json when scored),"
  echo "the new lines of experiments/runs/e2/calls.jsonl and experiments/runs/local_pipeline/, which holds"
  echo "$NAME.machine.json (the machine that made the calls). Raw responses are under"
  echo "experiments/runs/e2/raw/ (not in git). Commit and push them yourself; this script does not."
  echo "Then: experiments/RUNBOOK.md, section 4, \"After the run\" (the analysis reads these files)."
else
  log "history controls: not done after 4 passes (see $LOGS/$NAME.log)"
fi
exit $RC
