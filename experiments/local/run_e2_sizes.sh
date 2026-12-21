#!/usr/bin/env bash
# Long sessions (E2) with two sizes of one model family (added 2026-12-19, after the reviews;
# exploratory; plan, measures and reporting rule: DEVIATIONS.md, 2026-12-19). Qwen3 14B does not
# fit one card, so it runs on the second computer, split over its two 11 GB cards. Qwen3 8B runs
# there again, because the published 8B sessions come from the study machine.
#
# Since 2026-12-20 the script also runs Qwen4-35B-A3B (plan and reporting rule: DEVIATIONS.md,
# 2026-12-20), in a checkout of its own: MODELS=local-qwen4-35b-a3b bash experiments/local/run_e2_sizes.sh
# and, in a third checkout, the same model with a larger window (key local-qwen4-35b-a3b-w256k).
#
#   bash experiments/local/run_e2_sizes.sh --dry-run    # checks and plan; loads no model, writes nothing
#   nohup setsid bash experiments/local/run_e2_sizes.sh > /dev/null 2>&1 &
#   bash experiments/local/run_e2_sizes.sh --status     # how far the sessions are
#
# For each model, in the order of MODELS: (1) pilot: the first 6 positions of run 0 with fresh
# controls (harness.e2_run --pilot); (2) gate: a pilot without any tool call, or with more than
# 20 % malformed calls, ends the work on that model; (3) runs 0 to 2 (seeds 101, 202, 303) with
# fresh and padded controls in one invocation, scored at the end. The full run replays the
# pilot's answers from the response cache.
#
# Use a checkout of its own whose runs/ holds nothing of the study: the response cache does not
# know which computer gave an answer, and rows of local-qwen3-8b would replace the published
# ones. The script refuses to start if runs/ holds calls made before this plan.
#
# Safe to start again after an interruption (a restart of the computer, for example): every
# answered request is a cache hit, finished stages leave a .done file in runs/local_pipeline/.
# A stage counts only if no request failed (local/step_errors.py; a full context window is an
# outcome, not a failure) and is tried up to four times, each time with a fresh server. Only the
# llama-server this script started is ever stopped. Nothing is committed or pushed.
#
# Environment: MODELS ("local-qwen3-14b local-qwen3-8b")  LLAMA_SERVER, MODELS_DIR as in
#   local/serve_llamacpp.sh  LLAMA_SERVER_QWEN4 (llama.cpp b13525)  LOCAL_LOG_DIR ($HOME/opt/logs)
#   SKIP_SHA=1 skips the checksums
set -uo pipefail
EXP=$(cd "$(dirname "$0")/.." && pwd)
PY="$EXP/.venv/bin/python"
SERVE="$EXP/local/serve_llamacpp.sh"
STATE="$EXP/runs/local_pipeline"
LOGS=${LOCAL_LOG_DIR:-$HOME/opt/logs}
MODELS=${MODELS:-local-qwen3-14b local-qwen3-8b}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/opt/llama.cpp/llama-b12004/llama-server}
LLAMA_SERVER_QWEN4=${LLAMA_SERVER_QWEN4:-$HOME/opt/llama.cpp/llama-b13525/llama-server}
MODELS_DIR=${MODELS_DIR:-$HOME/models}
export MODELS_DIR
PLAN_TIME=2026-12-19T15:00:00+00:00       # no call of this run can be older
PIDFILE="$STATE/.e2sizes_server.pid"
SERVER_PID=
LOG_FROM=0
MODE=run
case "${1:-}" in
  --dry-run) MODE=dry ;;
  --status) MODE=status ;;
  "") ;;
  *) echo "usage: $0 [--dry-run|--status]" >&2; exit 2 ;;
esac
cd "$EXP" || exit 1

devices_for() {   # model -> the cards its server may use (names of llama-server --list-devices)
  case "$1" in
    local-qwen3-14b) echo "Vulkan0,Vulkan1" ;;       # 9.0 GB of weights plus the KV cache: both cards
    local-qwen4-35b-a3b*) echo "Vulkan0,Vulkan1" ;;  # about 21 GB of weights: both cards and some system RAM
    *)               echo "Vulkan1" ;;               # one card, as in the study; not the display's card
  esac
}

split_for() {     # model -> how the layers are spread, when there is more than one card
  case "$1" in
    local-qwen3-14b) echo "--split-mode layer --tensor-split 1,1" ;;
    local-qwen4-35b-a3b) echo "--split-mode layer --tensor-split 1,1" ;;
    local-qwen4-35b-a3b-w256k) echo "--split-mode layer --tensor-split 25,15" ;;   # the first 15 layers keep their experts in RAM
  esac
}

server_for() {    # model -> its llama-server: the study's release, except for a model that is newer than it
  case "$1" in
    local-qwen4-35b-a3b*) echo "$LLAMA_SERVER_QWEN4" ;;
    *)                    echo "$LLAMA_SERVER" ;;
  esac
}

one_by_one() {    # model -> 0 if its three sessions run one after another instead of side by side
  case "$1" in local-qwen4-35b-a3b-w256k) return 0 ;; *) return 1 ;; esac
}

log() { echo "$(date -Is) $*" | tee -a "$STATE/pipeline.log"; }

model_field() {   # model, key path in config/models.yaml, e.g. provider_model_id or gguf.file
  "$PY" - "$1" "$2" <<'PYEOF' 2>/dev/null
import sys
from harness import config
v = config.model(sys.argv[1])
for part in sys.argv[2].split("."):
    v = (v or {}).get(part) if isinstance(v, dict) else None
print(v if v is not None else "")
PYEOF
}

model_files() {   # model -> "sha256 file" for every file of the model (a large GGUF comes in parts)
  "$PY" - "$1" <<'PYEOF' 2>/dev/null
import sys
from harness import config
g = config.model(sys.argv[1])["gguf"]
for name, sha in {g["file"]: g["sha256"], **(g.get("parts") or {})}.items():
    print(sha, name)
PYEOF
}

healthy() {       # alias -> 0 if the server is up and serves that alias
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

port_taken() {    # 0 if something accepts connections on 127.0.0.1:11434
  "$PY" -c "import socket, sys; s = socket.socket(); s.settimeout(2); sys.exit(0 if s.connect_ex(('127.0.0.1', 11434)) == 0 else 1)" 2>/dev/null
}

is_our_server() { # pid -> 0 if it is a llama-server on our port (a pid can be reused after a restart)
  [ -n "${1:-}" ] && [ "$(cat "/proc/$1/comm" 2>/dev/null)" = llama-server ] \
    && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q -- "--port 11434"
}

stop_server() {   # only the server this script started, in this run or in one that was cut off
  local pid=${SERVER_PID:-$(cat "$PIDFILE" 2>/dev/null)}
  if is_our_server "$pid"; then
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 30); do is_our_server "$pid" || break; sleep 1; done
    is_our_server "$pid" && kill -9 "$pid" 2>/dev/null && sleep 2
  fi
  SERVER_PID=
  rm -f "$PIDFILE"
}

launch() {        # start the server of $MODEL and wait until it answers (up to 10 minutes)
  local log_file="$LOGS/server_e2sizes_$MODEL.log"
  stop_server
  if port_taken; then log "server: port 11434 is held by another program; not started"; return 1; fi
  LOG_FROM=0
  [ -f "$log_file" ] && LOG_FROM=$(wc -l < "$log_file")
  # shellcheck disable=SC2046  # the split options are separate words on purpose
  LLAMA_SERVER=$(server_for "$MODEL") nohup bash "$SERVE" "$MODEL" --device "$(devices_for "$MODEL")" $(split_for "$MODEL") >> "$log_file" 2>&1 9>&- &
  SERVER_PID=$!                                   # the serve script execs llama-server: same pid
  echo "$SERVER_PID" > "$PIDFILE"
  for _ in $(seq 1 200); do
    healthy "$ALIAS" && return 0
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    sleep 3
  done
  return 1
}

record_start() {  # which machine and cards serve this start, with which options; never stops the run
  "$PY" local/machine_record.py --out "$STATE/e2sizes_$MODEL.machine.json" --llama-server "$(server_for "$MODEL")" \
     --profile "$MODEL" --device "$(devices_for "$MODEL")" --alias "$ALIAS" \
     --server-log "$LOGS/server_e2sizes_$MODEL.log" --server-log-from "$LOG_FROM" >> "$LOGS/e2sizes_$MODEL.log" 2>&1 \
     || log "machine record: not written (see $LOGS/e2sizes_$MODEL.log)"
  "$PY" - "$STATE/e2sizes_$MODEL.starts.jsonl" "$SERVER_PID" <<'PYEOF' || log "server options: not recorded"
import datetime as dt, json, pathlib, subprocess, sys
argv = [a for a in pathlib.Path(f"/proc/{sys.argv[2]}/cmdline").read_bytes().decode().split("\0") if a]
smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
row = {"started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
       "argv": [pathlib.Path(a).name if a.startswith("/") else a for a in argv],   # file names only, no folder
       "cards_after_loading": smi}
with open(sys.argv[1], "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
PYEOF
}

stage() {         # name, command...: up to four passes, each on a fresh server; 0 when one leaves no failed request
  local name=$1 k since t0 rc gate g; shift
  for k in 1 2 3 4; do
    log "server: start $MODEL on $(devices_for "$MODEL") ($name, pass $k)"
    if ! launch; then
      log "server: $MODEL failed to start (see $LOGS/server_e2sizes_$MODEL.log)"; stop_server; sleep 60; continue
    fi
    record_start
    since=$(date -u +%Y-%m-%dT%H:%M:%S); t0=$(date +%s)
    log "start $name.pass$k: ${*:2}"
    "$@" >> "$LOGS/e2sizes_$MODEL.log" 2>&1; rc=$?
    gate=$("$PY" local/step_errors.py "$since" 2>&1); g=$?
    log "end   $name.pass$k rc=$rc ($(( ($(date +%s) - t0) / 60 )) min); $gate"
    [ $rc -eq 0 ] || tail -15 "$LOGS/e2sizes_$MODEL.log" >> "$STATE/pipeline.log"
    stop_server
    if [ $rc -eq 0 ] && [ $g -eq 0 ]; then return 0; fi
    [ $k -lt 4 ] && sleep 60
  done
  return 1
}

# ------------------------------------------------------------------ checks (no model call)
PROBLEMS=0
ok()  { echo "  ok       $*"; }
bad() { echo "  PROBLEM  $*"; PROBLEMS=$((PROBLEMS + 1)); }

checks() {
  local names m d alias file sha server
  if [ -x "$PY" ]; then ok "python environment"; else bad "python environment $PY (README: Quick start)"; return; fi
  if "$PY" - "$PLAN_TIME" <<'PYEOF'
import datetime as dt, json, pathlib, sys
plan = dt.datetime.fromisoformat(sys.argv[1])
for log in pathlib.Path("runs").glob("*/calls.jsonl"):
    with open(log, encoding="utf-8") as f:
        first = json.loads(f.readline())
    if dt.datetime.fromisoformat(first["started_at"]) < plan:
        print(f"  {log}: first call {first['started_at']}")
        sys.exit(1)
if pathlib.Path("runs/cache").exists() and not list(pathlib.Path("runs").glob("*/calls.jsonl")):
    print("  runs/cache holds answers but there is no call log")
    sys.exit(1)
PYEOF
  then ok "runs/ holds nothing made before this plan"
  else bad "runs/ holds calls of the study: use a checkout of its own"; fi
  for m in $MODELS; do
    alias=$(model_field "$m" provider_model_id); server=$(server_for "$m")
    [ -n "$alias" ] || { bad "$m is not in config/models.yaml"; continue; }
    [ -x "$server" ] || { bad "$m: no llama-server at $server"; continue; }
    names=$("$server" --list-devices 2>/dev/null | sed -n 's/^[[:space:]]*\([A-Za-z_][A-Za-z_]*[0-9][0-9]*\):.*/\1/p')
    ok "$m: llama.cpp $(basename "$(dirname "$server")"), which sees"
    "$server" --list-devices 2>/dev/null | grep -E '^[[:space:]]*[A-Za-z_]+[0-9]+:' | sed 's/^[[:space:]]*/           /'
    grep -q "^  $m)" "$SERVE" || bad "no server profile $m"
    for d in $(devices_for "$m" | tr , ' '); do
      printf '%s\n' "$names" | grep -qxF -- "$d" || bad "$m: card $d is not in the list above"
    done
    while read -r sha file; do
      if [ ! -f "$MODELS_DIR/$file" ]; then bad "$m: no model file $file in MODELS_DIR"
      elif [ "${SKIP_SHA:-0}" = 1 ]; then ok "$m: $file (checksum not checked)"
      elif [ "$(sha256sum "$MODELS_DIR/$file" | cut -d' ' -f1)" = "$sha" ]; then ok "$m: $file (sha256 as pinned)"
      else bad "$m: $file has another sha256 than config/models.yaml pins"; fi
    done < <(model_files "$m")
    ok "$m: on $(devices_for "$m") $(split_for "$m")"
  done
  if "$PY" -c "import playwright" 2>/dev/null && [ -f node_modules/axe-core/axe.min.js ]; then ok "browser stack for scoring"
  else bad "browser stack for scoring (Playwright or node_modules/axe-core)"; fi
  if [ "$(df -Pk "$EXP" | awk 'NR==2 {print int($4 / 1048576)}')" -ge 3 ]; then ok "at least 3 GB free for the run"
  else bad "less than 3 GB free for the run"; fi
  if is_our_server "$(cat "$PIDFILE" 2>/dev/null)"; then ok "a server of an interrupted run is still up; a run stops it"
  elif port_taken; then bad "port 11434 is held by another program; stop that first"
  else ok "port 11434 is free"; fi
}

status() {
  "$PY" - $MODELS <<'PYEOF'
import collections, datetime as dt, json, pathlib, re, sys
ITEM = re.compile(r"^e2/([^/]+)/run(\d+)/pos(\d+)/([^/]+)/([^/]+)/call\d+$")
PADDED = {8, 12, 16, 20, 24}
calls = []
for log in pathlib.Path("runs").glob("*/calls.jsonl"):
    with open(log, encoding="utf-8") as f:
        for line in f:
            try:
                calls.append(json.loads(line))
            except json.JSONDecodeError:      # the line being written right now
                pass
for model in sys.argv[1:]:
    mine = [c for c in calls if c["model_key"] == model]
    ok = [c for c in mine if c["status"] != "error"]
    done = [s for s in ("pilot", "e2") if pathlib.Path(f"runs/local_pipeline/e2sizes_{model}.{s}.done").exists()]
    print(f"{model}: {len(ok)} answers, {len(mine) - len(ok)} failed attempts; finished: {', '.join(done) or 'nothing yet'}")
    for run in range(3):
        pos = collections.defaultdict(set)
        for c in ok:
            m = ITEM.match(c["item_id"])
            if m and int(m[2]) == run:
                pos["padded" if m[5].startswith("padded") else m[5]].add(int(m[3]))
        if pos:
            print(f"  session {run + 1}: at step {max(pos['session'], default=0)} of 24; fresh controls {len(pos['fresh'])}, "
                  f"padded controls {len(pos['padded'])} of at most {len(PADDED)}")
    if ok:
        last = max(dt.datetime.fromisoformat(c["started_at"]) + dt.timedelta(seconds=c["total_s"] or 0) for c in ok)
        tokens = sum(c["output_tokens"] or 0 for c in ok)
        secs = sum(c["total_s"] or 0 for c in ok)
        print(f"  last answer {last.astimezone():%d %b %H:%M}; {tokens:,} tokens written in {secs / 3600:.1f} h of model time")
PYEOF
  tail -4 "$STATE/pipeline.log" 2>/dev/null | cut -c1-220
}

if [ $MODE = status ]; then status; exit 0; fi
checks
if [ $MODE = dry ]; then
  echo "plan, in this order: $MODELS; pilot, gate, then runs 0 to 2 with fresh and padded controls"
  [ $PROBLEMS -eq 0 ] && echo "dry run: ready" || echo "dry run: $PROBLEMS problem(s) above; nothing was started or written"
  exit $(( PROBLEMS > 0 ))
fi
if [ $PROBLEMS -gt 0 ]; then echo "not started: $PROBLEMS problem(s) above" >&2; exit 1; fi

# ------------------------------------------------------------------ run
mkdir -p "$STATE" "$LOGS"
exec 9> "$STATE/.e2sizes.lock"
flock -n 9 || { echo "not started: this script is already running" >&2; exit 1; }
trap 'stop_server' EXIT
trap 'exit 130' INT TERM HUP
log "e2 sizes start (pid $$): $MODELS"
FAILED=
for MODEL in $MODELS; do
  ALIAS=$(model_field "$MODEL" provider_model_id)
  PILOT="$STATE/e2sizes_$MODEL.pilot.done"; DONE="$STATE/e2sizes_$MODEL.e2.done"
  [ -e "$DONE" ] && { log "$MODEL: already done"; continue; }
  if [ ! -e "$PILOT" ]; then
    stage "pilot_$MODEL" "$PY" -m harness.e2_run --pilot --models "$MODEL" || { log "$MODEL: pilot not finished after 4 passes"; FAILED="$FAILED $MODEL"; continue; }
    touch "$PILOT"
  fi
  rate=$("$PY" -c "import json, sys; a = json.load(open('runs/pilot/scores/e2_tool_calls.json'))[sys.argv[1]]['all']; print(a['rate'] if a['tool_calls'] else 'none')" "$MODEL" 2>/dev/null || echo missing)
  log "$MODEL: malformed tool-call rate in the pilot: $rate (gate: no tool call, or above 0.20, means no E2)"
  if [ "$rate" = missing ]; then log "$MODEL: no pilot record"; FAILED="$FAILED $MODEL"; continue; fi
  if [ "$rate" = none ] || ! "$PY" -c "import sys; sys.exit(0 if float(sys.argv[1]) <= 0.20 else 1)" "$rate"; then
    log "$MODEL: gate closed, no sessions"; touch "$DONE"; continue
  fi
  # The harness starts the runs of one invocation side by side and alternates between them. Three
  # conversations of up to 170,000 tokens would push each other out of the server's prompt cache and be
  # read again from the start for most requests, so that model gets one invocation per run. The last
  # invocation finds every answer in the response cache and writes the scores of all three runs.
  if one_by_one "$MODEL"; then
    for R in 0 1 2; do
      stage "e2_${MODEL}_run$R" "$PY" -m harness.e2_run --models "$MODEL" --runs $((R + 1)) --first-run "$R" \
        || { log "$MODEL: run $R not finished after 4 passes"; FAILED="$FAILED $MODEL"; continue 2; }
    done
  fi
  stage "e2_$MODEL" "$PY" -m harness.e2_run --models "$MODEL" --runs 3 || { log "$MODEL: sessions not finished after 4 passes"; FAILED="$FAILED $MODEL"; continue; }
  touch "$DONE"
  log "$MODEL: sessions done"
done
if [ -z "$FAILED" ]; then log "e2 sizes done: runs/e2/scores/steps.jsonl; next: local/e2_sizes_report.py"; exit 0; fi
log "e2 sizes: not finished for$FAILED; start the script again to go on"
exit 1
