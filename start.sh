#!/usr/bin/env bash
# Dual-Mac Control Script for MiMo-V2.6-Pro-MOPD Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA Engine
# Rank 0 (local): FastAPI HTTP server + TP=2 half + Rank-0 Q8_0/Q4_0 5L DFlash
# Rank 1 (PEER_HOST): Native C++ worker (0% idle CPU via TCP side-channel + 4-rail TB5 RDMA)
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
if [[ -f "$DIR/.env" ]]; then set -a; source "$DIR/.env"; set +a; fi

HOST="${HOST:-${MIMO_PRO_HOST:-0.0.0.0}}"
PORT="${PORT:-${MIMO_PRO_PORT:-8124}}"
MAX_CTX="${MAX_CTX:-${MIMO_PRO_MAX_CTX:-1048576}}"
SLOTS="${SLOTS:-${MIMO_PRO_SLOTS:-16}}"
RDMA_PORT="${RDMA_PORT:-${MIMO_PRO_RDMA_PORT:-52564}}"
PEER_IP="${RANK0_IP:-${MIMO_PRO_PEER_IP:-192.168.0.1}}"
DEV0="${RDMA_DEV0:-${MIMO_PRO_DEV0:-rdma_en13}}"
DEV1="${RDMA_DEV1:-${MIMO_PRO_DEV1:-rdma_en4}}"
DEV2="${RDMA_DEV2:-${MIMO_PRO_DEV2:-rdma_en3}}"
DEV3="${RDMA_DEV3:-${MIMO_PRO_DEV3:-rdma_en2}}"

REMOTE_HOST="${PEER_HOST:-${MIMO_PRO_REMOTE:-mac-rank1}}"
REMOTE_DIR="${PEER_ROOT:-${MIMO_PRO_REMOTE_DIR:-\$HOME/mimo-pro-metal}}"
MODEL_DIR_R0="${MODEL_DIR:-${MIMO_PRO_MODEL_DIR:-$HOME/models/MiMo-V2.6-Pro-MOPD}}"
MODEL_DIR_R1="${PEER_MODEL_DIR:-${MIMO_PRO_REMOTE_MODEL_DIR:-$MODEL_DIR_R0}}"
PYTHON_BIN="${PYTHON_BIN:-${MIMO_PRO_PYTHON:-$DIR/.venv/bin/python}}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
WORKER_LOG_FILE="$LOG_DIR/worker-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
WORKER_SSH_PID_FILE="$LOG_DIR/worker-ssh-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

export MIMO_DFLASH_PRUNER="${MIMO_DFLASH_PRUNER:-bayes}"
export MIMO_DFLASH_TAU="${MIMO_DFLASH_TAU:-0.65}"
export MIMO_BATCH_K="${MIMO_BATCH_K:-0}"
export MIMO_DFLASH_QUANT="${MIMO_DFLASH_QUANT:-q4}"
export MIMO_DFLASH_NAX="${MIMO_DFLASH_NAX:-0}"
export MIMO_CPU_NORM="${MIMO_CPU_NORM:-1}"
export MIMO_RDMA_STREAM="${MIMO_RDMA_STREAM:-1}"
export MIMO_SPIN_WAIT_MS="${MIMO_SPIN_WAIT_MS:-5}"
export MIMO_DFLASH_TREE="${MIMO_DFLASH_TREE:-2}"
export MIMO_R1_KEEPALIVE="${MIMO_R1_KEEPALIVE:-24}"
export MIMO_PLD="${MIMO_PLD:-1}"
export MIMO_MOE_SPLIT_THRESH="${MIMO_MOE_SPLIT_THRESH:-1}"
export MIMO_DB_PREFILL="${MIMO_DB_PREFILL:-1}"
export MIMO_RUNTIME_METAL="${MIMO_RUNTIME_METAL:-0}"
USE_PY_SERVER="${MIMO_PRO_USE_PYTHON_SERVER:-0}"

resolve_remote_dir() {
  if [[ "$REMOTE_DIR" == '$HOME/'* ]]; then
    local rhome
    rhome="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" 'printf %s "$HOME"' 2>/dev/null || true)"
    if [[ -n "$rhome" ]]; then
      REMOTE_DIR="${rhome}${REMOTE_DIR#\$HOME}"
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_build() {
  make -j8
}

cmd_sync() {
  resolve_remote_dir
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"
  rsync -a --exclude .venv --exclude .git --exclude logs --exclude .DS_Store ./ "$REMOTE_HOST:$REMOTE_DIR/"
  echo "Synced mimo-pro-metal to $REMOTE_HOST:$REMOTE_DIR/"
}

cmd_start() {
  if url_ready; then echo "mimo-pro-metal already running at ${URL}"; return 0; fi
  resolve_remote_dir

  caffeinate -u -t 2 >/dev/null 2>&1 </dev/null &
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "caffeinate -u -t 2 >/dev/null 2>&1 </dev/null &" >/dev/null 2>&1 || true

  if [[ "$USE_PY_SERVER" == "1" || ! -x "$DIR/build/mimo-pro-http" ]]; then
    nohup "$PYTHON_BIN" -u "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR_R0" \
      --max-ctx "$MAX_CTX" \
      --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" \
      --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup "$DIR/build/mimo-pro-http" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR_R0" \
      --max-ctx "$MAX_CTX" --slots "$SLOTS" \
      --repo-dir "$DIR" --python "$PYTHON_BIN" \
      --metallib "$DIR/build/mimo_pro.metallib" \
      --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" \
      --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  local r0_pid=$!
  echo "$r0_pid" >"$PID_FILE"
  nohup /usr/bin/caffeinate -is -w "$r0_pid" >/dev/null 2>&1 </dev/null &

  for _ in $(seq 1 60); do
    lsof -nP -iTCP:"$RDMA_PORT" -sTCP:LISTEN >/dev/null 2>&1 && break
    sleep 0.25
  done

  local kv_pool_env=""
  if [[ -n "${MIMO_KV_POOL_TOKENS:-}" ]]; then
    kv_pool_env="MIMO_KV_POOL_TOKENS='${MIMO_KV_POOL_TOKENS}' "
  fi

  nohup ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 "$REMOTE_HOST" \
    "${kv_pool_env}MIMO_CPU_NORM='$MIMO_CPU_NORM' MIMO_RDMA_STREAM='$MIMO_RDMA_STREAM' MIMO_SPIN_WAIT_MS='$MIMO_SPIN_WAIT_MS' MIMO_MOE_SPLIT_THRESH='$MIMO_MOE_SPLIT_THRESH' MIMO_DB_PREFILL='$MIMO_DB_PREFILL' MIMO_RUNTIME_METAL='$MIMO_RUNTIME_METAL' /usr/bin/caffeinate -is taskpolicy -t 0 -l 0 '$REMOTE_DIR/build/mimo-pro-test' \
      --rank 1 --world-size 2 --worker \
      --model '$MODEL_DIR_R1' \
      --metallib '$REMOTE_DIR/build/mimo_pro.metallib' \
      --max-ctx '$MAX_CTX' \
      --peer-ip '$PEER_IP' --rdma-port '$RDMA_PORT' \
      --dev0 '$DEV0' --dev1 '$DEV1' --dev2 '$DEV2' --dev3 '$DEV3'" \
    </dev/null >>"$WORKER_LOG_FILE" 2>&1 &
  echo $! >"$WORKER_SSH_PID_FILE"

  for _ in $(seq 1 240); do
    if url_ready; then echo "mimo-pro-metal ready at ${URL}"; return 0; fi
    sleep 0.5
  done
  echo "ERROR: mimo-pro-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  tail -n 30 "$WORKER_LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  if [[ -f "$WORKER_SSH_PID_FILE" ]]; then
    wpid="$(cat "$WORKER_SSH_PID_FILE" 2>/dev/null || true)"
    [[ -n "$wpid" ]] && kill "$wpid" 2>/dev/null || true
    rm -f "$WORKER_SSH_PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "pkill -f 'mimo-pro-test.*--worker' 2>/dev/null || true" 2>/dev/null || true

  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
  pkill -9 -f "mimo-pro-metal/server.py" 2>/dev/null || true
  pkill -9 -f "mimo-pro-metal/build/mimo-pro-http" 2>/dev/null || true
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "pkill -9 -f 'mimo-pro-test.*--worker' 2>/dev/null || true" 2>/dev/null || true
}

usage() {
  cat <<'EOF'
Usage: ./start.sh {build|sync|start|stop|restart|status|logs}

Environment Variables:
  PEER_HOST / MIMO_PRO_REMOTE           Rank 1 SSH alias (default: mac-rank1)
  PEER_ROOT / MIMO_PRO_REMOTE_DIR       Rank 1 install dir (default: $HOME/mimo-pro-metal)
  MODEL_DIR / MIMO_PRO_MODEL_DIR        MiMo-V2.6-Pro-MOPD dir on Rank 0 (default: $HOME/models/MiMo-V2.6-Pro-MOPD)
  PEER_MODEL_DIR / MIMO_PRO_REMOTE_MODEL_DIR  Model dir on Rank 1 (default: MODEL_DIR)
  HOST / PORT / MAX_CTX                 HTTP bind host (0.0.0.0), port (8124), context (1048576)
  MIMO_KV_POOL_TOKENS                   Elastic Paged-1024 KV pool token budget (default: 1048576)
  MM_SIDECAR_DIR                        Multimodal sidecar dir (auto-detected on Rank 0; lazy spawn)
  RANK0_IP / RDMA_PORT / RDMA_DEV0..3   TB5 RDMA handshake IP (192.168.0.1), port (52564), HCAs
  MIMO_DFLASH_QUANT                     DFlash draft quantization: q8 (default) or q4
  MIMO_DFLASH_PRUNER / MIMO_DFLASH_TAU  Bayes-Martingale pruner (default: bayes / 0.65)
  MIMO_BATCH_MAX_M / MIMO_CPU_NORM      Max verify batch size (24) & CPU-fused AllReduce+RMSNorm (1)
EOF
}

case "${1:-}" in
  build) cmd_build ;;
  sync) cmd_sync ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 8; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  logs) tail -f "$LOG_FILE" "$WORKER_LOG_FILE" ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac
