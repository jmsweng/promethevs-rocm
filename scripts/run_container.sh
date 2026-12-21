#!/usr/bin/env bash
# Container entrypoint for running promethevs-server (HIP) + OpenAI proxy.py
# inside the ROCm 7.15 runtime image.
set -euo pipefail
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"
export OMP_NUM_THREADS="${PROMETHEVS_OMP_THREADS:-16}"

MODEL_DIR="${PROMETHEVS_MODEL_DIR:-/models/DeepSeek-V4.1-Flash-1214}"
STORES_DIR="${PROMETHEVS_STORES_DIR:-/models/DeepSeek-V4.1-Flash-1214-stores}"
STORES_DIR_NVME1="${PROMETHEVS_STORES_DIR_NVME1:-/models_nvme1/DeepSeek-V4.1-Flash-1214-stores}"
B2_PACK_ARG="${STORES_DIR}/experts.b2pk"
if [[ -f "${STORES_DIR_NVME1}/experts_nvme1.b2pk" ]]; then
    B2_PACK_ARG="${B2_PACK_ARG};${STORES_DIR_NVME1}/experts_nvme1.b2pk"
fi
PLANE_PACK_ARG="${STORES_DIR}/experts.plpk"
if [[ -f "${STORES_DIR_NVME1}/experts_nvme1.plpk" ]]; then
    PLANE_PACK_ARG="${PLANE_PACK_ARG};${STORES_DIR_NVME1}/experts_nvme1.plpk"
fi
ENGINE_PORT="${PROMETHEVS_ENGINE_PORT:-8099}"
PROXY_HOST="${PROMETHEVS_PROXY_HOST:-0.0.0.0}"
PROXY_PORT="${PROMETHEVS_PROXY_PORT:-8100}"
MODEL_ID="${PROMETHEVS_MODEL_ID:-deepseek-v4.1-flash}"
# 32.0 GiB keeps the 62 GiB host completely out of swap (at 36.0 GiB, `free -h`
# showed 8.6 GiB swap in use alongside dense weights + OS + Open WebUI).
CACHE_GB="${PROMETHEVS_CACHE_GB:-32.0}"
MAX_SEQ_LEN="${PROMETHEVS_MAX_SEQ_LEN:-4096}"
LANES="${PROMETHEVS_LANES:-3}"
SCF_MARGIN="${PROMETHEVS_SCF_MARGIN:-0.45}"
SCF_HIST_K="${PROMETHEVS_SCF_HIST_K:-1}"
STATE_DIR="${PROMETHEVS_STATE_DIR:-/models/DeepSeek-V4.1-Flash-1214-stores/states}"

mkdir -p "${STATE_DIR}"

SERVER_BIN="/workspace/build-hip/promethevs-server"
if [[ ! -x "${SERVER_BIN}" ]]; then
    SERVER_BIN="/workspace/build-cpu/promethevs-server"
fi

echo "[promethevs] Loading ${MODEL_ID} from ${MODEL_DIR} (stores=${STORES_DIR}, cache=${CACHE_GB} GiB, ctx=${MAX_SEQ_LEN})..."

"${SERVER_BIN}" \
    --model-dir "${MODEL_DIR}" \
    --b2-pack "${B2_PACK_ARG}" \
    --plane-pack "${PLANE_PACK_ARG}" \
    --codebook "${STORES_DIR}/plane_codebook.bin" \
    --engram-meta "${STORES_DIR}/engram_meta.bin" \
    --cache-gb "${CACHE_GB}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --lanes "${LANES}" \
    --scf-margin "${SCF_MARGIN}" \
    --scf-hist-k "${SCF_HIST_K}" \
    --state-dir "${STATE_DIR}" \
    --port "${ENGINE_PORT}" &
ENGINE_PID=$!

PROXY_PID=""
cleanup() {
    echo "[promethevs] Shutting down..."
    [[ -n "${PROXY_PID}" ]] && kill -TERM "${PROXY_PID}" 2>/dev/null || true
    kill -TERM "${ENGINE_PID}" 2>/dev/null || true
    wait "${ENGINE_PID}" 2>/dev/null || true
    [[ -n "${PROXY_PID}" ]] && wait "${PROXY_PID}" 2>/dev/null || true
    exit 0
}
trap cleanup SIGTERM SIGINT

# Wait for promethevs-server to finish loading weights and bind /health
for ((i=0; i<600; i++)); do
    if ! kill -0 "${ENGINE_PID}" 2>/dev/null; then
        echo "[promethevs] ERROR: promethevs-server exited during startup." >&2
        wait "${ENGINE_PID}"
        exit 1
    fi
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${ENGINE_PORT}/health', timeout=1).read()" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

PROMETHEVS_ENGINE_URL="http://127.0.0.1:${ENGINE_PORT}" \
PROMETHEVS_PROXY_HOST="${PROXY_HOST}" \
PROMETHEVS_PROXY_PORT="${PROXY_PORT}" \
PROMETHEVS_MODEL_ID="${MODEL_ID}" \
PROMETHEVS_ENCODING_PATH="${MODEL_DIR}/encoding/encoding.py" \
python3 /workspace/proxy/proxy.py &
PROXY_PID=$!

wait -n "${ENGINE_PID}" "${PROXY_PID}"
rc=$?
cleanup
exit "${rc}"
