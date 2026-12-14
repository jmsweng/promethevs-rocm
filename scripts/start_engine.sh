#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${ROOT_DIR}/.promethevs.pids"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

ENGINE_PORT="${PROMETHEVS_ENGINE_PORT:-8099}"
PROXY_PORT="${PROMETHEVS_PROXY_PORT:-8100}"

FORCE_CPU=0
SERVER_ARGS=()
i=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)
            FORCE_CPU=1
            SERVER_ARGS+=("$1")
            shift
            ;;
        --port)
            ENGINE_PORT="$2"
            SERVER_ARGS+=("$1" "$2")
            shift 2
            ;;
        *)
            SERVER_ARGS+=("$1")
            shift
            ;;
    esac
done

# Check RLIMIT_MEMLOCK
MEMLOCK_LIMIT="$(ulimit -l || echo "unknown")"
echo "[start_engine] RLIMIT_MEMLOCK=${MEMLOCK_LIMIT}"
if [[ "${MEMLOCK_LIMIT}" != "unlimited" && "${MEMLOCK_LIMIT}" != "unknown" ]]; then
    if [[ "${MEMLOCK_LIMIT}" -lt 65536 ]]; then
        echo "[start_engine] WARNING: RLIMIT_MEMLOCK (${MEMLOCK_LIMIT} KiB) is low; io_uring / pinned buffers may fail." >&2
    fi
fi

# Select binary
SERVER_BIN=""
if [[ "${FORCE_CPU}" -eq 0 && -x "${ROOT_DIR}/build-hip/promethevs-server" ]]; then
    SERVER_BIN="${ROOT_DIR}/build-hip/promethevs-server"
elif [[ -x "${ROOT_DIR}/build-cpu/promethevs-server" ]]; then
    SERVER_BIN="${ROOT_DIR}/build-cpu/promethevs-server"
elif [[ -x "${ROOT_DIR}/build-hip/promethevs-server" ]]; then
    SERVER_BIN="${ROOT_DIR}/build-hip/promethevs-server"
else
    echo "[start_engine] ERROR: promethevs-server binary not found in build-hip/ or build-cpu/" >&2
    exit 1
fi

if [[ -f "${PID_FILE}" ]]; then
    echo "[start_engine] Existing ${PID_FILE} found; stopping previous instance first..."
    "${ROOT_DIR}/scripts/stop_engine.sh" || true
fi

echo "[start_engine] Launching ${SERVER_BIN} on port ${ENGINE_PORT}..."
"${SERVER_BIN}" --port "${ENGINE_PORT}" "${SERVER_ARGS[@]}" > "${LOG_DIR}/engine.log" 2>&1 &
ENGINE_PID=$!

echo "[start_engine] Launching proxy/proxy.py on port ${PROXY_PORT}..."
PROMETHEVS_ENGINE_URL="http://127.0.0.1:${ENGINE_PORT}" \
PROMETHEVS_PROXY_PORT="${PROXY_PORT}" \
python3 "${ROOT_DIR}/proxy/proxy.py" > "${LOG_DIR}/proxy.log" 2>&1 &
PROXY_PID=$!

printf "%s\n%s\n" "${ENGINE_PID}" "${PROXY_PID}" > "${PID_FILE}"

wait_health() {
    local name="$1"
    local url="$2"
    local max_tries=60
    for ((t=1; t<=max_tries; t++)); do
        if python3 -c "import urllib.request; urllib.request.urlopen('${url}', timeout=1).read()" >/dev/null 2>&1; then
            echo "[start_engine] ${name} healthy at ${url}"
            return 0
        fi
        sleep 0.5
    done
    echo "[start_engine] ERROR: ${name} failed health check at ${url}" >&2
    return 1
}

if ! wait_health "engine" "http://127.0.0.1:${ENGINE_PORT}/health"; then
    "${ROOT_DIR}/scripts/stop_engine.sh" || true
    exit 1
fi

if ! wait_health "proxy" "http://127.0.0.1:${PROXY_PORT}/health"; then
    "${ROOT_DIR}/scripts/stop_engine.sh" || true
    exit 1
fi

echo "[start_engine] Engine (PID ${ENGINE_PID}) and Proxy (PID ${PROXY_PID}) running."
