#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${ROOT_DIR}/.promethevs.pids"

if [[ ! -f "${PID_FILE}" ]]; then
    echo "[stop_engine] No ${PID_FILE} found."
    exit 0
fi

while IFS= read -r pid; do
    [[ -z "${pid}" ]] && continue
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[stop_engine] Stopping PID ${pid}..."
        kill -TERM "${pid}" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! kill -0 "${pid}" 2>/dev/null; then
                break
            fi
            sleep 0.25
        done
        if kill -0 "${pid}" 2>/dev/null; then
            echo "[stop_engine] Force killing PID ${pid}..."
            kill -KILL "${pid}" 2>/dev/null || true
        fi
    fi
done < "${PID_FILE}"

rm -f "${PID_FILE}"
echo "[stop_engine] Stopped."
