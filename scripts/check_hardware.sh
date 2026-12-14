#!/usr/bin/env bash
set -euo pipefail

# check_hardware.sh -- Inspect CPU, RAM/memlock, AMD ROCm GPU (host or Docker), and NVMe storage.

ARCH="$(uname -m)"
CORES="$(nproc 2>/dev/null || echo 0)"
CPU_MODEL="$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null | sed 's/^[ \t]*//' || echo unknown)"
HAS_AVX2="no"
if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then
    HAS_AVX2="yes"
fi

RAM_GB="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo 0)"
MEMLOCK_RAW="$(ulimit -l 2>/dev/null || echo unknown)"
MEMLOCK_WARN=""
if [[ "$MEMLOCK_RAW" != "unlimited" ]]; then
    # ulimit -l is in KiB on Linux; 50 GB = 50 * 1024 * 1024 = 52428800 KiB
    if [[ "$MEMLOCK_RAW" =~ ^[0-9]+$ ]] && (( MEMLOCK_RAW < 52428800 )); then
        MEMLOCK_WARN="WARN (< 50 GB; set memlock unlimited for io_uring/pinned buffers)"
    fi
fi

# AMD GPU / ROCm detection
GPU_PCI="$(lspci 2>/dev/null | grep -iE 'VGA compatible controller|3D controller|Display controller' | grep -iE 'amd|ati|radeon' | head -n 3 || true)"
ROCM_LOCATION="not found"
ROCM_INFO_SUMMARY="unavailable"
if command -v rocminfo >/dev/null 2>&1; then
    ROCM_LOCATION="host"
    ROCM_INFO_SUMMARY="$(rocminfo 2>/dev/null | grep -E 'Marketing Name:|Name:\s+gfx' | head -n 4 | tr '\n' '; ' || true)"
elif command -v docker >/dev/null 2>&1; then
    ROCM_CONTAINER="$(docker ps --format '{{.Names}} ({{.Image}})' 2>/dev/null | grep -iE 'rocm|vllm|amd|hip' | head -n 1 || true)"
    if [[ -n "$ROCM_CONTAINER" ]]; then
        ROCM_LOCATION="docker: $ROCM_CONTAINER"
    fi
fi

ROCM_SMI_SUMMARY="unavailable"
if command -v rocm-smi >/dev/null 2>&1; then
    ROCM_SMI_SUMMARY="$(rocm-smi --showproductname 2>/dev/null | head -n 5 | tr '\n' '; ' || true)"
fi

echo "============================================================================"
echo " Promethevs-ROCm Hardware Check"
echo "============================================================================"
printf "%-22s | %s\n" "Component" "Status / Details"
printf "%-22s-+-%s\n" "----------------------" "--------------------------------------------------"
printf "%-22s | %s (%s, %s cores)\n" "CPU" "$CPU_MODEL" "$ARCH" "$CORES"
printf "%-22s | %s\n" "AVX2 Support" "$HAS_AVX2"
printf "%-22s | %s GiB\n" "System RAM" "$RAM_GB"
printf "%-22s | %s %s\n" "RLIMIT_MEMLOCK" "$MEMLOCK_RAW" "$MEMLOCK_WARN"
printf "%-22s | %s\n" "ROCm Environment" "$ROCM_LOCATION"
printf "%-22s | %s\n" "AMD PCIe GPU" "${GPU_PCI:-none detected}"
printf "%-22s | %s\n" "rocminfo" "${ROCM_INFO_SUMMARY:-unavailable}"
printf "%-22s | %s\n" "rocm-smi" "${ROCM_SMI_SUMMARY:-unavailable}"
echo "============================================================================"
echo ""
echo "--- RAM (free -g) ---"
free -g || true
echo ""
echo "--- Block Devices (lsblk) ---"
lsblk -d -o NAME,SIZE,TRAN,ROTA,MODEL 2>/dev/null || lsblk -d
echo ""
echo "--- Filesystem Usage (df -h) ---"
df -h -x tmpfs -x devtmpfs 2>/dev/null || df -h
