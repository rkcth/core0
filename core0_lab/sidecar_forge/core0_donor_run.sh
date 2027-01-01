#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Core 0 Portable Nightly Community Donor Launcher (4x RTX 3090 CUDA sm_86 + 2x R9700 ROCm gfx1201).
#
# Supports:
#   - Box #1: --box coding-1.5b
#       Flagship 1.5B-A100M Coding MoE sidecar + 2x16d Tier-2 Engram on 4x RTX 3090 (2x8 schedule)
#   - Box #1B: --box stem-1.5b
#       Flagship 1.5B-A100M STEM MoE sidecar + 2x16d Tier-2 Engram on 4x RTX 3090 (2x8 schedule)
#   - Box #1C: --box coding-228m
#       Mobile-size 228M-A28M Coding MoE sidecar + 2x16d Tier-2 Engram (controlled 2x8 schedule)
#   - Box #2: --box lang-228m --lang <python|rust|cpp|typescript|sql|coding|german|portuguese|stem|math|physics|prose-en|chat>
#       Per-language/domain 228M-A28M MoE sidecar + 2x16d Tier-2 Engram factory
#   - Bring-up: --smoke-test
#       5-minute verification check (NCCL, VRAM < 20 GiB, 0 NaNs, atomic save/resume, tok/s)
#   - Lifecycle: start (default) | stop (graceful worker-only pkill -TERM -P 1) | status
#
# Standing Safety Invariants:
#   - Strictly detached `docker run -d` (immune to SSH disconnects / terminal closes)
#   - `--ulimit core=0:0`, `--security-opt no-new-privileges:true`, `--user $(id -u):$(id -g)`
#   - Auto-detects NVIDIA (`nvidia-smi` -> `--gpus all`) vs AMD ROCm (`/dev/kfd` -> HSA_ENABLE_COREDUMP=0)
#   - DST-safe UTC epoch deadline for `--until-hhmm HH:MM` (minus 4m safety margin)
#   - Optional single-repo HF sync (`--hf-upload-repo owner/repo`) reading HF_TOKEN from host env ONLY
#     (NEVER prints or embeds tokens in command lines!)
#   - Pre-launch `< 85%` disk headroom guard on `/`, `/tmp`, and output directory.
#
# Example Nightly Cron (23:00 start, 07:00 curfew, Box #1 on 4x RTX 3090):
#   0 23 * * * /path/to/core0_donor_run.sh start --box coding-1.5b --gpus 4 --until-hhmm 07:00 \
#       --trunk-checkpoint /data/core0_500m --shard-dir /data/core0_shards --output-dir /data/core0_out

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SUBCMD="start"
BOX="lang-228m"
LANG_NAME="python"
SMOKE_TEST="0"
BACKEND="auto"          # auto | cuda | rocm
GPUS=""
UNTIL_HHMM=""
TIMEZONE="${TZ:-America/New_York}"
SAFETY_MARGIN_SEC="240"
TRUNK_CKPT=""
SHARD_DIR=""
NEG_ANCHOR_DIR=""
OUTPUT_DIR="${PWD}/core0_sidecar_runs"
IMAGE=""
CUDA_IMAGE="core0-sidecar-forge:cuda3090"
ROCM_IMAGE="vllm-rocm-qwen4:gfx1201-fla"
CONTAINER_NAME=""
HF_UPLOAD_REPO=""
OPTIMIZER="adamw"
TIER2_BLOOM="0"
SMALL_CORPUS_MODE="0"
SAVE_EVERY_MIN="30"
STOP_TIMEOUT="300"
DRY_RUN="0"
EXTRA_ARGS=()

ALLOWED_LANGS=("python" "rust" "cpp" "typescript" "sql" "coding" "german" "portuguese" "stem" "math" "physics" "prose-en" "chat")

usage() {
    cat <<'EOF'
Usage:
  core0_donor_run.sh [start] [options] [-- <extra trainer args>]
  core0_donor_run.sh stop [--container-name NAME] [--timeout SEC]
  core0_donor_run.sh status [--container-name NAME]

Box Modes:
  --box coding-1.5b            Box #1:  Flagship 1.5B-A100M Coding sidecar (64E top-4, d_ff=896; 2x8 schedule)
  --box stem-1.5b              Box #1B: Flagship 1.5B-A100M STEM sidecar (64E top-4, d_ff=896; 2x8 schedule)
  --box coding-228m            Box #1C: Mobile-size 228M-A28M Coding sidecar (16E top-2, d_ff=512; controlled 2x8 schedule)
  --box lang-228m              Box #2:  Per-language/domain 228M-A28M sidecar factory (16E top-2, d_ff=512)
  --lang LANG                  Language/domain for --box lang-228m:
                               python | rust | cpp | typescript | sql | coding | german |
                               portuguese | stem | math | physics | prose-en | chat (default: python)
  --smoke-test                 5-min bring-up test (NCCL, VRAM < 20 GiB, 0 NaNs, save/resume, tok/s)

Hardware & Schedule Options:
  --backend auto|cuda|rocm     Hardware backend (default: auto-detect nvidia-smi vs /dev/kfd)
  --gpus N                     GPU count (default: 4 on CUDA, 2 on ROCm)
  --until-hhmm HH:MM           Clean morning curfew in --timezone (minus 4m safety margin)
  --timezone IANA_TZ           Timezone for --until-hhmm (default: $TZ or America/New_York)
  --safety-margin-sec SEC      Curfew safety margin in seconds (default: 240)
  --save-every-minutes M       Periodic atomic checkpoint interval (default: 30)

Paths & Sync Options:
  --trunk-checkpoint PATH      Host path to frozen Core0-500M checkpoint dir (optional in --smoke-test)
  --shard-dir PATH             Host path to domain uint16 shards (or root with <lang>/ & neg_anchor/)
  --neg-anchor-dir PATH        Host path to Core0-Neg-Anchor uint16 shards (optional override)
  --output-dir PATH            Host output directory for checkpoints & .omnipack exports
  --hf-upload-repo OWNER/REPO  Opt-in single-repo HF sync (reads HF_TOKEN from env ONLY!)
  --optimizer adamw|muon       Sidecar optimizer (default: adamw with ZeRO-1)
  --tier2-bloom                Enable optional 2-bit Bloom>=3 admission on Tier-2 Engram
  --small-corpus-mode          Opt-in Hybrid Tier-2 sculpting (k=8, shrink=0.005) for <200K tokens
  --image IMAGE                Override Docker image tag
  --container-name NAME        Override Docker container name
  --dry-run                    Print exact docker command & deadline without launching
EOF
}

require_arg() {
    if [[ "$1" -lt 2 ]]; then
        echo "[core0_donor] ERROR: Option $2 requires a value." >&2
        usage >&2
        exit 2
    fi
}

compute_deadline_epoch() {
    local hhmm="$1"
    local margin="$2"
    local tz_name="$3"
    local now_override="${CORE0_NOW_EPOCH_OVERRIDE:-}"
    python3 - "${hhmm}" "${margin}" "${tz_name}" "${now_override}" <<'PY'
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

hhmm = sys.argv[1].strip()
margin = int(sys.argv[2])
tz_name = sys.argv[3].strip() or "America/New_York"
now_override = sys.argv[4].strip()

parts = hhmm.split(":")
if len(parts) != 2:
    raise SystemExit(f"Invalid --until-hhmm {hhmm!r}; expected HH:MM")
hh, mm = int(parts[0]), int(parts[1])
if not (0 <= hh <= 23 and 0 <= mm <= 59):
    raise SystemExit(f"Out-of-range --until-hhmm {hhmm!r}")
if margin < 0:
    raise SystemExit(f"Invalid negative safety margin: {margin}")

tz = ZoneInfo(tz_name)
now_utc = (
    datetime.fromtimestamp(float(now_override), tz=timezone.utc)
    if now_override
    else datetime.now(timezone.utc)
)
now_local = now_utc.astimezone(tz)


def resolve_local_utc(base_date, hour: int, minute: int) -> datetime:
    cand = datetime(base_date.year, base_date.month, base_date.day, hour, minute, 0, tzinfo=tz, fold=0)
    rt = cand.astimezone(timezone.utc).astimezone(tz)
    if (rt.hour, rt.minute) != (hour, minute):
        cand = rt
    return cand.astimezone(timezone.utc)


target_utc = resolve_local_utc(now_local.date(), hh, mm)
if target_utc.timestamp() <= now_utc.timestamp() + margin + 30:
    target_utc = resolve_local_utc(now_local.date() + timedelta(days=1), hh, mm)

deadline_utc = target_utc - timedelta(seconds=margin)
print(
    f"{int(deadline_utc.timestamp())}|"
    f"{deadline_utc.astimezone(tz).isoformat()}|"
    f"{target_utc.astimezone(tz).isoformat()}"
)
PY
}

check_disk_headroom() {
    local mount_path="$1"
    if [[ ! -e "${mount_path}" ]]; then
        return 0
    fi
    local pct
    pct="$(df -P "${mount_path}" | awk 'NR==2 {gsub(/%/, "", $5); print $5}')"
    if [[ -n "${pct}" && "${pct}" -ge 85 ]]; then
        echo "[core0_donor] ERROR: Disk usage on ${mount_path} is ${pct}% (>= 85% limit)! Clean up first." >&2
        exit 1
    fi
}

resolve_device_gid() {
    local dev_path="$1"
    local fallback_gid="$2"
    if [[ -e "${dev_path}" ]]; then
        stat -c '%g' "${dev_path}"
    else
        echo "${fallback_gid}"
    fi
}

if [[ $# -gt 0 ]]; then
    case "$1" in
        start|stop|status)
            SUBCMD="$1"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
    esac
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --box)
            require_arg $# "$1"
            BOX="$2"
            shift 2
            ;;
        --lang)
            require_arg $# "$1"
            LANG_NAME="$2"
            shift 2
            ;;
        --smoke-test)
            SMOKE_TEST="1"
            shift
            ;;
        --backend)
            require_arg $# "$1"
            BACKEND="$2"
            shift 2
            ;;
        --gpus)
            require_arg $# "$1"
            GPUS="$2"
            shift 2
            ;;
        --until-hhmm)
            require_arg $# "$1"
            UNTIL_HHMM="$2"
            shift 2
            ;;
        --timezone)
            require_arg $# "$1"
            TIMEZONE="$2"
            shift 2
            ;;
        --safety-margin-sec)
            require_arg $# "$1"
            SAFETY_MARGIN_SEC="$2"
            shift 2
            ;;
        --trunk-checkpoint)
            require_arg $# "$1"
            TRUNK_CKPT="$2"
            shift 2
            ;;
        --shard-dir)
            require_arg $# "$1"
            SHARD_DIR="$2"
            shift 2
            ;;
        --neg-anchor-dir)
            require_arg $# "$1"
            NEG_ANCHOR_DIR="$2"
            shift 2
            ;;
        --output-dir)
            require_arg $# "$1"
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --hf-upload-repo)
            require_arg $# "$1"
            HF_UPLOAD_REPO="$2"
            shift 2
            ;;
        --optimizer)
            require_arg $# "$1"
            OPTIMIZER="$2"
            shift 2
            ;;
        --tier2-bloom)
            TIER2_BLOOM="1"
            shift
            ;;
        --small-corpus-mode)
            SMALL_CORPUS_MODE="1"
            shift
            ;;
        --save-every-minutes)
            require_arg $# "$1"
            SAVE_EVERY_MIN="$2"
            shift 2
            ;;
        --image)
            require_arg $# "$1"
            IMAGE="$2"
            shift 2
            ;;
        --container-name)
            require_arg $# "$1"
            CONTAINER_NAME="$2"
            shift 2
            ;;
        --timeout)
            require_arg $# "$1"
            STOP_TIMEOUT="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN="1"
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[core0_donor] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# Validate box & language
if [[ "${BOX}" != "coding-1.5b" && "${BOX}" != "stem-1.5b" && "${BOX}" != "coding-228m" && "${BOX}" != "lang-228m" ]]; then
    echo "[core0_donor] ERROR: --box must be 'coding-1.5b', 'stem-1.5b', 'coding-228m', or 'lang-228m', got '${BOX}'" >&2
    exit 2
fi

if [[ "${BOX}" == "lang-228m" ]]; then
    lang_valid="0"
    for allowed in "${ALLOWED_LANGS[@]}"; do
        if [[ "${LANG_NAME}" == "${allowed}" ]]; then
            lang_valid="1"
            break
        fi
    done
    if [[ "${lang_valid}" == "0" ]]; then
        echo "[core0_donor] ERROR: --lang '${LANG_NAME}' not in allowed list: ${ALLOWED_LANGS[*]}" >&2
        exit 2
    fi
fi

# Resolve preset, pack name, and default container name
# Controlled scaling invariant: coding-1.5b and coding-228m share the exact 2x8
# (micro_batch_size=2, grad_accum_steps=8) schedule so per-optimizer-update
# domain vs. Core0-Neg-Anchor microbatch composition is 100% identical across scales.
if [[ "${BOX}" == "coding-1.5b" ]]; then
    PRESET="1_5b_a100m"
    PACK_NAME="coding_1_5b"
    DEFAULT_MICRO_BS="2"
    DEFAULT_GRAD_ACCUM="8"
elif [[ "${BOX}" == "stem-1.5b" ]]; then
    PRESET="1_5b_a100m"
    PACK_NAME="stem_1_5b"
    DEFAULT_MICRO_BS="2"
    DEFAULT_GRAD_ACCUM="8"
elif [[ "${BOX}" == "coding-228m" ]]; then
    PRESET="228m_a28m"
    PACK_NAME="coding_228m"
    DEFAULT_MICRO_BS="2"
    DEFAULT_GRAD_ACCUM="8"
else
    PRESET="228m_a28m"
    PACK_NAME="lang_${LANG_NAME//-/_}_228m"
    DEFAULT_MICRO_BS="4"
    DEFAULT_GRAD_ACCUM="4"
fi
if [[ "${SMOKE_TEST}" == "1" ]]; then
    PACK_NAME="${PACK_NAME}_smoke"
fi

if [[ -z "${CONTAINER_NAME}" ]]; then
    CONTAINER_NAME="core0-sidecar-${PACK_NAME//_/-}"
fi

# Handle status / stop subcommands
if [[ "${SUBCMD}" == "status" ]]; then
    if docker ps -a --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.RunningFor}}"
        docker logs --tail 25 "${CONTAINER_NAME}" || true
    else
        echo "[core0_donor] Container ${CONTAINER_NAME} does not exist."
    fi
    exit 0
fi

if [[ "${SUBCMD}" == "stop" ]]; then
    if ! docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        echo "[core0_donor] Container ${CONTAINER_NAME} is not running."
        exit 0
    fi
    echo "[core0_donor] Sending graceful worker-only SIGTERM (pkill -TERM -P 1) to ${CONTAINER_NAME}..."
    if ! docker exec "${CONTAINER_NAME}" bash -lc "pkill -TERM -P 1"; then
        echo "[core0_donor] WARNING: pkill -TERM -P 1 matched no worker; checking container state..." >&2
    fi
    elapsed=0
    while docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; do
        if [[ "${elapsed}" -ge "${STOP_TIMEOUT}" ]]; then
            echo "[core0_donor] ERROR: Timed out after ${STOP_TIMEOUT}s waiting for ${CONTAINER_NAME} to flush & exit!" >&2
            docker logs --tail 40 "${CONTAINER_NAME}" || true
            exit 1
        fi
        sleep 2
        elapsed=$((elapsed + 2))
    done
    exit_code="$(docker inspect -f '{{.State.ExitCode}}' "${CONTAINER_NAME}")"
    docker logs --tail 25 "${CONTAINER_NAME}" || true
    echo "[core0_donor] Container ${CONTAINER_NAME} exited cleanly with code=${exit_code}."
    if [[ "${exit_code}" == "0" ]]; then
        docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
        exit 0
    fi
    exit "${exit_code}"
fi

# Auto-detect backend (CUDA nvidia-smi vs ROCm /dev/kfd)
if [[ "${BACKEND}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        BACKEND="cuda"
    elif [[ -e /dev/kfd ]]; then
        BACKEND="rocm"
    else
        echo "[core0_donor] ERROR: Neither nvidia-smi nor /dev/kfd found! Pass --backend cuda|rocm explicitly for --dry-run." >&2
        exit 1
    fi
fi

if [[ "${BACKEND}" != "cuda" && "${BACKEND}" != "rocm" ]]; then
    echo "[core0_donor] ERROR: --backend must be auto, cuda, or rocm; got '${BACKEND}'" >&2
    exit 2
fi

if [[ -z "${GPUS}" ]]; then
    if [[ "${BACKEND}" == "cuda" ]]; then
        GPUS="4"
    else
        GPUS="2"
    fi
fi
if ! [[ "${GPUS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[core0_donor] ERROR: --gpus must be a positive integer, got '${GPUS}'" >&2
    exit 2
fi

if [[ -z "${IMAGE}" ]]; then
    if [[ "${BACKEND}" == "cuda" ]]; then
        IMAGE="${CUDA_IMAGE}"
    else
        IMAGE="${ROCM_IMAGE}"
    fi
fi

# Validate single-repo HF upload format without EVER printing HF_TOKEN
if [[ -n "${HF_UPLOAD_REPO}" ]]; then
    if ! [[ "${HF_UPLOAD_REPO}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || [[ "${HF_UPLOAD_REPO}" == *".."* ]]; then
        echo "[core0_donor] ERROR: Invalid --hf-upload-repo '${HF_UPLOAD_REPO}' (expected single-repo owner/repo)." >&2
        exit 2
    fi
fi

DEADLINE_ARGS=()
if [[ -n "${UNTIL_HHMM}" ]]; then
    DEADLINE_LINE="$(compute_deadline_epoch "${UNTIL_HHMM}" "${SAFETY_MARGIN_SEC}" "${TIMEZONE}")"
    IFS='|' read -r DEADLINE_EPOCH DEADLINE_ISO TARGET_ISO <<< "${DEADLINE_LINE}"
    echo "[core0_donor] Curfew target (${TIMEZONE}): ${TARGET_ISO} | Effective deadline (-${SAFETY_MARGIN_SEC}s): ${DEADLINE_ISO} (epoch=${DEADLINE_EPOCH})"
    DEADLINE_ARGS=(--deadline-epoch "${DEADLINE_EPOCH}")
fi

# Build backend-specific Docker device & environment flags
HW_DOCKER_FLAGS=()
ENV_FLAGS=(
    -e HOME=/tmp
    -e PYTHONDONTWRITEBYTECODE=1
    -e TOKENIZERS_PARALLELISM=false
    -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1
)

if [[ "${BACKEND}" == "cuda" ]]; then
    # NVIDIA CUDA (4x RTX 3090 sm_86): NEVER requires HSA_ENABLE_COREDUMP!
    HW_DOCKER_FLAGS+=(--gpus all)
    # Build CUDA_VISIBLE_DEVICES=0,1,...,GPUS-1
    dev_list=""
    for ((i = 0; i < GPUS; i++)); do
        dev_list+="${dev_list:+,}${i}"
    done
    ENV_FLAGS+=(-e "CUDA_VISIBLE_DEVICES=${dev_list}")
else
    # AMD ROCm (2x R9700 gfx1201): enforce HSA_ENABLE_COREDUMP=0 and numeric GIDs
    KFD_GID="$(resolve_device_gid /dev/kfd 990)"
    RENDER_GID="$(resolve_device_gid /dev/dri/renderD128 990)"
    VIDEO_GID="$(getent group video 2>/dev/null | cut -d: -f3 || echo 44)"
    HW_DOCKER_FLAGS+=(--device=/dev/kfd --group-add "${VIDEO_GID}" --group-add "${KFD_GID}")
    if [[ "${RENDER_GID}" != "${KFD_GID}" && "${RENDER_GID}" != "${VIDEO_GID}" ]]; then
        HW_DOCKER_FLAGS+=(--group-add "${RENDER_GID}")
    fi
    dev_list=""
    for ((i = 0; i < GPUS; i++)); do
        rn="/dev/dri/renderD$((128 + i))"
        HW_DOCKER_FLAGS+=(--device="${rn}")
        dev_list+="${dev_list:+,}${i}"
    done
    ENV_FLAGS+=(
        -e HSA_ENABLE_COREDUMP=0
        -e "ROCR_VISIBLE_DEVICES=${dev_list}"
        -e "HIP_VISIBLE_DEVICES=${dev_list}"
        -e NCCL_P2P_DISABLE=1
    )
fi

# Pass HF_TOKEN from host env ONLY without ever expanding/printing its value!
if [[ -n "${HF_UPLOAD_REPO}" ]]; then
    if [[ "${DRY_RUN}" == "0" && -z "${HF_TOKEN:-}" ]]; then
        echo "[core0_donor] ERROR: HF_TOKEN must be exported in your environment when --hf-upload-repo is set!" >&2
        exit 2
    fi
    ENV_FLAGS+=(-e HF_TOKEN)
fi

# Mounts
MOUNT_FLAGS=(
    -v "${REPO_ROOT}:/workspace:ro"
    -v "${OUTPUT_DIR}:/data/output"
)

TRAIN_CMD=(
    torchrun
    --standalone
    --nnodes=1
    --nproc_per_node="${GPUS}"
    --shutdown-timeout 300
    /workspace/core0_lab/sidecar_forge/train_sidecar_pack.py
    --preset "${PRESET}"
    --pack-name "${PACK_NAME}"
    --require-gpu
    --output-dir "/data/output/${PACK_NAME}"
    --micro-batch-size "${DEFAULT_MICRO_BS}"
    --grad-accum-steps "${DEFAULT_GRAD_ACCUM}"
    --optimizer "${OPTIMIZER}"
    --save-every-minutes "${SAVE_EVERY_MIN}"
)

if [[ -n "${TRUNK_CKPT}" ]]; then
    MOUNT_FLAGS+=(-v "${TRUNK_CKPT}:/data/trunk:ro")
    TRAIN_CMD+=(--trunk-checkpoint /data/trunk)
fi
if [[ -n "${SHARD_DIR}" ]]; then
    MOUNT_FLAGS+=(-v "${SHARD_DIR}:/data/shards:ro")
    TRAIN_CMD+=(--domain-shard-dir /data/shards)
fi
if [[ -n "${NEG_ANCHOR_DIR}" ]]; then
    MOUNT_FLAGS+=(-v "${NEG_ANCHOR_DIR}:/data/neg_anchor:ro")
    TRAIN_CMD+=(--neg-anchor-shard-dir /data/neg_anchor)
fi
if [[ "${SMOKE_TEST}" == "1" ]]; then
    TRAIN_CMD+=(--smoke-test)
fi
if [[ "${TIER2_BLOOM}" == "1" ]]; then
    TRAIN_CMD+=(--tier2-bloom)
fi
if [[ "${SMALL_CORPUS_MODE}" == "1" ]]; then
    TRAIN_CMD+=(--small-corpus-mode)
fi
if [[ -n "${HF_UPLOAD_REPO}" ]]; then
    TRAIN_CMD+=(--hf-upload-repo "${HF_UPLOAD_REPO}")
fi
if [[ ${#DEADLINE_ARGS[@]} -gt 0 ]]; then
    TRAIN_CMD+=("${DEADLINE_ARGS[@]}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    TRAIN_CMD+=("${EXTRA_ARGS[@]}")
fi

INNER_CMD="$(printf '%q ' "${TRAIN_CMD[@]}")"
INNER_SCRIPT="set -euo pipefail; ulimit -c 0 || true; cd /workspace; exec ${INNER_CMD}"

DOCKER_CMD=(
    docker run -d
    --name "${CONTAINER_NAME}"
    --entrypoint bash
    --user "$(id -u):$(id -g)"
    --ulimit core=0:0
    --security-opt no-new-privileges:true
    --shm-size 16g
    "${HW_DOCKER_FLAGS[@]}"
    "${ENV_FLAGS[@]}"
    "${MOUNT_FLAGS[@]}"
    "${IMAGE}"
    -lc "${INNER_SCRIPT}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[core0_donor] DRY RUN (${BACKEND}, ${GPUS}x GPU, box=${BOX}, pack=${PACK_NAME}):"
    printf '%q ' "${DOCKER_CMD[@]}"
    echo
    exit 0
fi

check_disk_headroom /
check_disk_headroom /tmp
mkdir -p "${OUTPUT_DIR}"
check_disk_headroom "${OUTPUT_DIR}"

if docker ps -a --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
    if docker ps --format '{{.Names}}' | grep -Fxq -- "${CONTAINER_NAME}"; then
        echo "[core0_donor] ERROR: Container ${CONTAINER_NAME} is already running! Stop it first." >&2
        exit 1
    fi
    docker rm "${CONTAINER_NAME}" >/dev/null
fi

echo "[core0_donor] Launching detached ${CONTAINER_NAME} (${BACKEND} ${GPUS}x GPU, preset=${PRESET}, pack=${PACK_NAME})..."
CID="$("${DOCKER_CMD[@]}")"
echo "[core0_donor] Started container ${CONTAINER_NAME} (${CID:0:12})."
echo "[core0_donor] Logs:          docker logs -f ${CONTAINER_NAME}"
echo "[core0_donor] Graceful stop: $0 stop --container-name ${CONTAINER_NAME}"
