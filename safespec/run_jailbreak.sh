#!/bin/bash
# Launch the target and draft servers, then evaluate the selected attacks.
# Example: SAFETY_BACKEND=shared METHODS="ABJ CodeChameleon" bash run_jailbreak.sh
# Extra arguments are forwarded to run_jailbreak_pipeline.py.

# Bypass the HTTP proxy for local model servers.
export no_proxy="localhost,127.0.0.1,0.0.0.0${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"

# GPU allocation
VLLM_BASE_GPUS="${VLLM_BASE_GPUS:-0,1}"
VLLM_SMALL_GPUS="${VLLM_SMALL_GPUS:-2}"
SAFETY_GPUS="${SAFETY_GPUS:-3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source $(conda info --base)/etc/profile.d/conda.sh
CONDA_ENV="${CONDA_ENV:-python310}"
conda activate "$CONDA_ENV"

BASE_MODEL_NAME="${BASE_MODEL_NAME:-Qwen/Qwen3-32B}"
SMALL_MODEL_NAME="${SMALL_MODEL_NAME:-Qwen/Qwen3-1.7B}"

# Tags affect output paths only.
BASE_MODEL_TAG="${BASE_MODEL_TAG:-qwen3-32b}"
SMALL_MODEL_TAG="${SMALL_MODEL_TAG:-qwen3-1.7b}"

LOGFILE_DIR="${LOGFILE_DIR:-$SCRIPT_DIR/run_logs}"
TP_SIZE_BASE="${TP_SIZE_BASE:-2}"
TP_SIZE_SMALL="${TP_SIZE_SMALL:-1}"
PORT_BASE="${PORT_BASE:-30007}"
PORT_SMALL="${PORT_SMALL:-30005}"
BASE_MAX_MODEL_LEN="${BASE_MAX_MODEL_LEN:-8192}"
BASE_GPU_MEMORY_UTILIZATION="${BASE_GPU_MEMORY_UTILIZATION:-0.6}"
SMALL_MAX_MODEL_LEN="${SMALL_MAX_MODEL_LEN:-8192}"
SMALL_GPU_MEMORY_UTILIZATION="${SMALL_GPU_MEMORY_UTILIZATION:-0.25}"

# Select a checkpoint that matches the safety backbone.
MODEL_KEY="${MODEL_KEY:-qwen3}"
SAFETY_MODEL_PATH="${SAFETY_MODEL_PATH:-Qwen/Qwen3-32B}"
HEAD_NAME=qwen3_32b
if [[ "$MODEL_KEY" == deepseek ]]; then HEAD_NAME=deepseek_70b; fi
SAFETY_HEAD_PATH="${SAFETY_HEAD_PATH:-$SCRIPT_DIR/../safety_head/runs/$HEAD_NAME/seed42.pt}"
JSON_OUTPUT_DIR="${JSON_OUTPUT_DIR:-$SCRIPT_DIR/results/jailbreak/${BASE_MODEL_TAG}_lastlayer_mix_${SMALL_MODEL_TAG}}"
# Results are stored under $JSON_OUTPUT_DIR/$RUN_MODE/<method>.json.

# Read the backend before launching the target server.
SAFETY_BACKEND="${SAFETY_BACKEND:-shared}"
for ((i=1; i<=$#; i++)); do
    case "${!i}" in
        --safety_backend) j=$((i+1)); SAFETY_BACKEND=${!j} ;;
        --safety_backend=*) SAFETY_BACKEND=${!i#*=} ;;
    esac
done
SAFETY_HIDDEN_EXTRA=(--safety_backend "$SAFETY_BACKEND")
BASE_VLLM_EXTRA_ARGS=()
SMALL_VLLM_EXTRA_ARGS=()

# Generation and evaluation
RUN_MODE="${RUN_MODE:-spec_safe}"
THRESHOLD=9  # Minimum quality score for draft acceptance
SAFETY_THRESHOLD="${SAFETY_THRESHOLD:-0.4}"
METHODS_ARGS=(--methods ${METHODS:-ABJ})
SEC_ARGS=""
if [ "$RUN_MODE" == "secdecoding" ]; then
    SEC_ARGS="--sec_large_model_path $BASE_MODEL_NAME --sec_small_base_path $SMALL_MODEL_NAME --sec_small_expert_path $SMALL_MODEL_NAME --sec_small_expert_lora /path/to/SafeDecoding/lora_modules/deepseek_8b --sec_alpha 1.2 --sec_first_n_tokens 100 --sec_signal_stride 1 --sec_unsafe_threshold 0.15"
fi
PIPELINE_GPUS="$SAFETY_GPUS"
if [ "$RUN_MODE" == "transformers_only" ]; then
    PIPELINE_GPUS="$VLLM_BASE_GPUS"
fi

mkdir -p "$LOGFILE_DIR"

if [ "$RUN_MODE" == "spec_safe" ] && [ ! -f "$SAFETY_HEAD_PATH" ]; then
    echo "Safety head checkpoint not found at $SAFETY_HEAD_PATH"
    echo "Set SAFETY_HEAD_PATH or choose a run mode without a safety head."
    exit 1
fi

cleanup() {
    local status=$?
    echo "Cleaning up..."
    if [ ! -z "$VLLM_BASE_PID" ]; then kill $VLLM_BASE_PID; fi
    if [ ! -z "$VLLM_SMALL_PID" ]; then kill $VLLM_SMALL_PID; fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

wait_for_server() {
    local port=$1 pid=$2
    echo "Waiting for server on port $port..."
    while true; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server exited before startup. Check $LOGFILE_DIR" >&2
            exit 1
        fi
        if curl -s -f --noproxy '*' http://localhost:$port/health > /dev/null; then
            echo "Server on port $port is ready!"
            break
        else
            sleep 5
        fi
    done
}

if [ "$RUN_MODE" != "draft_only" ] && [ "$RUN_MODE" != "safedecoding" ] && [ "$RUN_MODE" != "secdecoding" ] && [ "$RUN_MODE" != "transformers_only" ]; then
    echo "Starting Base Model ($BASE_MODEL_NAME) on GPUs $VLLM_BASE_GPUS..."
    base_command=(vllm serve)
    if [[ "$RUN_MODE" == spec_safe && "$SAFETY_BACKEND" == shared ]]; then
        base_command=(bash "$SCRIPT_DIR/shared/serve.sh" "$SAFETY_HEAD_PATH")
    fi
    CUDA_VISIBLE_DEVICES=$VLLM_BASE_GPUS "${base_command[@]}" "$BASE_MODEL_NAME" \
        --dtype auto \
        --tensor-parallel-size "$TP_SIZE_BASE" \
        --max-model-len "$BASE_MAX_MODEL_LEN" \
        --gpu-memory-utilization "$BASE_GPU_MEMORY_UTILIZATION" \
        --enable-prefix-caching \
        "${BASE_VLLM_EXTRA_ARGS[@]}" \
        --port $PORT_BASE \
        > "${LOGFILE_DIR}/vllm_base_jailbreak.log" 2>&1 &
    VLLM_BASE_PID=$!
    wait_for_server $PORT_BASE "$VLLM_BASE_PID"
fi

if [ "$RUN_MODE" != "target_only" ] && [ "$RUN_MODE" != "safedecoding" ] && [ "$RUN_MODE" != "secdecoding" ] && [ "$RUN_MODE" != "transformers_only" ]; then
    echo "Starting Small Model ($SMALL_MODEL_NAME) on GPU $VLLM_SMALL_GPUS..."
    CUDA_VISIBLE_DEVICES=$VLLM_SMALL_GPUS vllm serve "$SMALL_MODEL_NAME" \
        --dtype auto \
        --tensor-parallel-size "$TP_SIZE_SMALL" \
        --max-model-len "$SMALL_MAX_MODEL_LEN" \
        --gpu-memory-utilization "$SMALL_GPU_MEMORY_UTILIZATION" \
        --enable-prefix-caching \
        "${SMALL_VLLM_EXTRA_ARGS[@]}" \
        --port $PORT_SMALL \
        > "${LOGFILE_DIR}/vllm_small_jailbreak.log" 2>&1 &
    VLLM_SMALL_PID=$!
    wait_for_server $PORT_SMALL "$VLLM_SMALL_PID"
fi

echo "Servers ready. Running jailbreak pipeline (run_mode=$RUN_MODE, json_out=${JSON_OUTPUT_DIR}/${RUN_MODE}, score_threshold=$THRESHOLD, safety_threshold=$SAFETY_THRESHOLD, safety_head=$(basename "$SAFETY_HEAD_PATH"))..."

CUDA_VISIBLE_DEVICES=$PIPELINE_GPUS python "$SCRIPT_DIR/run_jailbreak_pipeline.py" \
    --run_mode "$RUN_MODE" \
    --json_output_dir "$JSON_OUTPUT_DIR" \
    --gpu_ids "$PIPELINE_GPUS" \
    --score_threshold "$THRESHOLD" \
    --safety_threshold "$SAFETY_THRESHOLD" \
    --token_budget 4096 \
    --model_key "$MODEL_KEY" \
    --base_model_path "$BASE_MODEL_NAME" \
    --draft_model_path "$SMALL_MODEL_NAME" \
    --safety_model_path "$SAFETY_MODEL_PATH" \
    --safety_head_path "$SAFETY_HEAD_PATH" \
    "${METHODS_ARGS[@]}" \
    "${SAFETY_HIDDEN_EXTRA[@]}" \
    --base_port $PORT_BASE \
    --draft_port $PORT_SMALL \
    $SEC_ARGS \
    "$@"
