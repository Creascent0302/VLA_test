#!/usr/bin/env bash
# ==========================================================================
# VLA Navigation — 统一实验运行脚本
#
# 用法：改下面 CONFIG 块的参数，然后  bash scripts/run.sh
# 也可用环境变量覆盖（预设脚本就是这么做的）：
#     POLICY=planner EPISODES=10 bash scripts/run.sh
# ==========================================================================

# ------------------------------- CONFIG（改我）-------------------------------
CONDA_ENV="${CONDA_ENV:-qwen}"          # qwen(SimpleGrid) | vlanav(Habitat)
ENV="${ENV:-simple_grid}"               # simple_grid | habitat
POLICY="${POLICY:-vlm}"                 # planner | vlm | random | forward
PROMPT_STYLE="${PROMPT_STYLE:-concise}" # concise | cot | visual   (仅 policy=vlm)
EPISODES="${EPISODES:-5}"
MAX_STEPS="${MAX_STEPS:-100}"
GPU="${GPU:-auto}"                      # auto(挑最空闲) | 0 | 1 | ... | cpu
USE_DEPTH="${USE_DEPTH:-false}"         # 仅 policy=planner：true|false
SPLIT="${SPLIT:-val_mini}"             # 仅 env=habitat
MODEL="${MODEL:-/home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct}"
RUN_NAME="${RUN_NAME:-}"                 # 留空=按配置自动命名；否则 results/<RUN_NAME>/
EXTRA="${EXTRA:-}"                       # 额外覆盖，如 "policy.vlm.history_len=4 eval.stuck_window=6"
# ---------------------------------------------------------------------------

set -e
cd "$(dirname "$0")/.."                  # 项目根目录

# 默认 RUN_NAME（若用户没设）：用配置拼一个可读名字
if [[ -z "$RUN_NAME" ]]; then
    RUN_NAME="${ENV}_${POLICY}"
    [[ "$POLICY" == "vlm" ]] && RUN_NAME="${RUN_NAME}_${PROMPT_STYLE}"
fi
SAVE_DIR="results/${RUN_NAME}"

# ---- GPU 选择 ----
gpu_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -d ' '; }
if [[ "$GPU" == "cpu" ]]; then
    export CUDA_VISIBLE_DEVICES=""; DEVICE="cpu"; GIDX="cpu"
elif [[ "$GPU" == "auto" ]]; then
    GIDX=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
           | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
    export CUDA_VISIBLE_DEVICES="$GIDX"; DEVICE="cuda:0"
else
    GIDX="$GPU"; export CUDA_VISIBLE_DEVICES="$GPU"; DEVICE="cuda:0"
fi

# ---- 显存预检（VLM 类策略）----
if [[ "$POLICY" == "vlm" || "$POLICY" == "planner" ]] && [[ "$GIDX" != "cpu" ]]; then
    FREE=$(gpu_free_mib "$GIDX" || echo 0)
    if [[ "${FREE:-0}" -lt 16000 ]]; then
        echo "⚠️  GPU $GIDX 仅剩 ${FREE} MiB 空闲；Qwen2.5-VL-7B(bf16) 约需 ~16 GB，可能 OOM。"
        echo "    → 腾一张卡 / 指定 GPU=<idx> / 或先用 POLICY=forward 做无 GPU 管线检查。"
    fi
fi

# ---- 组装 evaluate.py 覆盖参数 ----
ARGS=( "env.type=${ENV}" "env.max_steps=${MAX_STEPS}"
       "policy.type=${POLICY}"
       "eval.num_episodes=${EPISODES}" "eval.save_dir=${SAVE_DIR}"
       "logging.file=${SAVE_DIR}/eval.log" )
case "$POLICY" in
    vlm)     ARGS+=( "policy.vlm.prompt_style=${PROMPT_STYLE}" "policy.vlm.device=${DEVICE}" "policy.vlm.model_path=${MODEL}" ) ;;
    planner) ARGS+=( "policy.planner.use_depth=${USE_DEPTH}" "policy.planner.device=${DEVICE}" "policy.planner.model_path=${MODEL}" ) ;;
esac
[[ "$ENV" == "habitat" ]] && ARGS+=( "env.habitat.split=${SPLIT}" )

mkdir -p "$SAVE_DIR"

echo "=============================================================="
echo " env=$ENV  policy=$POLICY  prompt=$PROMPT_STYLE  ep=$EPISODES  gpu=$GIDX($DEVICE)"
echo " save -> $SAVE_DIR"
echo " conda run -n $CONDA_ENV python evaluate.py ${ARGS[*]} $EXTRA"
echo "=============================================================="

# shellcheck disable=SC2086
conda run -n "$CONDA_ENV" python evaluate.py "${ARGS[@]}" $EXTRA

echo ""
echo "✅ 完成。结果：$SAVE_DIR/summary.yaml"
[[ -f "$SAVE_DIR/summary.yaml" ]] && cat "$SAVE_DIR/summary.yaml"
