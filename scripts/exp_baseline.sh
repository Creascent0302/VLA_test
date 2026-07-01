#!/usr/bin/env bash
# 预设①：最简单 baseline —— SimpleGrid + 反应式 VLM（concise 提示词）。
# 这是"先跑通拿到第一个结果"的那一个。需要一张 ≥16GB 空闲的 GPU。
#
# 跑：  bash scripts/exp_baseline.sh
# 改集数：  EPISODES=10 bash scripts/exp_baseline.sh
# 无 GPU 只想验证管线：  POLICY=forward bash scripts/exp_baseline.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_NAME="${RUN_NAME:-baseline_simplegrid_vlm}" \
CONDA_ENV="${CONDA_ENV:-qwen}" \
ENV="simple_grid" \
POLICY="${POLICY:-vlm}" \
PROMPT_STYLE="${PROMPT_STYLE:-concise}" \
EPISODES="${EPISODES:-5}" \
MAX_STEPS="${MAX_STEPS:-100}" \
GPU="${GPU:-auto}" \
exec bash "$DIR/run.sh"
