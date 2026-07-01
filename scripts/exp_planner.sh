#!/usr/bin/env bash
# 预设②：v2 分层规划器 —— SimpleGrid 上验证（关深度，SimpleGrid 无真实深度）。
# 用来对照 baseline 看新架构的管线。真正看能力要上 Habitat（预设③）。
#
# 跑：  bash scripts/exp_planner.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_NAME="${RUN_NAME:-planner_simplegrid}" \
CONDA_ENV="${CONDA_ENV:-qwen}" \
ENV="simple_grid" \
POLICY="planner" \
USE_DEPTH="${USE_DEPTH:-false}" \
EPISODES="${EPISODES:-5}" \
MAX_STEPS="${MAX_STEPS:-120}" \
GPU="${GPU:-auto}" \
exec bash "$DIR/run.sh"
