#!/usr/bin/env bash
# 预设③：Habitat + v2 规划器 —— 真实场景出真实 SR/SPL/NE。
# 前提：已跑 install_habitat.sh + download_hm3d.sh（用 vlanav 环境）。
#
# 跑：  bash scripts/exp_habitat.sh
# 换反应式对照：  POLICY=vlm bash scripts/exp_habitat.sh
# 跑完整 val：    SPLIT=val EPISODES=200 bash scripts/exp_habitat.sh
DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_NAME="${RUN_NAME:-habitat_planner}" \
CONDA_ENV="${CONDA_ENV:-vlanav}" \
ENV="habitat" \
POLICY="${POLICY:-planner}" \
PROMPT_STYLE="${PROMPT_STYLE:-concise}" \
USE_DEPTH="${USE_DEPTH:-true}" \
SPLIT="${SPLIT:-val_mini}" \
EPISODES="${EPISODES:-20}" \
MAX_STEPS="${MAX_STEPS:-500}" \
GPU="${GPU:-auto}" \
exec bash "$DIR/run.sh"
