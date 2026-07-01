#!/usr/bin/env bash
# Install Habitat-Sim + Habitat-Lab 0.3.x for the VLA navigation baseline.
#
# Strategy for an RTX 5090 (sm_120) box:
#   habitat-sim renders via EGL/OpenGL — it does NOT need a CUDA/torch that supports
#   sm_120. The VLM (Qwen2.5-VL) DOES. So we install habitat-sim/-lab first, then
#   FORCE the cu128 PyTorch wheel LAST so the same env can run both the simulator and
#   the VLM. If a later step ever clobbers torch, just re-run the "torch cu128" line.
#
# Usage:   bash scripts/install_habitat.sh
# Then:    conda activate vlanav && bash scripts/download_hm3d.sh
#          conda activate vlanav && python evaluate.py env.type=habitat policy.type=planner
set -e

ENV_NAME="${ENV_NAME:-vlanav}"
PY=3.10

echo "=== [0/5] System EGL/GL libs for headless rendering (needs sudo; skip if present) ==="
echo "    If headless rendering fails later, run:"
echo "    sudo apt-get install -y libegl1 libegl1-mesa-dev libgl1 libglib2.0-0 libgomp1"

echo "=== [1/5] Create conda env: $ENV_NAME (python $PY) ==="
conda create -n "$ENV_NAME" python=$PY -y

echo "=== [2/5] habitat-sim (headless, EGL) ==="
conda install -n "$ENV_NAME" habitat-sim headless -c conda-forge -c aihabitat -y

echo "=== [3/5] habitat-lab 0.3.x ==="
# Install from PyPI; pin if you need a specific minor. (Source install is also fine.)
conda run -n "$ENV_NAME" pip install "habitat-lab==0.3.1"

echo "=== [4/5] VLM stack — install cu128 torch LAST so sm_120 (RTX 5090) works ==="
conda run -n "$ENV_NAME" pip install --index-url https://download.pytorch.org/whl/cu128 \
    "torch==2.7.1" torchvision
conda run -n "$ENV_NAME" pip install \
    "transformers>=4.49" qwen-vl-utils accelerate \
    pillow opencv-python pygame pyyaml numpy

echo "=== [5/5] Sanity check ==="
conda run -n "$ENV_NAME" python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda avail", torch.cuda.is_available())
try:
    import habitat, habitat_sim
    print("habitat", habitat.__version__, "| habitat_sim", habitat_sim.__version__)
except Exception as e:
    print("habitat import FAILED:", e)
PY

echo ""
echo "=== Done. Next: conda activate $ENV_NAME && bash scripts/download_hm3d.sh ==="
echo "Note: Depth Anything V2 (perception) downloads on first use; set"
echo "      policy.planner.use_depth=false to run VLM-only without it."
