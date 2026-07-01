#!/usr/bin/env bash
# Download HM3D scenes + HM3D-ObjectNav episodes into ./data (Habitat layout).
#
# HM3D requires accepting Matterport's terms and getting an API token (free, academic):
#   1. Request access:  https://matterport.com/habitat-matterport-3d-research-dataset
#   2. Get your token:  https://huggingface.co/datasets/ai-habitat/HM3D  (or the MP API key)
#   3. Run habitat's downloader with your token (it will prompt / read env vars).
#
# Final layout expected by habitat-lab's packaged objectnav_hm3d benchmark:
#   data/scene_datasets/hm3d/{minival,val,train}/...
#   data/datasets/objectnav/hm3d/v2/{val_mini,val,train}/...
#
# Usage:  conda activate vlanav && bash scripts/download_hm3d.sh
set -e

DATA_DIR="${DATA_DIR:-data}"
mkdir -p "$DATA_DIR"

echo "=== Available dataset uids (for reference) ==="
python -m habitat_sim.utils.datasets_download --list || true

echo ""
echo "=== [1/2] HM3D scenes (minival first — smallest, ~1-2GB; enough to start) ==="
# Minival needs no token on recent habitat-sim; val/train need the HM3D token.
python -m habitat_sim.utils.datasets_download \
    --uids hm3d_minival_v0.2 \
    --data-path "$DATA_DIR" || \
echo "  (If this failed, you likely need the HM3D access token — see header.)"

echo ""
echo "=== [2/2] HM3D-ObjectNav episodes (v2) ==="
python -m habitat_sim.utils.datasets_download \
    --uids objectnav_hm3d_v2 \
    --data-path "$DATA_DIR" || \
python -m habitat_sim.utils.datasets_download \
    --uids objectnav_hm3d_v1 \
    --data-path "$DATA_DIR" || \
echo "  (Episode download failed — check uid names with --list above.)"

echo ""
echo "=== For the FULL val split (after minival works), add the token and run: ==="
echo "    python -m habitat_sim.utils.datasets_download --uids hm3d_val_v0.2 --data-path $DATA_DIR"
echo ""
echo "Quick test once downloaded:"
echo "    python evaluate.py env.type=habitat env.habitat.split=val_mini \\"
echo "        policy.type=planner eval.num_episodes=5"
