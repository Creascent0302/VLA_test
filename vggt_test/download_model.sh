#!/usr/bin/env bash
# 下载 VGGT-1B 权重到数据盘 (pretrained_models 是软连接到数据盘的)。
# 你自己执行这个脚本即可。需要联网。
set -e

DEST="/home/liuzonghao/pretrained_models/VGGT-1B"
mkdir -p "$DEST"

echo "下载 facebook/VGGT-1B/model.pt -> $DEST (约 5GB)"

# 方式 A: huggingface-cli (qwen 环境里已有 huggingface_hub)
#   如果在国内拉不动，先 export HF_ENDPOINT=https://hf-mirror.com
# export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download facebook/VGGT-1B model.pt \
    --local-dir "$DEST" --local-dir-use-symlinks False

# 方式 B (备用): 直接 wget
# wget -c "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt" -O "$DEST/model.pt"
# 镜像: wget -c "https://hf-mirror.com/facebook/VGGT-1B/resolve/main/model.pt" -O "$DEST/model.pt"

echo "完成。权重位置: $DEST/model.pt"
ls -lh "$DEST/model.pt"
