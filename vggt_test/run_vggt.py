#!/usr/bin/env python
"""
VGGT 3D reconstruction test runner.

把一个文件夹里的所有图片喂给 VGGT (facebook/VGGT-1B)，得到：
  - 相机位姿 (extrinsic / intrinsic)
  - 每帧深度图 (depth) + 置信度
  - 反投影后的世界坐标点云 (point map)
然后导出：
  - <out>/point_cloud.ply      彩色点云 (用 MeshLab / CloudCompare / Open3D 打开)
  - <out>/point_cloud.glb      彩色点云 (用任意 GLB 查看器 / blender 打开)
  - <out>/predictions.npz      原始预测张量 (后续接入你的方法时直接读)
  - <out>/depth/frame_XXX.png  每帧深度可视化 (便于肉眼检查)

用法:
  conda activate qwen
  cd /home/liuzonghao/VLA_test/vggt_test
  python run_vggt.py                                  # 用下面的默认 IMAGE_DIR
  python run_vggt.py --image_dir /path/to/images      # 指定图片文件夹
  python run_vggt.py --image_dir ./sample_images --conf_percent 50 --max_images 32

设计参考: facebookresearch/vggt 官方 demo。点云用「深度反投影」而非 world_points
头直接输出，官方说明前者更准。
"""

import argparse
import glob
import os
import time

import numpy as np
import torch

# ----------------------------------------------------------------------------
# 默认配置 —— 直接改这里也行，或用命令行参数覆盖
# ----------------------------------------------------------------------------
MODEL_PATH = "/home/liuzonghao/pretrained_models/VGGT-1B/model.pt"  # 见 download_model.sh
IMAGE_DIR = "/home/liuzonghao/VLA_test/vggt_test/sample_images"      # 待重建的图片文件夹
OUTPUT_DIR = "/home/liuzonghao/VLA_test/vggt_test/outputs"           # 结果输出文件夹

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="Run VGGT 3D reconstruction on a folder of images.")
    p.add_argument("--image_dir", default=IMAGE_DIR, help="包含图片的文件夹路径")
    p.add_argument("--output_dir", default=OUTPUT_DIR, help="结果输出文件夹")
    p.add_argument("--model_path", default=MODEL_PATH, help="VGGT 权重 model.pt 路径")
    p.add_argument("--conf_percent", type=float, default=50.0,
                   help="按置信度百分位过滤点云，保留高于该百分位的点 (0=不过滤, 50=去掉一半低置信点)")
    p.add_argument("--max_images", type=int, default=0,
                   help="最多使用多少张图 (0=全部)。图越多显存占用越高，先小批量测试")
    return p.parse_args()


def find_images(image_dir):
    paths = []
    for ext in IMAGE_EXTS:
        paths += glob.glob(os.path.join(image_dir, f"*{ext}"))
        paths += glob.glob(os.path.join(image_dir, f"*{ext.upper()}"))
    return sorted(set(paths))


def load_model(model_path, device):
    from vggt.models.vggt import VGGT

    print(f"[VGGT] 构建模型并加载权重: {model_path}")
    model = VGGT()
    state = torch.load(model_path, map_location="cpu")
    # 官方 model.pt 直接就是 state_dict；兼容被包了一层 'model'/'state_dict' 的情况
    if isinstance(state, dict) and "model" in state and "aggregator.patch_embed.proj.weight" not in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state and "aggregator.patch_embed.proj.weight" not in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[VGGT] 警告: 有 {len(missing)} 个权重未加载 (前几个: {missing[:3]})")
    if unexpected:
        print(f"[VGGT] 警告: 有 {len(unexpected)} 个多余权重 (前几个: {unexpected[:3]})")
    model.eval().to(device)
    return model


def save_depth_visualizations(depth, out_dir):
    """depth: [S, H, W, 1] numpy。每帧存成伪彩色 png。"""
    try:
        from PIL import Image
    except ImportError:
        print("[VGGT] 未安装 Pillow，跳过深度可视化")
        return
    os.makedirs(out_dir, exist_ok=True)
    d = depth[..., 0] if depth.ndim == 4 else depth  # [S, H, W]
    for i in range(d.shape[0]):
        frame = d[i]
        valid = np.isfinite(frame)
        if valid.sum() == 0:
            continue
        lo, hi = np.percentile(frame[valid], 2), np.percentile(frame[valid], 98)
        norm = np.clip((frame - lo) / max(hi - lo, 1e-6), 0, 1)
        # 简单 turbo-ish 伪彩: 用 viridis 近似 (无 matplotlib 依赖)，这里退化成灰度更稳
        img = (norm * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(out_dir, f"frame_{i:03d}.png"))
    print(f"[VGGT] 已保存深度可视化到 {out_dir}")


def export_point_cloud(points, colors, conf, conf_percent, out_dir):
    """
    points: [N, 3], colors: [N, 3] in 0..1 or 0..255, conf: [N]
    导出 ply + glb
    """
    import trimesh

    points = points.reshape(-1, 3)
    colors = colors.reshape(-1, 3)
    conf = conf.reshape(-1)

    # 去掉非有限点
    finite = np.isfinite(points).all(axis=1)
    points, colors, conf = points[finite], colors[finite], conf[finite]

    # 置信度过滤
    if conf_percent > 0 and conf.size > 0:
        thresh = np.percentile(conf, conf_percent)
        keep = conf >= thresh
        points, colors = points[keep], colors[keep]
        print(f"[VGGT] 置信度过滤: 阈值={thresh:.4f}, 保留 {keep.sum()}/{keep.size} 点")

    if colors.max() <= 1.0 + 1e-6:
        colors = (colors * 255).clip(0, 255)
    colors = colors.astype(np.uint8)

    pc = trimesh.PointCloud(vertices=points, colors=colors)
    ply_path = os.path.join(out_dir, "point_cloud.ply")
    glb_path = os.path.join(out_dir, "point_cloud.glb")
    pc.export(ply_path)
    try:
        scene = trimesh.Scene([pc])
        scene.export(glb_path)
    except Exception as e:
        print(f"[VGGT] GLB 导出失败 (ply 已生成): {e}")
    print(f"[VGGT] 点云已导出: {ply_path}  ({len(points)} 点)")


def main():
    args = parse_args()

    image_paths = find_images(args.image_dir)
    if not image_paths:
        raise SystemExit(f"在 {args.image_dir} 没找到图片 (支持: {IMAGE_EXTS})")
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    print(f"[VGGT] 找到 {len(image_paths)} 张图片，来自 {args.image_dir}")

    if not os.path.exists(args.model_path):
        raise SystemExit(f"找不到权重 {args.model_path}\n请先按 download_model.sh / README.md 下载模型")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # RTX 5090 (sm_120) 支持 bf16；否则退回 fp16
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"[VGGT] device={device}, amp_dtype={amp_dtype}")

    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map

    model = load_model(args.model_path, device)

    print("[VGGT] 预处理图片...")
    images = load_and_preprocess_images(image_paths).to(device)  # [S, 3, H, W]

    print("[VGGT] 前向推理中 (图越多越慢/越吃显存)...")
    t0 = time.time()
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=amp_dtype) if device == "cuda" else torch.no_grad():
            # 加 batch 维 -> [1, S, 3, H, W]
            predictions = model(images[None])
    torch.cuda.synchronize() if device == "cuda" else None
    print(f"[VGGT] 推理完成，用时 {time.time() - t0:.1f}s")

    # 解析位姿
    image_hw = images.shape[-2:]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], image_hw)
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    # 张量 -> numpy，去掉 batch 维
    np_pred = {}
    for k, v in predictions.items():
        if isinstance(v, torch.Tensor):
            arr = v.detach().cpu().float().numpy()
            np_pred[k] = arr[0] if arr.shape[0] == 1 else arr

    os.makedirs(args.output_dir, exist_ok=True)

    # 深度反投影成世界点云 (官方推荐方式，比 world_points 头更准)
    depth = np_pred["depth"]              # [S, H, W, 1]
    extr = np_pred["extrinsic"]           # [S, 3, 4]
    intr = np_pred["intrinsic"]           # [S, 3, 3]
    world_points = unproject_depth_map_to_point_map(depth, extr, intr)  # [S, H, W, 3]

    # 颜色来自输入图: [S, 3, H, W] -> [S, H, W, 3]
    rgb = np_pred["images"] if "images" in np_pred else images.detach().cpu().float().numpy()
    rgb = np.transpose(rgb, (0, 2, 3, 1))  # [S, H, W, 3]

    conf = np_pred.get("depth_conf", np.ones(depth.shape[:3], dtype=np.float32))  # [S, H, W]

    np_pred["world_points_from_depth"] = world_points
    np.savez_compressed(os.path.join(args.output_dir, "predictions.npz"), **np_pred)
    print(f"[VGGT] 原始预测已保存: {os.path.join(args.output_dir, 'predictions.npz')}")

    export_point_cloud(world_points, rgb, conf, args.conf_percent, args.output_dir)
    save_depth_visualizations(depth, os.path.join(args.output_dir, "depth"))

    print("\n[VGGT] 全部完成 ✅")
    print(f"  点云:   {os.path.join(args.output_dir, 'point_cloud.ply')} / .glb")
    print(f"  原始量: {os.path.join(args.output_dir, 'predictions.npz')}")
    print(f"  深度图: {os.path.join(args.output_dir, 'depth/')}")


if __name__ == "__main__":
    main()
