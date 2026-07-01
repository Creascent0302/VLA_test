# VGGT 3D 重建测试

用 [VGGT](https://github.com/facebookresearch/vggt)（facebook/VGGT-1B，Visual Geometry
Grounded Transformer）对一个文件夹里的图片做前馈式 3D 重建：一次推理同时输出相机位姿、
深度图和点云，**不需要 COLMAP、不需要逐场景优化**。本目录用于快速测试效果，跑通后再决定
是否接入你的 VLA 方法。

## 目录结构
```
vggt_test/
├── README.md            # 本文件
├── run_vggt.py          # 主程序：读图 → VGGT 推理 → 导出点云/深度/原始量
├── download_model.sh    # 下载权重到 /home/liuzonghao/pretrained_models/VGGT-1B
├── requirements.txt     # 额外依赖 (vggt 本体 + trimesh)
├── sample_images/       # 把要重建的测试图片放这里 (或用 --image_dir 指定别处)
└── outputs/             # 结果输出 (点云 / 深度 / npz)
```

## 一、环境准备（你自己执行，需联网）

复用现有的 `qwen` 环境（torch 2.7.1+cu128，已验证支持 RTX 5090 / sm_120 的 bf16）：

```bash
conda activate qwen
cd /home/liuzonghao/VLA_test/vggt_test

# 安装 VGGT 本体 + trimesh（torch 等已具备，不会重装）
pip install trimesh
pip install git+https://github.com/facebookresearch/vggt.git
# 国内拉 github 慢的话，可改用镜像或先 git clone 再 pip install -e .
```

> 说明：sm_120 上 **flash-attention 不可用**，VGGT 默认走 PyTorch SDPA，无需额外配置。

## 二、下载模型（你自己执行，需联网）

权重放到数据盘（`pretrained_models` 已软连接到 `/data/...`）：

```bash
bash download_model.sh
# 等价于:
# huggingface-cli download facebook/VGGT-1B model.pt \
#     --local-dir /home/liuzonghao/pretrained_models/VGGT-1B --local-dir-use-symlinks False
```
约 5GB，下载后得到 `/home/liuzonghao/pretrained_models/VGGT-1B/model.pt`。
国内慢可先 `export HF_ENDPOINT=https://hf-mirror.com`。

## 三、运行

把图片（同一场景的多视角，重叠越多越好；jpg/png 等都行）放进 `sample_images/`，然后：

```bash
conda activate qwen
python run_vggt.py                                   # 用默认 sample_images/
python run_vggt.py --image_dir /path/to/your/images  # 指定别的文件夹
python run_vggt.py --image_dir ./sample_images --max_images 24 --conf_percent 50
```

参数：
- `--image_dir`   待重建图片文件夹（默认 `sample_images/`）
- `--max_images`  最多用多少张（默认 0=全部）。**图越多越吃显存**，建议先 8~24 张测试
- `--conf_percent` 按深度置信度百分位过滤点云（默认 50，去掉一半低置信点；设 0 = 不过滤）
- `--model_path`  权重路径（默认指向上面下载的位置）

## 四、输出（在 `outputs/`）

| 文件 | 内容 |
|------|------|
| `point_cloud.ply` | 彩色点云，用 MeshLab / CloudCompare / Open3D 打开 |
| `point_cloud.glb` | 彩色点云，任意 GLB 查看器 / Blender 打开 |
| `predictions.npz` | 原始预测：`extrinsic`(位姿) / `intrinsic`(内参) / `depth` / `depth_conf` / `world_points_from_depth` 等，后续接入你的方法直接 `np.load` 读 |
| `depth/frame_XXX.png` | 每帧深度可视化，肉眼检查用 |

## 五、显存与注意事项

- VGGT 把所有帧一起做全局注意力，**帧数越多显存峰值越高**。单张 5090（32GB）跑几十张
  518 分辨率图片通常没问题；如果 OOM，减少 `--max_images`。
- 点云用**深度图反投影**（官方推荐，比 `world_points` 头直接输出更准）。
- 这是前馈推理，秒级出结果；适合先快速判断重建质量，再决定是否接入 VLA pipeline。

## 六、后续接入你的方法

`predictions.npz` 里已包含可直接复用的几何量：每帧 `depth`（米制深度）、相机
`extrinsic`/`intrinsic`、统一坐标系下的 `world_points_from_depth` 和置信度。你的导航方法
若需要单目深度 / 度量尺度 / 多视角点云，可直接从这里取，无需再跑 COLMAP。
