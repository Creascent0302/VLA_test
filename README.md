# VLA Navigation Baseline (v2)

室内机器人导航的 **VLA（Vision-Language-Action）** 系统，以 Qwen2.5-VL 为决策大脑。
单目 RGB、Habitat 仿真起步、可迁移实车（ROS2）、为后续研究预留扩展。

> **设计细节看 [ARCHITECTURE.md](ARCHITECTURE.md)；训练原理看 [training/PRINCIPLES.md](training/PRINCIPLES.md)。** 本文是上手指南。

---

## 这套系统现在长什么样

两种策略，同一套接口：

| 策略 | `policy.type` | 说明 |
|---|---|---|
| **v2 分层规划器（推荐）** | `planner` | VLM 出"子目标方向"，低层快执行；候选投影 + 空间记忆 + RGB优先感知 + 鲁棒停止 |
| v1 反应式（baseline/消融） | `vlm` | 单帧→VLM→微动作，保留用于对照 |
| random / forward | `random`/`forward` | 下界基线 |

v2 的六根支柱与设计理由见 [ARCHITECTURE.md](ARCHITECTURE.md)。一句话：把"单帧→微动作"的反应式策略，升级成 **分层 + 空间记忆 + RGB优先感知** 的模块化 VLA。

---

## 目录结构

```
vla_nav/
├── envs/          base_env.py(NavAction/Goal/Subgoal/Observation) · simple_env · habitat_env(0.3.x)
├── perception/    depth.py(Depth Anything V2, 可选) · traversability.py(可通行/clearance)   [Pillar 3]
├── mapping/       spatial_memory.py(俯视探索图+前沿+文字摘要)                                [Pillar 4]
├── models/        qwen_vl.py(Qwen2.5-VL 后端, 共享加载)
├── policies/      vlm_planner.py(分层规划器) · vlm_policy.py(反应式) · prompts.py · random_policy.py
├── control/       macro.py(Subgoal→NavAction 宏动作展开, 低层)                              [Pillar 1]
├── memory/        episodic.py(帧/位置历史, 物理卡死检测)
└── eval/          runner.py(主循环+提交式逃逸) · metrics.py(SR/SPL/NE)
deploy/ros2_bridge.py     异步三线程+看门狗(实车)                                            [Pillar 6]
training/                 collect_expert → build_dataset → train_lora  (+ PRINCIPLES.md)
tests/                    test_phase0_fixes.py · test_phase2_arch.py  (19 个, 全 GPU-free)
configs/default.yaml      所有参数, 命令行可覆盖
```

---

## 快速上手

### 0. 跑测试（无需 GPU/Habitat）
```bash
conda activate qwen
python tests/test_phase0_fixes.py     # 9/9：bug 修复
python tests/test_phase2_arch.py      # 10/10：v2 架构逻辑
```

### 1. SimpleGrid 冒烟（验证管线，非能力测试）
SimpleGrid 渲染太抽象，**不能测真实导航能力**，只用来确认管线通。需要一张 ≥16GB 空闲的 GPU 跑 7B VLM：
```bash
# 反应式 baseline（先确认 VLM 推理 + 解析 + 逃逸都正常）
python evaluate.py policy.type=vlm policy.vlm.prompt_style=concise \
    env.max_steps=40 eval.num_episodes=2 eval.save_dir=results/smoke

# v2 规划器在 SimpleGrid 上跑（关掉深度，SimpleGrid 无真实深度）
python evaluate.py policy.type=planner policy.planner.use_depth=false \
    env.max_steps=60 eval.num_episodes=2
```

### 2. Habitat + HM3D（真实场景，看真数字）
```bash
bash scripts/install_habitat.sh           # 建 vlanav 环境(habitat-sim+lab 0.3.x + cu128 torch)
conda activate vlanav
bash scripts/download_hm3d.sh             # HM3D 场景 + ObjectNav 回合(需 Matterport token)

# v2 规划器（最好架构）
python evaluate.py env.type=habitat policy.type=planner \
    env.habitat.split=val_mini eval.num_episodes=20 eval.save_dir=results/zs_planner
```

结果在 `results/<dir>/summary.yaml`（SR / SPL / NE）。

---

## 训练（Track A：模仿学习 + LoRA）

仿真器自带几何最短路专家 = 免费数据生成器。完整原理见 [training/PRINCIPLES.md](training/PRINCIPLES.md)。

```bash
conda activate vlanav
# 1. 采专家轨迹 (RGB+目标→专家动作)
python training/collect_expert.py --episodes 200 --split train --out data/expert/train
# 2. 转 VLM 训练格式 (同时产出 LLaMA-Factory 格式)
python training/build_dataset.py --in data/expert/train --out data/expert/train --balance
# 3a. 透明 LoRA 微调 (HF+PEFT, 教学用)
python training/train_lora.py --data data/expert/train/train_sft.jsonl \
    --out checkpoints/objnav_lora --epochs 1 --merge
# 3b. 或用 LLaMA-Factory (省心, 推荐, 见 PRINCIPLES.md)

# 部署微调后的策略并与零训练对照
python evaluate.py env.type=habitat policy.type=vlm policy.vlm.prompt_style=concise \
    policy.vlm.model_path=checkpoints/objnav_lora/merged eval.save_dir=results/bc_reactive
```

---

## 关键配置（[configs/default.yaml](configs/default.yaml)，命令行 `a.b=c` 覆盖）

| 参数 | 默认 | 说明 |
|---|---|---|
| `policy.type` | `planner` | `planner` / `vlm` / `random` / `forward` |
| `policy.planner.use_depth` | `true` | Depth Anything V2（首次用自动下载）；`false`=纯VLM |
| `policy.planner.reach_m` | `1.5` | 单个子目标最多前进多远再复检 |
| `policy.planner.stop_min_prox` | `0.55` | STOP 距离门：中心要足够近才允许停 |
| `policy.planner.fov_deg/turn_angle_deg/step_size_m` | 79/30/0.25 | **必须与 env 几何一致**（Habitat 默认值） |
| `env.type` | `simple_grid` | `simple_grid`（免装）/ `habitat` |
| `eval.stuck_window` | `8` | 触发提交式逃逸机动的阈值 |

---

## 实车迁移（ROS2）

`NavAction` 在 SimpleGrid / Habitat / 实车完全一致；策略代码零修改，仅包一层 ROS2。
异步三线程（相机回调 / VLM ~1Hz / 控制 10Hz）+ 看门狗（VLM 3s 无响应急停）见 [deploy/ros2_bridge.py](deploy/ros2_bridge.py)。低层宏动作展开器（[control/macro.py](control/macro.py)）在实车上可换成 Nav2/PID，规划器不变。

```bash
python deploy/ros2_bridge.py --model <Qwen2.5-VL路径> --goal "find the chair"
```

---

## 当前状态

- ✅ 诊断并修复了 SR=0 的根因（评测循环的左右摆头死循环 + 解析误停 + token 截断），19 个测试全过。
- ✅ v2 模块化分层架构落地（感知/空间记忆/规划器/宏动作/异步安全）。
- ✅ Habitat 0.3.x 接入 + HM3D 下载脚本 + 训练 pipeline（采集/处理/LoRA）。
- ⏳ 待你完成：Habitat 安装 + HM3D 下载（需注册 token）→ 即可在真实场景出数字。
- 📌 Habitat env wrapper 有 2-3 处标了 `[VERIFY]`，需在你装好 Habitat 后用真实 API 校验微调。
