# 训练原理与流程（Track A：模仿学习 + LoRA 微调）

这篇讲清楚"为什么这样训、每一步在干什么"。配套代码：
`collect_expert.py`（采数据）→ `build_dataset.py`（转格式）→ `train_lora.py`（微调）。

---

## 0. 一句话

**仿真器自带一个"会作弊的专家"（知道地图和目标位置的几何最短路 oracle）。我们让它走一遍，把"它在每一帧看到的 RGB + 它当时选的动作"记录下来，然后教 VLM 只看 RGB 去模仿这个专家。** 这就是行为克隆（Behavior Cloning, BC），是 ObjectNav 最标准、最省的训练路径——不需要任何人工标注。

---

## 1. 为什么先做模仿学习，而不是强化学习（RL）

| | 模仿学习 (BC) | 强化学习 (RL) |
|---|---|---|
| 监督信号 | 专家动作（最短路 oracle，免费） | 稀疏奖励（到达目标才 +1），难学 |
| 样本效率 | 高（每帧都有标签） | 低（需要海量交互） |
| 训练稳定性 | 高（就是监督学习） | 低（调参地狱） |
| 适合做 baseline | ✅ 是 | ❌ 后期再上 |

**结论**：先用 BC 把 VLM 教到"会跟着最短路走"，这是最快拿到一个能打的训练版策略的方式。RL（或 DAgger 数据聚合）作为后续提升手段。

---

## 2. 专家是谁：ShortestPathFollower

`collect_expert.py` 用的 `habitat.tasks.nav.shortest_path_follower.ShortestPathFollower`：

- 它能访问**导航网格（navmesh）和目标位置**——这是"特权信息"，VLM 永远看不到。
- 每一步它在当前位姿调用 `get_next_action(goal_pos)`，贪心地沿测地最短路返回下一个**底层动作**（FORWARD / TURN_LEFT / TURN_RIGHT / STOP）。
- 对 ObjectNav，目标是一个物体（有多个可达视点 view_points），我们target**测地距离最近的视点**。

我们记录的样本就是：`(当前RGB帧, 目标类别, 专家这一步选的动作)`。专家有上帝视角，学生（VLM）只有 RGB——学生要学会"在只有 RGB 时，模仿上帝会怎么走"。

---

## 3. 分布漂移（Distribution Shift）与 DAgger —— BC 的经典病

BC 的根本弱点：训练时看到的都是**专家轨迹上的状态**（专家很少撞墙、很少走偏）。但部署时学生一旦犯小错（比如偏了 15°），就进入**专家轨迹上从没出现过的状态**，于是越错越离谱（误差累积）。

**解法 DAgger（Dataset Aggregation）**：
1. 用当前学生策略去跑（它会进入它自己会到达的"非专家"状态）。
2. 在这些学生访问到的状态上，**再问专家**"你会怎么走"，得到新标签。
3. 把新数据并入训练集，重训。循环。

这样学生就学到了"犯错后如何纠正"。本仓库的采集脚本默认是纯 BC（第 0 轮）；做 DAgger 只需：用训练后的策略替换专家来**驱动**环境、但仍用专家**打标签**（`get_next_action`），再 append 到 `samples.jsonl` 重训。这是最值得做的第一个提升。

---

## 4. LoRA：为什么不全参微调

全参微调 7B 模型：显存爆炸、易过拟合、易灾难性遗忘（把 VLM 原有的视觉常识训没了）。

**LoRA（Low-Rank Adaptation）**：
- **冻结** 原始 7B 权重，在每个被适配的线性层旁边加一对小矩阵 `A(d×r), B(r×d)`，`r` 很小（如 16）。前向变成 `W x + B(A x)`。
- 只训练 `A,B`——可训练参数通常 **<1%**。显存小、快、几乎不遗忘。
- 本脚本：**冻结视觉塔**（`visual.*`），只在语言决策层（`q/k/v/o_proj`, `gate/up/down_proj`）加 LoRA。导航的"看懂图"能力用预训练的，"如何决策"用微调的。

部署时把 LoRA 合并回主干（`--merge`）或运行时挂载适配器即可。

---

## 5. 数据格式与"只在答案上算 loss"

VLM 的 SFT 本质是：给定 `<图> + 用户提问`，让模型续写 `助手回答`。关键细节——**loss 只在"回答 token"上计算**，prompt 和图像 token 全部 mask 成 `-100`（不参与 loss）。否则模型会去拟合 prompt，跑偏。

`train_lora.py` 的做法（标准配方）：
1. 用 `apply_chat_template` 拼出完整对话文本（含答案）和"仅 prompt"文本（到助手开头为止）。
2. 处理器把图像展开成图像 token，得到 `input_ids`。
3. `labels = input_ids.clone()`；把前 `len(prompt_ids)` 个 token 和 padding 全设为 `-100`。
4. 于是只有 `FORWARD` / `TURN_LEFT` 这几个答案 token 贡献 loss。

**训练/推理 prompt 必须一致**：我们训练用的 `build_concise_prompt`（和推理时 `policy.vlm.prompt_style=concise` 完全相同）。所以微调后这样部署：

```bash
python evaluate.py env.type=habitat policy.type=vlm \
    policy.vlm.prompt_style=concise \
    policy.vlm.model_path=checkpoints/objnav_lora/merged
```

---

## 6. 两条训练路线

### 路线 A（透明/教学）：`train_lora.py`
HF `Trainer` + `peft`，你能看到上面每一步的真实实现。适合理解原理、做自定义改动。可能需要按你的 transformers 版本微调一两处（已尽量按通用写法）。

### 路线 B（推荐/省心）：LLaMA-Factory
经过大量验证、对 Qwen2.5-VL 支持完善。直接吃 `build_dataset.py` 产出的 `train_llamafactory.json`。

```bash
pip install llamafactory
# 1) 注册数据集：在 LLaMA-Factory 的 data/dataset_info.json 加一条
#    "objnav": {"file_name": ".../train_llamafactory.json", "formatting": "sharegpt",
#               "columns": {"messages": "messages", "images": "images"}}
# 2) 训练
llamafactory-cli train \
    --stage sft --do_train --model_name_or_path /home/liuzonghao/pretrained_models/Qwen2.5-VL-7B-Instruct \
    --dataset objnav --template qwen2_vl --finetuning_type lora \
    --lora_target all --freeze_vision_tower true \
    --per_device_train_batch_size 2 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --num_train_epochs 1 --bf16 \
    --output_dir checkpoints/objnav_lora_lf
# 3) 合并导出后，同样用 policy.vlm.model_path 指向导出目录
```

ms-swift 亦可（`swift sft --model Qwen2.5-VL-7B-Instruct --dataset ...`），三选一即可。

---

## 7. 怎么评估（对照实验）

训练的意义要用数字证明。建议三组对照，都在 Habitat val 上跑：

```bash
# A. 零训练 reactive baseline（修复后）
python evaluate.py env.type=habitat policy.type=vlm policy.vlm.prompt_style=concise \
    eval.save_dir=results/zs_reactive
# B. 零训练 v2 planner（我们的"最好架构"）
python evaluate.py env.type=habitat policy.type=planner eval.save_dir=results/zs_planner
# C. BC 微调后的 reactive
python evaluate.py env.type=habitat policy.type=vlm policy.vlm.prompt_style=concise \
    policy.vlm.model_path=checkpoints/objnav_lora/merged eval.save_dir=results/bc_reactive
```

看 SR / SPL / NE 三个数。预期：B（结构化零训练）> A；C（BC）相对 A 大幅提升；B vs C 的对比正是"架构 vs 数据"的有趣研究问题。

---

## 8. 进阶：从"模仿微动作"升级到"模仿规划器选择"

当前 BC 教的是**reactive 微动作**。要直接提升 v2 **planner**，可以改成模仿"候选选择"：
- 采集时同样跑专家，但记录 planner 当时**投影出的候选**，并把专家的测地动作映射到**最接近的候选编号**作为标签。
- 然后微调 VLM 输出 `ACTION: <编号>`（planner 的 prompt 格式）。
- `samples.jsonl` 已记录 pose/goal，足以离线重建候选并打标签——这是一个干净的后续工作。
