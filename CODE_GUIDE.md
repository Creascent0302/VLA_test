# 代码阅读指南（CODE_GUIDE）

> 这份文档解决一个问题：**第一次打开这个仓库，该按什么顺序读代码、每一步的关键代码在做什么。**
>
> 设计动机请先读 [ARCHITECTURE.md](ARCHITECTURE.md)，训练原理读 [training/PRINCIPLES.md](training/PRINCIPLES.md)，上手命令读 [README.md](README.md)。本文是**代码层**的导读，假设你已大致知道"为什么这么设计"，专注"代码长什么样、怎么串起来"。

---

## 0. 全局心智模型（一张图先记住）

整个系统是一个**评测循环**：`环境` 给观测 → `策略` 出动作 → `环境` 执行 → 算指标。所有抽象都围绕这条循环。

```
evaluate.py  (入口/装配)
   │  读 configs/default.yaml，造 env + policy
   ▼
eval/runner.py  EpisodeRunner.run()           ← 主循环在这里
   │  for each step:
   │    obs ──► policy.act(obs) ──► NavAction  ← 决策
   │            │(被 runner 的"卡死逃逸"包一层)
   │    NavAction ──► env.step() ──► obs', done, info
   │    memory.add(obs, action)                ← 卡死检测用
   ▼
eval/metrics.py  汇总 SR / SPL / NE
```

两种策略，**同一个 `act(obs)->NavAction` 接口**：

| 策略 | 文件 | 一句话 |
|---|---|---|
| v1 反应式（baseline） | `policies/vlm_policy.py` | 单帧 RGB → VLM → 一个微动作 |
| **v2 分层规划器（主角）** | `policies/vlm_planner.py` | VLM 出"子目标方向"，低层展开成多步微动作；带候选投影+空间记忆+感知 |

**贯穿一切的三个数据类型**（在 [vla_nav/envs/base_env.py](vla_nav/envs/base_env.py)）：`NavAction`（4个离散动作）、`Observation`（环境给策略的输入）、`Subgoal`（v2 规划器的高层输出）。读懂这三个，半个仓库就通了。

---

## 1. 推荐阅读顺序总览

按"**被依赖的先读**"排序，从数据契约到上层应用：

| 阶段 | 读什么 | 为什么这个顺序 |
|---|---|---|
| **① 数据契约** | [base_env.py](vla_nav/envs/base_env.py) | 所有模块都 import 它，是地基 |
| **② 入口装配** | [evaluate.py](evaluate.py) + [configs/default.yaml](configs/default.yaml) | 看清"谁造了谁、参数从哪来" |
| **③ 评测循环** | [eval/runner.py](vla_nav/eval/runner.py) → [eval/metrics.py](vla_nav/eval/metrics.py) → [memory/episodic.py](vla_nav/memory/episodic.py) | 主循环 + 指标 + 卡死检测，系统骨架 |
| **④ 环境实现** | [envs/simple_env.py](vla_nav/envs/simple_env.py) → [envs/habitat_env.py](vla_nav/envs/habitat_env.py) | 先读零依赖的简单环境，再读真实仿真 |
| **⑤ 策略-baseline** | [base_policy.py](vla_nav/policies/base_policy.py) → [random_policy.py](vla_nav/policies/random_policy.py) → [prompts.py](vla_nav/policies/prompts.py) → [models/qwen_vl.py](vla_nav/models/qwen_vl.py) → [vlm_policy.py](vla_nav/policies/vlm_policy.py) | 从最简单的策略爬到 v1 反应式 VLM 策略 |
| **⑥ 策略-v2核心** | [perception/depth.py](vla_nav/perception/depth.py) + [traversability.py](vla_nav/perception/traversability.py) → [mapping/spatial_memory.py](vla_nav/mapping/spatial_memory.py) → [control/macro.py](vla_nav/control/macro.py) → **[policies/vlm_planner.py](vla_nav/policies/vlm_planner.py)** | 先读规划器依赖的 4 个零件，最后读把它们串起来的规划器 |
| **⑦ 训练** | [collect_expert.py](training/collect_expert.py) → [build_dataset.py](training/build_dataset.py) → [train_lora.py](training/train_lora.py) | 采数据 → 转格式 → LoRA 微调，三步流水线 |
| **⑧ 部署** | [deploy/ros2_bridge.py](deploy/ros2_bridge.py) | 同一份策略包成 ROS2 节点上实车 |
| **⑨ 测试** | [tests/test_phase0_fixes.py](tests/test_phase0_fixes.py) + [tests/test_phase2_arch.py](tests/test_phase2_arch.py) | 19 个 GPU-free 测试，可当"可执行的用法示例"读 |

> **只想跑起来**：读 ①②③ 足矣。**要改架构/做研究**：⑥ 是重点。**要训练**：⑦。

---

## 2. 逐步精读

### 阶段 ① 数据契约 — [vla_nav/envs/base_env.py](vla_nav/envs/base_env.py)

整个系统的"类型系统"。四个东西：

**`NavAction`（[base_env.py:9](vla_nav/envs/base_env.py#L9)）** — 4 个离散动作 `STOP/FORWARD/TURN_LEFT/TURN_RIGHT`，仿真和实车**完全一致**（不变量1）。最关键的是解析器 `parse()`：

```python
# base_env.py:16  把 VLM 的自由文本输出鲁棒地解析成动作
scopes = ([lines[-1]] if lines else []) + [t]   # 先看最后一行，再看全文
for scope in scopes:
    best_pos, best_act = -1, None
    for kw, act in keywords:
        pos = scope.rfind(kw)        # 取"最右"关键词
        if pos > best_pos: ...
```
**要点**：CoT 输出里经常先说"我不该 STOP"再给 `FORWARD`。老解析器按优先级匹配会误判成 STOP。这里改成 **(a) 优先看最后一行 (b) 取最右关键词**——这是当年 SR=0 的修复点之一。`allow_digits` 只在"视觉箭头"提示风格下开（避免 CoT 里的杂散数字误匹配）。

**`Goal`（[base_env.py:75](vla_nav/envs/base_env.py#L75)）** — VLN 可扩展的目标抽象。现在用 `object_goal("chair")`，将来 `instruction_goal(...)` 做 VLN **不改架构、只换目标类型+提示词**（不变量2）。`point`/`image` 字段是 PointNav/ImageNav 的预留口。

**`Subgoal`（[base_env.py:98](vla_nav/envs/base_env.py#L98)）** — **v2 的灵魂**。高层规划器的输出，是一个**相对运动目标**而非微动作：`turn_deg`（先转多少度，+左 -右）、`forward_m`（再直走多远）、`stop`、`confidence`（不确定性研究钩子）、`rationale`。

**`Observation`（[base_env.py:112](vla_nav/envs/base_env.py#L112)）** — 环境给策略的全部输入。核心 `rgb`+`goal_text`；`position`/`heading` 给空间记忆用；`depth`（仿真真值）/`est_depth`（单目估计）/`traversability` 给感知用。**位姿契约**（见 [mapping/__init__.py](vla_nav/mapping/__init__.py) 注释）：地面坐标取 `(position[0], position[2])`，`heading` 右转增大——所有环境必须满足，否则空间记忆全错。

**`BaseEnv`（[base_env.py:128](vla_nav/envs/base_env.py#L128)）** — 抽象基类，4 个方法 `reset/step/close/max_steps`。Habitat、SimpleGrid、实车都实现它。

> 读完这一个文件，你已经掌握了系统的全部数据流动词。

---

### 阶段 ② 入口装配 — [evaluate.py](evaluate.py) + [configs/default.yaml](configs/default.yaml)

`evaluate.py` 是**纯装配器**，没有业务逻辑，只做三件事：

1. **配置加载（[evaluate.py:37](evaluate.py#L37)）**：读 YAML，再用命令行 `a.b=c` 覆盖。`_coerce()` 把字符串转 bool/int/float。所以 `python evaluate.py policy.type=vlm eval.num_episodes=5` 这种覆盖是在这里实现的。
2. **工厂函数 `build_env`（[evaluate.py:80](evaluate.py#L80)）/ `build_policy`（[evaluate.py:106](evaluate.py#L106)）**：根据 `env.type` / `policy.type` 字符串 new 出对应类。**想加新环境/新策略，就在这两个函数里加一个 `elif` 分支**——这是系统的主要扩展点。
3. **`main()`（[evaluate.py:152](evaluate.py#L152)）**：装配 env+policy → 交给 `EpisodeRunner.run()` → 打印并保存 `summary.yaml`。

[configs/default.yaml](configs/default.yaml) 是**唯一配置真相**。重点看：
- `policy.planner.*`：v2 规划器的所有旋钮，注释标了哪些"**必须与 env 几何一致**"（fov/turn/step）。
- `policy.vlm.*`：v1 反应式的旋钮。
- 顶部注释解释了 Habitat 是加载 habitat-lab **包内置**配置 `benchmark/nav/objectnav/objectnav_hm3d.yaml`（不是本仓库的文件）再打 override。

---

### 阶段 ③ 评测循环 — runner / metrics / episodic

**[eval/runner.py](vla_nav/eval/runner.py)** 是系统骨架。`run()`（[runner.py:55](vla_nav/eval/runner.py#L55)）跑 N 个回合；`_run_episode()`（[runner.py:78](vla_nav/eval/runner.py#L78)）是单回合的 `while not done` 循环：取动作 → 存记忆 → `env.step` → 记录轨迹。

最关键的是 **`_get_action_with_unstuck()`（[runner.py:133](vla_nav/eval/runner.py#L133)）——SR=0 的根因修复点**：

```python
# runner.py:150  逃逸机动正在进行 → 一口气执行完，不调 VLM
if self._escape_queue:
    return self._escape_queue.pop(0)
action = self._policy.act(obs)
stuck = self._memory.is_physically_stuck() or self._memory.is_stuck(self._stuck_window)
if stuck or loop:
    # 关键：单向转 K 步 + 前进 M 步（"提交式"机动），而不是每步注入反向转
    self._escape_queue = [turn] * n_turn + [NavAction.FORWARD] * n_forward
```
**要点**：老代码每步注入"上一次转向的反方向"，导致 `LEFT/RIGHT` 净旋转为零、原地摆头死循环（这就是当年 SR=0）。修复是**一次性 committed 机动**：朝固定方向连转几步再前进几步，**物理上挪动+换视角**才能真正打破循环。方向交替、幅度随重复次数升级（`n_turn = 2 + self._consecutive_escapes`）。

**[memory/episodic.py](vla_nav/memory/episodic.py)** 是卡死检测的三个判据，注意它们的区别：
- `is_physically_stuck()`（[episodic.py:64](vla_nav/memory/episodic.py#L64)）：**主判据**，看最近 window 步位移是否 < 0.3m（需要 position）。
- `is_stuck()`（[episodic.py:52](vla_nav/memory/episodic.py#L52)）：连续同一**旋转**动作 → 卡死；**连续 FORWARD 不算**（走廊直行是对的）。
- `loop_detected()`（[episodic.py:79](vla_nav/memory/episodic.py#L79)）：无位姿时的兜底，靠帧间像素均值相似度判断"在转圈"。

**[eval/metrics.py](vla_nav/eval/metrics.py)** 是纯统计：`SR`（成功率）、`SPL`（路径长度加权成功率，[metrics.py:46](vla_nav/eval/metrics.py#L46)）、`NE`（终点测地距离，即使 SR=0 也有信息量）。

---

### 阶段 ④ 环境实现 — simple_env / habitat_env

**先读 [envs/simple_env.py](vla_nav/envs/simple_env.py)**（零依赖，只用 pygame）。它是一个 8×8 网格 + DDA 光线投射渲染的第一人称视图。`step()`（[simple_env.py:99](vla_nav/envs/simple_env.py#L99)）实现动作语义与 success/SPL；`_render_view()`（[simple_env.py:152](vla_nav/envs/simple_env.py#L152)）做光线投射。**注意它的定位**：`SimpleGrid 渲染太抽象，不能测真实导航能力，只用来验证管线通**。读它是为了用最少的代码看懂 `BaseEnv` 接口怎么落地。

**再读 [envs/habitat_env.py](vla_nav/envs/habitat_env.py)**（真实场景，照片级 HM3D）。设计要点（文件头注释有）：
- **不自己写 hydra 配置**，而是 `habitat.get_config()` 加载包内置 ObjectNav-HM3D 配置，再防御性打 override（每个 override 包 `try/except`，[habitat_env.py:84](vla_nav/envs/habitat_env.py#L84) 的 `_try`），跨 0.3.x 小版本更稳。
- `_agent_pose()`（[habitat_env.py:155](vla_nav/envs/habitat_env.py#L155)）：从四元数算 `heading`，满足上面的位姿契约。
- 标了 **`# [VERIFY]`** 的 2-3 处（传感器 key、heading 正负号、follower 返回 dict/int）是"装好 Habitat 后需用真实 API 校验"的点，目前无法在本机验证。
- `sim` / `current_episode` 属性（[habitat_env.py:132](vla_nav/envs/habitat_env.py#L132)）是给训练数据采集（专家）开的口子。

---

### 阶段 ⑤ 策略-baseline — base / random / prompts / qwen_vl / vlm_policy

**[policies/base_policy.py](vla_nav/policies/base_policy.py)**：抽象基类，就一个 `act(obs)->NavAction` + 可选 `reset()`。所有策略的最小契约。

**[policies/random_policy.py](vla_nav/policies/random_policy.py)**：`RandomPolicy`/`ForwardPolicy` 下界基线，用来 sanity-check 评测管线。

**[policies/prompts.py](vla_nav/policies/prompts.py)**：所有提示词模板集中地。三种风格 + 规划器提示：
- `build_concise_prompt`（[prompts.py:20](vla_nav/policies/prompts.py#L20)）：极简，≤10 token，给小模型/求快。**也是训练时用的提示**（保证 train/test 一致）。
- `build_cot_prompt`（[prompts.py:41](vla_nav/policies/prompts.py#L41)）：思维链，三步走，准但慢。
- `build_planner_prompt`（[prompts.py:78](vla_nav/policies/prompts.py#L78)）：**v2 规划器专用**，把候选动作做成编号菜单（set-of-marks），要求 VLM 回 `ACTION: <号或STOP>` + `CONFIDENCE`。
- 共同套路（VLMnav 洞见）：把导航framed 成"**回答关于这张图的问题**"，比让 VLM 凭空生成动作 token 更可靠。

**[models/qwen_vl.py](vla_nav/models/qwen_vl.py)**：Qwen2.5-VL 后端，**全仓库唯一的模型加载+推理路径**，v1 和 v2 策略共享它（7B 权重只加载一次）。`generate(images, prompt)`（[qwen_vl.py:53](vla_nav/models/qwen_vl.py#L53)）：apply_chat_template → process_vision_info → 贪心解码（`do_sample=False`，可复现）。**RTX 5090 注意**：必须 `attn_implementation="sdpa"`，flash_attention_2 对 sm_120 要重编译。

**[policies/vlm_policy.py](vla_nav/policies/vlm_policy.py)**（v1 反应式）：最简单的 VLM 策略，单帧→VLM→一个动作。`act()`（[vlm_policy.py:74](vla_nav/policies/vlm_policy.py#L74)）：`_prepare_image`（缩放，visual 风格还叠箭头）→ `_build_prompt`（按风格选模板）→ `self._vlm.generate(...)` → `NavAction.parse`。维护一个滚动动作历史塞进提示。
> 📌 本文件已被精简：原来内联了一份和 `qwen_vl.py` 一模一样的模型加载/推理代码，现已删除，改为复用共享的 `QwenVL` 后端（详见文末"清理说明"）。

---

### 阶段 ⑥ 策略-v2核心（重点）

v2 规划器 [policies/vlm_planner.py](vla_nav/policies/vlm_planner.py) 依赖四个零件，**先读零件、最后读规划器**。

#### 6.1 感知 [perception/depth.py](vla_nav/perception/depth.py) + [traversability.py](vla_nav/perception/traversability.py)（Pillar 3）

核心设计：**分割/可通行优先于深度**。单目深度尺度不可靠，所以只当"相对近距信号"，不做度量建图。

- `MonocularDepth.proximity()`（[depth.py:60](vla_nav/perception/depth.py#L60)）：Depth Anything V2，输出 [0,1] 的**相对**近距图（1=最近）。**懒加载**（[depth.py:38](vla_nav/perception/depth.py#L38)）：首次用才下载模型，失败就降级（`use_depth=false` 仍能跑）。
- `Traversability`（[traversability.py:34](vla_nav/perception/traversability.py#L34)）：把可用的深度信号统一成**方向 clearance**。信号优先级（[traversability.py:40](vla_nav/perception/traversability.py#L40) `proximity_map`）：仿真真值深度 > 单目估计 > 几何先验（无深度时给一个中间略宽的弱先验，让规划器照样能跑）。
  - `region_clearance(obs, n_bins)`（[traversability.py:53](vla_nav/perception/traversability.py#L53)）：把图像下半部按水平方向切 N 个 bin，每个给 [0,1] 的"有多空"——用于**筛选+排序候选方向**。
  - `center_proximity(obs)`（[traversability.py:69](vla_nav/perception/traversability.py#L69)）：正前方中心块有多近——用作 **STOP 距离门**（Pillar 5）。

#### 6.2 空间记忆 [mapping/spatial_memory.py](vla_nav/mapping/spatial_memory.py)（Pillar 4）

治"乱逛"的最大杠杆。维护一张稀疏俯视探索图（free/occ/visited 三个集合 + Counter）。

- `update(obs, clearance)`（[spatial_memory.py:53](vla_nav/mapping/spatial_memory.py#L53)）：用位姿+各方向 clearance **前向投影**标记 free/occupied 格子，并累加当前格访问次数。
- `frontiers()`（[spatial_memory.py:85](vla_nav/mapping/spatial_memory.py#L85)）：free 格中"挨着未知格"的——即**前沿**（探索边界）。
- `text_summary(obs)`（[spatial_memory.py:115](vla_nav/mapping/spatial_memory.py#L115)）：**喂给 VLM 的核心产物**——把地图变成一句 heading 相对描述，如"已探索~N格；未探索开口在你的：左(2),前(1)；此处来过2次→换个新方向"。`_relative_bucket()`（[spatial_memory.py:100](vla_nav/mapping/spatial_memory.py#L100)）按 heading 把世界点分到 左/前/右/后。
- `thumbnail()`（[spatial_memory.py:137](vla_nav/mapping/spatial_memory.py#L137)）：可选的小俯视图（`use_map_thumbnail=true` 时也喂给 VLM）。

#### 6.3 低层 [control/macro.py](vla_nav/control/macro.py)（Pillar 1 的低层）

就一个函数 `expand_subgoal()`（[macro.py:9](vla_nav/control/macro.py#L9)）：把高层 `Subgoal(turn_deg, forward_m)` **展开成 `[NavAction]` 序列**（转角→整数个 TURN，距离→整数个 FORWARD，且 cap 在 `max_forward_steps` 以便走几步就重新感知/复检）。这样**动作空间在 sim/real 完全不变**，只是 VLM 调用频率降下来。实车上可把这个展开器换成 Nav2/PID，规划器不动（见 [control/__init__.py](vla_nav/control/__init__.py) 注释）。

#### 6.4 规划器 [policies/vlm_planner.py](vla_nav/policies/vlm_planner.py)（把上面全部串起来 = Pillars 1+2+3+4+5）

**这是 v2 的核心文件**。`act(obs)`（[vlm_planner.py:91](vla_nav/policies/vlm_planner.py#L91)）的每步逻辑：

```python
# vlm_planner.py:91
clearance = self._trav.region_clearance(obs)   # Pillar 3 感知
self._map.update(obs, clearance)               # Pillar 4 空间记忆

if self._queue:                                # 低层循环：子目标还没执行完
    nxt = self._queue[0]
    if nxt == FORWARD and self._reactive_block(obs):  # 前方突现障碍 → 反应式急停重规划
        self._queue = []
    else:
        return self._queue.pop(0)              # 直接吐下一个微动作，不调 VLM

subgoal = self._plan(obs, clearance)           # 队列空了才 REPLAN（调一次 VLM）
if subgoal.stop and not self._stop_allowed(obs):   # Pillar 5: STOP 被距离门否决
    subgoal = Subgoal(forward_m=self._step * 2)     # 啥都不近 → 不停，往前拱一下
self._queue = expand_subgoal(subgoal, ...)     # Pillar 1: 展开成微动作队列
return self._queue.pop(0)
```

**所以 VLM 大约"每个子目标调一次"（隔几步），而非每步**——这是分层降频的核心收益。

`_plan()`（[vlm_planner.py:152](vla_nav/policies/vlm_planner.py#L152)）= Pillar 2 候选投影：
1. `_make_candidates()`（[vlm_planner.py:133](vla_nav/policies/vlm_planner.py#L133)）：从 feasible 的 clearance bin 里取"最左/中/最右"做前进候选 + 两个"转头看看"候选。
2. `_annotate()`（[vlm_planner.py:232](vla_nav/policies/vlm_planner.py#L232)）：把候选画成**编号箭头**叠在 RGB 上（set-of-marks）。
3. 配合 `build_planner_prompt` 喂给 VLM，`_parse_choice()`（[vlm_planner.py:189](vla_nav/policies/vlm_planner.py#L189)）解析 `ACTION: <号/STOP>` + `CONFIDENCE`——**先在 ACTION 行找合法编号，找不到才认 STOP**，避免"ACTION: 3 (do not stop)"被误读成 STOP。

距离门：`_stop_allowed()`（[vlm_planner.py:126](vla_nav/policies/vlm_planner.py#L126)）只在中心够近时才放行 STOP；无深度时信任 VLM。`_reactive_block()`（[vlm_planner.py:119](vla_nav/policies/vlm_planner.py#L119)）只用免费的仿真真值深度做急停，避免每微步跑单目深度。

> **读完规划器，整个 v2 架构就通了。** 它是六根支柱的汇合点。

---

### 阶段 ⑦ 训练（Track A：模仿学习 + LoRA）

三步流水线，原理详见 [training/PRINCIPLES.md](training/PRINCIPLES.md)。核心洞见：**仿真器自带几何最短路专家 = 免费数据生成器**。

1. **[collect_expert.py](training/collect_expert.py)**：跑 Habitat 的 `ShortestPathFollower`（有 navmesh+目标的"作弊专家"），逐帧记录 `(RGB, 目标, 专家动作)` 到 `samples.jsonl`。核心循环 [collect_expert.py:90](training/collect_expert.py#L90)：target 测地最近的目标视点 → `follower.get_next_action()` → 存样本。（`# [VERIFY]` 在 [collect_expert.py:98](training/collect_expert.py#L98)：follower 返回 dict 还是 int 待真实校验。）
2. **[build_dataset.py](training/build_dataset.py)**：把 `samples.jsonl` 转成两种 SFT 格式——自家透明 trainer 的 `train_sft.jsonl` + LLaMA-Factory 的 `train_llamafactory.json`。**用的 prompt 就是推理时的 `build_concise_prompt`**（[build_dataset.py:45](training/build_dataset.py#L45)），保证 train/test 一致。`--balance` 下采样平衡动作类别。
3. **[train_lora.py](training/train_lora.py)**：透明 LoRA 微调（教学用）。两个关键：**冻结视觉塔**只在语言决策层加 LoRA（[train_lora.py:100](training/train_lora.py#L100)）；**答案-only loss**——collator（[train_lora.py:38](training/train_lora.py#L38)）把 prompt+图像 token 的 label 全设 -100，只在动作 token 上算 loss。生产可换 LLaMA-Factory（吃同一份 json）。

---

### 阶段 ⑧ 部署 — [deploy/ros2_bridge.py](deploy/ros2_bridge.py)（Pillar 6）

把策略包成 ROS2 节点，**同一份策略代码上实车**。设计是**异步三线程 + 看门狗**：
- 相机回调线程存最新帧；推理线程 ~1Hz 跑 VLM 写动作（[ros2_bridge.py:145](deploy/ros2_bridge.py#L145)）；控制线程 10Hz 发 `cmd_vel`（[ros2_bridge.py:165](deploy/ros2_bridge.py#L165)）。
- **看门狗**（[ros2_bridge.py:175](deploy/ros2_bridge.py#L175)）：VLM 3s 无响应 → 急停。硬速度限幅 + Ctrl-C 急停。
- 体现不变量4：慢策略必须配安全层（低控制频率 + 反应式急停 + 看门狗）。

---

### 阶段 ⑨ 测试 — tests/（当"可执行用法示例"读）

全部 **GPU-free / 无需 Habitat**，可直接 `python tests/xxx.py` 跑。
- **[test_phase0_fixes.py](tests/test_phase0_fixes.py)**（9个）：覆盖 SR=0 的三处修复——解析器不误停、位置卡死检测、提交式逃逸不再摆头。
- **[test_phase2_arch.py](tests/test_phase2_arch.py)**（10个）：用 stub VLM 测 v2 模块——macro 展开、空间记忆、traversability、规划器选择解析与 `act()` 流程。**`_StubVLM`（[test_phase2_arch.py:110](tests/test_phase2_arch.py#L110)）是离线读懂规划器数据流的最佳入口**。

---

## 3. 一次"真实单步"的完整调用链（把全部串起来）

以 **v2 planner + Habitat** 为例，跟踪一步：

```
EpisodeRunner._run_episode (runner.py:90 while 循环)
 └─ _get_action_with_unstuck(obs)                      # runner.py:133 卡死逃逸包一层
     └─ VLMPlannerPolicy.act(obs)                      # vlm_planner.py:91
         ├─ Traversability.region_clearance(obs)       # 感知: 各方向 clearance
         ├─ SpatialMemory.update(obs, clearance)       # 空间记忆: 更新俯视图
         ├─ [若队列非空] return queue.pop(0)            # 低层: 直接吐微动作，不调 VLM
         └─ [队列空] _plan(obs, clearance):            # 高层重规划
             ├─ _make_candidates → _annotate           # 候选投影(编号箭头)
             ├─ build_planner_prompt + map.text_summary
             ├─ QwenVL.generate(images, prompt)        # ← 唯一一次 VLM 推理
             ├─ _parse_choice → Subgoal
             ├─ _stop_allowed? (center_proximity 距离门)
             └─ expand_subgoal → 填满 queue
 └─ memory.add(obs, action)                            # 卡死检测累积
 └─ env.step(action) → obs', done, info                # habitat_env.py:110
 └─ [done] metrics.add(EpisodeResult(...))             # SR/SPL/NE
```

把这条链在脑子里走通，你就完全掌握了这个仓库。

---

## 4. 本次清理说明（这次梳理改了什么）

为去除冗余、让代码与文档一致，本次做了如下改动（均已通过 19 个 GPU-free 测试）：

| 改动 | 文件 | 原因 |
|---|---|---|
| **删除** 所有 `__pycache__/`（11个目录） | 全仓库 | 编译缓存，自动重建，纯冗余 |
| **删除** `configs/objectnav_hm3d.yaml` | configs/ | 文件自身标注 DEPRECATED，仅一段废弃说明，无任何代码引用 |
| **精简** 重复的模型加载/推理代码 | [vlm_policy.py](vla_nav/policies/vlm_policy.py) | 原内联了一份与 `qwen_vl.py` 完全相同的 Qwen 加载+推理；现改为复用共享 `QwenVL` 后端。这本就是 `qwen_vl.py` docstring 声称的设计（"被两个策略共享"），之前 v1 并未真正复用——本次让代码与文档一致 |
| **新增** `.gitignore` | 根目录 | 此前缺失，导致 `__pycache__`/`results`/`data`/权重污染 git |
| **修正** 悬空注释 | [scripts/download_hm3d.sh](scripts/download_hm3d.sh) | 指向已删除的本地 config，改为指向 habitat-lab 包内置配置 |

**未删除（刻意保留）**：
- `vggt_test/`：完全独立的 VGGT 三维重建实验，无任何 `vla_nav` 引用，属另一条研究探索线，非冗余。
- `results/`：历史运行产物（你的实验数据），保守保留（已加入 `.gitignore` 不再污染 git）。
- `Goal.instruction_goal` / `point` / `image`、`thumbnail()`、`use_map_thumbnail` 等当前未调用的代码：是 ARCHITECTURE 明确规划的 VLN/研究**扩展接口**，非死代码。
