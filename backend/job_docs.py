"""24 个作业的本环节说明：关注点 / 核心计算图 / 核心公式 / 原理说明。

以 backend/jobs_*.py 的真实实现为唯一事实源；新增或修改作业时须同步更新本文件。
由 core.Job.schema() 合并进 /api/jobs，前端据此渲染「本环节说明」卡片。
"""
from __future__ import annotations

JOB_DOCS = {
    # ---------------- 数据与标注 ----------------
    "data_overview": {
        "focus": [
            "数据版本与随机种子（v1 / seed=2026）的幂等性：已存在时不覆盖，勾选强制重生成会改变哈希。",
            "三个轨迹数据集 teleop_a（主线真机）、sim_b（仿真平滑）、teleop_c（低质）的 episode 数、步数/集、fps、动作维度 7、相机数 2。",
            "每个 npz 文件的 SHA-256 前 16 位校验哈希，用于数据快照溯源与实验复现。",
            "辅助数据（成功标签、RL 转移、量化校准、失败日志等）的用途对应关系。",
        ],
        "graph": [
            "ensure_sample_data(force)", "校验/生成 data/raw", "读取 episodes.npz 元数据",
            "统计 episodes×steps / fps / 体积", "sha256[:16] 哈希", "数据集清单 + 辅助数据清单",
        ],
        "formulas": [
            {"name": "总帧数", "expr": "N_frames = episodes × steps_per_episode"},
            {"name": "文件指纹", "expr": "hash = SHA256(file_bytes)[:16]"},
            {"name": "体积换算", "expr": "size_KB = bytes / 1024"},
        ],
        "principle": "具身智能的第一道关口是数据可信，而不是模型大小。把样例数据版本化并附哈希，能保证任何一次训练/评测都可回溯到完全确定的输入快照；后续作业读到的都是 data/raw 下这份固定数据，换机后首次启动会按同一 seed 幂等重建。此处生成的是教学规模样例，字段形态按 LeRobot 风格组织（states / actions / timestamps / images / success / episode_ids）。",
    },
    "data_quality_audit": {
        "focus": [
            "时间对齐：Δt 标准差 ×1000 < 10 ms，有效采样率 eff_fps = 1/mean(Δt) 是否接近标称 fps。",
            "动作平滑度：三阶差分 jerk 除以 Δt³，阈值默认 3e5；超阈通常意味着接触抖动或遥操作尖峰。",
            "静止段占比 mean(‖a‖ < ε) 是否 ≥ 50%，以及 states/actions 中是否存在 NaN。",
            "判定规则为四项全过才「通过」；可视化第 0 集的动作范数与 jerk 曲线辅助人工复核。",
        ],
        "graph": [
            "load_dataset", "逐 episode 切片 (q, a, t)", "Δt / jerk / 静止占比 / NaN / 成功率",
            "四项阈值联合判定", "逐集质量报告 + 问题 episode 清单", "第 0 集质量曲线",
        ],
        "formulas": [
            {"name": "采样间隔与抖动", "expr": "Δt_k = t_{k+1} − t_k;  align = std(Δt) × 1000"},
            {"name": "加加速度 jerk", "expr": "jerk_k = (q_{k+3} − 3q_{k+2} + 3q_{k+1} − q_k) / Δt³;  j_max = max‖jerk‖"},
            {"name": "静止占比 / 有效帧率", "expr": "static = mean(‖a_k‖ < ε);  eff_fps = 1 / mean(Δt)"},
            {"name": "通过条件", "expr": "j_max < jerk_thresh ∧ align < 10 ∧ NaN = 0 ∧ static < 0.5"},
        ],
        "principle": "质量审计是清洗前的「体检」，目的是定位坏数据而非直接删改。对位置/关节角做三阶差分会强烈放大高频抖动与传感器尖峰；时间戳抖动则暴露采集端时钟或丢帧问题。把逐集指标量化并与阈值比较，可以把「这条轨迹感觉不太对」变成可复核、可追溯的验收清单，避免把噪声喂给模仿学习策略。",
    },
    "data_clean": {
        "focus": [
            "只裁掉连续 ≥3 帧的静止段，且保留首帧（keep[0]=True），避免短暂停顿被误删。",
            "Savitzky–Golay 平滑窗口须为奇数、多项式阶为 2，窗口过小去噪不足、过大抹平拐点。",
            "尖峰检测用中位数 + MAD 而非均值/标准差，防止离群值自身污染统计估计。",
            "动作由清洗后的状态重新差分得到，保证状态与动作严格一致；产物写入 data/generated/<dataset>_clean.npz。",
        ],
        "graph": [
            "load_dataset", "逐集速度 speed = ‖Δq‖", "裁连续 ≥3 帧静止段",
            "Savitzky–Golay 平滑 (win, 2)", "MAD 3σ 定位尖峰 → 前值替换",
            "重算动作 a_t = Δq_t", "写 *_clean.npz + 前后对比",
        ],
        "formulas": [
            {"name": "逐帧速度", "expr": "speed_t = ‖q_t − q_{t−1}‖;  static = speed_t < ε"},
            {"name": "MAD 稳健离散度", "expr": "MAD = median(|v − median(v)|);  σ̂ = 1.4826 · MAD"},
            {"name": "尖峰判据", "expr": "|v_t − median(v)| > σ · σ̂  ⇒  q_t ← q_{t−1}"},
            {"name": "动作重算", "expr": "a_t = q_{t+1} − q_t"},
        ],
        "principle": "1.4826 是把 MAD 换算到高斯分布标准差尺度的渐近一致性系数，因此「median ± 3×1.4826×MAD」能在存在离群点时仍稳健地识别孤立尖峰。Savitzky–Golay 在局部多项式拟合的同时保留信号趋势，比移动平均更不易钝化接触瞬间的转折。最后从清洗后状态重新差分动作，避免「状态已修、动作仍含噪」的输入-标签错配，这是 BC 类训练中很常见却隐蔽的错误。",
    },
    "data_stats_norm": {
        "focus": [
            "三种归一化模式 min_max / mean_std / quantile 的映射区间与对离群值的敏感性差异。",
            "q01/q99 分位截断能把极端值裁到 [-1,1]，π0.5 等 VLA 推荐使用 quantile 模式。",
            "归一化—反归一化往返误差应接近机器精度，用来验证变换与统计量是否配套。",
            "stats.json 必须随 checkpoint 一起保存，推理端要使用同一组统计量，否则分布偏移。",
        ],
        "graph": [
            "选择 target (action / observation.state)", "展平为 [N, 7]",
            "计算 min/max/mean/std/q01/q99", "按 mode 归一化到 [-1,1] 或零均值单位方差",
            "反归一化", "max|back − x| 往返验证", "保存 stats.json",
        ],
        "formulas": [
            {"name": "min_max", "expr": "x̃ = 2·(x − min) / (max − min) − 1"},
            {"name": "mean_std", "expr": "x̃ = (x − μ) / σ"},
            {"name": "quantile", "expr": "x̃ = 2·clip((x − q01) / (q99 − q01), 0, 1) − 1"},
            {"name": "往返误差", "expr": "e_max = max |f⁻¹(f(x)) − x|"},
        ],
        "principle": "7 维动作各分量量纲与幅值不同，统一尺度可让梯度下降各向更均衡、避免单一维度主导损失；映射到 [-1,1] 也与主流 VLA/扩散策略的动作约定一致。quantile 模式先按 1%/99% 分位截断再做线性映射，避免少数极端遥操作值把整个动态范围拉大。往返验证是成本最低的自检：若 e_max 远大于浮点误差，说明保存/加载的统计量与变换公式不匹配。",
    },
    "data_format_convert": {
        "focus": [
            "LeRobotDataset v3 风格目录：meta/info.json、meta/stats.json、data/chunk-000/*.parquet、videos/camera_{0,1}/。",
            "features 表中每个字段的 dtype、shape 与 fps 描述，以及 episode_index / frame_index / timestamp / task_index 对齐。",
            "parquet 写入失败时自动降级为 CSV，并在结果表中如实记录实际格式。",
            "视频目前是 npz 占位，真实项目需将图像编码为 MP4（av1/h264）；体积比仅作教学对比。",
        ],
        "graph": [
            "load_dataset", "生成 meta/info.json + stats.json",
            "拼装 DataFrame (episode/frame/timestamp/state/action)",
            "写 parquet（失败降级 CSV）", "2 路图像存 npz 占位", "统计目录体积比",
        ],
        "formulas": [
            {"name": "总帧数", "expr": "total_frames = episodes × steps"},
            {"name": "帧索引对齐", "expr": "frame_index(t) = t mod steps;  episode_index = floor(t / steps)"},
            {"name": "体积比", "expr": "ratio = size(v3 目录) / size(原始 episodes.npz)"},
        ],
        "principle": "统一的数据容器让不同来源的数据集能被同一套 DataLoader 读取，元数据与数据分离便于流式加载与按块分片（chunks_size=1000）。stats.json 把归一化统计量固化进数据集本身，使训练脚本无需再回头扫描原始数据。教学版用 npz 占位图像、且不编码真实视频，因此体积比只反映容器结构差异，不能当作真实存储优化结论。",
    },
    "data_mix": {
        "focus": [
            "三种策略的权重来源：uniform 等权、size_075 按规模^0.75、quality 叠加成功率。",
            "uniform 会把小数据集过度采样，导致重复率与过拟合风险上升。",
            "size^0.75 是「按规模」与「等权」之间的折中，避免大数据集淹没小源或反之。",
            "quality 策略用 0.3 + 成功率抑制低质量数据；对比各源实际占比与可用 episode 数。",
        ],
        "graph": [
            "加载 teleop_a / sim_b / teleop_c", "统计规模 N_i 与成功率 s_i",
            "按策略求权重 w_i 并归一化", "多项抽样 picks ~ Cat(w)",
            "统计采样步数 / 占比 / 重复率", "占比柱状图",
        ],
        "formulas": [
            {"name": "uniform", "expr": "w_i = 1"},
            {"name": "size_075（推荐折中）", "expr": "w_i ∝ N_i^0.75"},
            {"name": "quality（规模×质量）", "expr": "w_i ∝ N_i^0.75 · (0.3 + s_i)"},
            {"name": "归一化与抽样", "expr": "w_i ← w_i / Σ_j w_j;  counts ~ Multinomial(T, w)"},
        ],
        "principle": "混合比例直接决定策略见过多少各来源数据，是训练前最容易被忽视的超参。规模指数取 0.75（介于 0 与 1 之间）既不让大数据集完全主导，也不把小源放大到反复过拟合；成功率作为质量先验进一步压低低质遥操作的权重。观察「采样步数 / 可用 episode」就能判断某源是否被过度重复采样。",
    },

    # ---------------- 模型与训练 ----------------
    "arch_probe": {
        "focus": [
            "视觉 patch 展平 288 → vision_encoder → projector 对齐到 hidden 维，与语言 token 拼接成 VLM 序列。",
            "TransformerEncoderLayer 的 token 序列形状，以及取首 token 作为汇聚后的视觉-语言特征。",
            "action_expert 输入为 [feat, 本体状态 7 维, 噪声嵌入 h 维]，输出展平为 H×7 的动作块。",
            "逐模块参数量及其 log 轴分布，识别参数主要集中的模块。",
        ],
        "graph": [
            "img [B,288] → vision_encoder → [B,h]",
            "projector → [B,1,h] ⊕ lang [B,8,h] → [B,9,h]",
            "vlm_backbone (Transformer)", "feat = out[:,0] [B,h]",
            "⊕ state [B,7] ⊕ z [B,h]", "action_expert → act [B, H×7]",
        ],
        "formulas": [
            {"name": "视觉-语言 token 序列", "expr": "tokens = [Proj(E_v(I)); L] ∈ ℝ^{B×(1+8)×h}"},
            {"name": "主干汇聚特征", "expr": "feat = Transformer(tokens)[:, 0] ∈ ℝ^{B×h}"},
            {"name": "动作块输出", "expr": "â = ActionExpert([feat, s, z]) ∈ ℝ^{B×(H·7)}"},
            {"name": "模块参数量", "expr": "Params(k) = Σ_{θ∈module_k} |θ|"},
        ],
        "principle": "VLA 的结构本质是「视觉表征 → 投影对齐到语言 token 空间 → 主干融合 → 动作专家解码」。projector 承担跨模态对齐，使图像特征能与文本指令一起进入主干；取首 token 汇聚 prefix 信息后再与本体状态、扩散/流噪声拼接，由 action expert 一次性输出整段 H 步、每步 7 维的动作块。教学版用 MLP + 单层 Transformer 代替真实 ViT/LLM 权重，以便完整跑通真实前向并统计形状与参数量。",
    },
    "train_act": {
        "focus": [
            "回归目标是从当前状态预测未来 H 步动作展平后的 H×7 向量，而非单步动作。",
            "按 8:2 随机划分训练/验证集，AdamW + MSE 真实训练并保存 act_toy.pt checkpoint。",
            "执行不同步数 T_a（1/5/10/25/H）的验证 MSE 对比，说明 chunk 并非越长越好。",
            "短执行反应快但抖动，长执行平滑但滞后，实际系统常只执行前 k 步再重规划。",
        ],
        "graph": [
            "states [N,7] / actions [N,7]", "构造 chunk 目标 y_t = a_{t:t+H}",
            "8:2 划分 train/val", "MLP(7→128→128→H×7) + AdamW/MSE",
            "训练曲线 + val MSE", "截断 T_a 误差对比 + 保存 checkpoint",
        ],
        "formulas": [
            {"name": "chunk 目标", "expr": "y_t = [a_t, a_{t+1}, …, a_{t+H−1}] ∈ ℝ^{7H}"},
            {"name": "回归损失", "expr": "L_MSE = (1/B) ‖f_θ(s_t) − y_t‖²"},
            {"name": "执行 T_a 步误差", "expr": "e(T_a) = MSE(â_{t:t+T_a}, a_{t:t+T_a})"},
        ],
        "principle": "ACT（Action Chunking with Transformers）用一次前向预测一整段动作块，把高频逐帧决策变成低频块规划，从而缓解累积误差与策略抖动，配合 temporal ensembling 进一步平滑。但预测越远，不确定性与闭环滞后越大，所以实际执行采用「滚动时域」：生成 H 步只执行前 T_a 步就重新观测、重新预测。本作业用 MLP 教学版 ACT 复现这一核心权衡，并输出可加载的 checkpoint。",
    },
    "train_diffusion": {
        "focus": [
            "squaredcos_cap_v2 的 ᾱ 调度（T=100），决定加噪曲线与信噪比衰减。",
            "训练目标为预测注入的高斯噪声 ε，时间步用 16 维 one-hot（t mod 16）编码并拼接本体状态。",
            "DDIM 从 x_T ~ N(0,I) 确定性迭代到 x_0，步数越少越快但离散化误差略大。",
            "对比自定义步数（默认 10）与 50 步采样在相同条件下的 MSE。",
        ],
        "graph": [
            "a_0, ε ~ N(0,I)", "a_t = √ᾱ_t·a_0 + √(1−ᾱ_t)·ε",
            "ε_θ(a_t, t, s) → L = ‖ε_θ − ε‖²",
            "推理：x_T ~ N(0,I) → DDIM 迭代", "10 步 vs 50 步 MSE 对比",
        ],
        "formulas": [
            {"name": "squaredcos ᾱ 调度", "expr": "ᾱ_t = cos²( ((t/T + s)/(1+s)) · π/2 ) / ᾱ_0,  s = 0.008"},
            {"name": "前向加噪", "expr": "a_t = √ᾱ_t · a_0 + √(1 − ᾱ_t) · ε,  ε ~ N(0, I)"},
            {"name": "噪声预测损失", "expr": "L = E‖ε_θ(a_t, t, s) − ε‖²"},
            {"name": "DDIM 确定性步 (η=0)", "expr": "x̂_0 = (x_t − √(1−ᾱ_t)·ε_θ)/√ᾱ_t;  x_{t'} = √ᾱ_{t'}·x̂_0"},
        ],
        "principle": "扩散策略把「生成动作」建模为逐步去噪，能表达同一状态下的多模态动作分布（而不像 MSE 回归那样塌缩到条件均值）。训练时随机采样时间步 t 并回归噪声 ε，推理时从纯噪声反向迭代。DDIM 允许跳过大部分时间步做确定性采样，把推理步数从 50 压到 10 以满足机器人控制频率，代价是单步跨度变大带来的误差——这正是表中要观察的速度/精度权衡。",
    },
    "train_flow": {
        "focus": [
            "OT（最优传输）直线插值路径 x_t = (1−t)x_0 + t·a，速度场目标恒为 a − x_0。",
            "CFM（条件流匹配）损失直接回归速度场 v_θ，无需扩散的噪声调度与 ᾱ 表。",
            "Euler 一阶与 Heun 二阶（预测-校正）ODE 积分的 MSE 对比。",
            "OT 路径近直线，曲率小，因此少步积分即可获得可用动作。",
        ],
        "graph": [
            "x_0 ~ N(0,I), t ~ U(0,1), a", "x_t = (1−t)·x_0 + t·a",
            "v_θ(x_t, t, s) → L = ‖v_θ − (a−x_0)‖²",
            "推理：x_0 → ODE 积分 N 步", "Euler vs Heun MSE + OT 路径图",
        ],
        "formulas": [
            {"name": "OT 插值与速度", "expr": "x_t = (1 − t) x_0 + t a_1;  u_t = dx_t/dt = a_1 − x_0"},
            {"name": "CFM 损失", "expr": "L_CFM = E_t ‖v_θ(x_t, t, s) − u_t‖²"},
            {"name": "Euler (一阶)", "expr": "x_{t+dt} = x_t + dt · v_θ(x_t, t)"},
            {"name": "Heun (二阶)", "expr": "x̃ = x_t + dt·v_1;  x_{t+dt} = x_t + (dt/2)(v_1 + v_θ(x̃, t+dt))"},
        ],
        "principle": "流匹配直接学习把噪声「搬运」到数据分布的速度场，训练目标比扩散的噪声预测更简洁。选用 OT 直线路径时，每条样本轨迹近似直线，ODE 曲率小，因而 10 步左右也能稳定积分出动作，适合高频控制。Heun 用第二步校正降低一阶截断误差，但每步需多一次网络前向，表中 MSE 对比体现了精度与算力的取舍。",
    },
    "train_offline_rl": {
        "focus": [
            "基于 4000 条离线转移 (obs, act, rew, next_obs, done)，不能在线试错。",
            "价值网络从 (s,a) 回归即时奖励 + 后续回报近似，优势 A = y − V(s,a)。",
            "权重 w ∝ exp(β·A) 并做均值归一，β 越大越集中于高优势动作。",
            "对比「数据集动作基线 / 朴素 BC / AWAC」的平均回报与到达成功率，看优势加权的作用。",
        ],
        "graph": [
            "rl_transitions.npz", "构造目标 y = r + γ(1−d)r̄",
            "V_φ(s,a) 拟合 y → A = y − V_φ", "w = exp(clip(βA)) / mean",
            "加权 BC 训练 π_θ", "三策略回报/成功率对比 + 权重直方图",
        ],
        "formulas": [
            {"name": "价值目标", "expr": "y = r + γ (1 − d) · r̄  (r̄ = 数据集平均奖励, γ = 0.95)"},
            {"name": "优势与权重", "expr": "A(s,a) = y − V_φ(s,a);  w = exp(clip(βA, −10, 10));  w ← w / mean(w)"},
            {"name": "优势加权 BC", "expr": "L_π = E[ w(s,a) · ‖π_θ(s) − a‖² ]"},
        ],
        "principle": "离线 RL 的核心难题是「无法从坏动作里试错纠错」。AWAC 把问题转化为加权模仿：先用价值网络估计每条样本动作相对平均水平的优势 A，再用 exp(β·A) 放大好动作的权重、压低次优动作，从而只从数据中的优秀片段学习。β 是温度：太小接近朴素 BC，太大则有效样本骤减、易过拟合。需注意教学版的价值目标用 r̄ 近似后续回报，并非完整的 Bellman/Q 回溯。",
    },
    "train_success_detector": {
        "focus": [
            "在 1200 条标注特征上训练逻辑回归，输出准确率、精确率、召回率与混淆矩阵。",
            "测试集比例可调，固定 random_state=3 保证划分可复现。",
            "特征系数表能直接看出哪些观测量区分「成功/失败」，便于排查数据泄漏。",
            "这是 HIL-SERL 等稀疏奖励方法的前置步骤：把终局标签转成 r(s) = log p(e|s)。",
        ],
        "graph": [
            "success_labels.npz (features, labels, names)",
            "train_test_split", "LogisticRegression.fit",
            "predict → 准确率/精确率/召回率", "混淆矩阵 + 特征权重",
        ],
        "formulas": [
            {"name": "成功概率", "expr": "p(e|s) = σ(wᵀ s + b) = 1 / (1 + e^{−(wᵀ s + b)})"},
            {"name": "对数似然损失", "expr": "L = −[ y log p + (1 − y) log(1 − p) ]"},
            {"name": "稀疏奖励转换", "expr": "r(s) = log p(e|s)  (HIL-SERL)"},
        ],
        "principle": "真机任务往往只有「最终成功/失败」这样的稀疏标签，RL 很难从零星奖励中学习。训练一个成功检测器，把状态映射到成功概率，其 log 概率就能提供密集且语义明确的奖励信号。选用线性逻辑回归而非黑箱大模型，一是样本量小、二是系数可直接解释，方便确认检测器依赖的是物理上合理的特征而不是采集伪影；混淆矩阵则用来检查假阳性/假阴性风险。",
    },
    "reward_shaping": {
        "focus": [
            "21 格 1D 到达任务（goal=20, γ=0.95），对比稀疏奖励与势函数塑形的 Q-learning 曲线。",
            "势函数 Φ(s) = −k·|goal−s|/N 随距离目标越近越接近 0，提供密集梯度。",
            "用 25 轮滑动平均统计「收敛到 <8 步」所需的 episode 数与末 20 轮平均步数。",
            "验证目标策略一致格数 match/21：加速学习的同时不应改变最优策略。",
        ],
        "graph": [
            "初始化 Q(s,a)", "ε-greedy 交互", "r′ = r_env + γΦ(s′) − Φ(s)",
            "Q(s,a) ← Q + α(r′ + γ·max Q(s′) − Q)",
            "稀疏 vs 塑形学习曲线", "argmax Q 策略一致性检查",
        ],
        "formulas": [
            {"name": "PBRS 势函数差分", "expr": "F(s, s′) = γ Φ(s′) − Φ(s);  r′ = r + F"},
            {"name": "距离势函数", "expr": "Φ(s) = −k · |s_goal − s| / N  (k = potential)"},
            {"name": "Q-learning 更新", "expr": "Q(s,a) ← Q(s,a) + α [ r′ + γ max_{a′} Q(s′,a′) − Q(s,a) ]"},
        ],
        "principle": "Ng 等的 PBRS（势函数奖励塑形）定理证明：只要塑形项写成 F = γΦ(s′) − Φ(s) 的势函数差分形式，任意策略的回报只差一个与策略无关的常数 Φ(s_0)，因此最优策略严格不变。这允许我们加入距离势函数给出密集引导、大幅加速稀疏奖励下的探索，同时保留原任务的最优解。表中「策略一致 21/21 格」正是对该定理的实验验证。",
    },

    # ---------------- 推理与部署 ----------------
    "inference_trace": {
        "focus": [
            "逐步记录张量形状、dtype 与本机 perf_counter 实测耗时，定位推理瓶颈。",
            "图像 uint8→[-1,1]、本体状态标准化、语言 tokenize（mock）与 prefix 前向（KV cache 复用）。",
            "Flow 去噪步数 × chunk 长度决定动作块生成开销；动作头再做反归一化。",
            "下发前做 NaN/Inf 检查与 ±0.05 增量裁剪，最后入队（maxsize=64）。",
        ],
        "graph": [
            "图像/语言/本体状态", "预处理与归一化", "视觉+语言 prefix 前向 (KV cache)",
            "采样噪声 [H,7]", "Flow 去噪 × steps", "动作头 + 反归一化",
            "有限值检查 + ±0.05 裁剪", "动作队列",
        ],
        "formulas": [
            {"name": "图像与状态归一化", "expr": "x_img = img / 127.5 − 1;  s̃ = (s − mean(s)) / (std(s) + 1e−6)"},
            {"name": "Flow 去噪迭代", "expr": "a_{k+1} = a_k + (1/S) · v_θ(a_k, k/S, c),  S = steps"},
            {"name": "安全后处理", "expr": "a_safe = clip(nan_to_num(a), −0.05, 0.05)"},
        ],
        "principle": "端到端推理延迟直接决定闭环控制频率的上限，光看总耗时无法优化——必须把流水线拆成可计时的阶段，找出真正的大头（真实 VLA 通常是去噪步数或主干，而非预处理）。prefix 前向只算一次并缓存 KV，避免每个去噪步重复编码视觉-语言条件；动作入队前的有限值检查与增量裁剪是防止异常指令直达电机的最后一道关卡。教学版为小模型，绝对耗时不代表真实 VLA，重点是剖析方法。",
    },
    "temporal_ensemble": {
        "focus": [
            "多个重叠动作块会对同一绝对时刻给出多条预测，需要按时间对齐后融合。",
            "指数权重 w_k = exp(−m·k)：越新的块权重越大，m 控制平滑与滞后的权衡。",
            "对每一时刻除以覆盖权重之和做归一化，避免块首尾权重和不等引入偏差。",
            "与「仅取最新预测」对比 RMSE，观察块边界跳变是否被抑制。",
        ],
        "graph": [
            "真值 sin(4πt)·0.5", "8 个交错 chunk 预测 (stride=⌊H/2⌋, 加噪 σ)",
            "按绝对时刻对齐同刻多预测", "指数加权 w_k = exp(−m·k) 并归一化",
            "与仅最新预测比 RMSE", "轨迹对比图",
        ],
        "formulas": [
            {"name": "指数衰减权重", "expr": "w_k = exp(−m · k),  k = 0,1,…,7"},
            {"name": "时序集成", "expr": "â(t) = Σ_{k: t∈C_k} w_k â_k(t) / Σ_{k: t∈C_k} w_k"},
            {"name": "误差度量", "expr": "RMSE = √( mean( (â − a_gt)² ) )"},
        ],
        "principle": "chunk 策略每次生成 H 步动作，但相邻两次预测高度重叠；直接切换块会在边界产生跳变和抖动。Temporal Ensembling 把同一时刻的多个独立预测做加权平均，随机噪声在平均中相互抵消，轨迹更平滑；指数衰减保证最新观测仍占主导，不至于响应迟钝。它与 ACT、Diffusion Policy 等 chunk 模型配套使用，是把「块预测」落地到高频控制的关键技巧。",
    },
    "deploy_dual_loop": {
        "focus": [
            "低频推理（默认 8Hz）整块生成 H 步动作入队，高频控制（默认 50Hz）逐拍出队下发。",
            "队列上限 64；平均队列水位反映生产速率与消费速率是否匹配。",
            "队列空 >0.35s 触发看门狗，进入受控保持而非失控；每步增量钳制 ±0.05。",
            "输出队列水位、指令轨迹与安全事件表，观察推理波动对闭环的影响。",
        ],
        "graph": [
            "每 1/f_infer 秒：生成 H 步动作入队 (maxsize=64)",
            "每 1/f_ctrl 秒：出队一步",
            "队列空 → 保持上一指令 + 看门狗计时",
            "增量钳制 ±0.05", "下发指令 + 队列水位/安全事件",
        ],
        "formulas": [
            {"name": "双频节拍", "expr": "Δt_infer = 1 / f_infer;  Δt_ctrl = 1 / f_ctrl"},
            {"name": "增量钳制", "expr": "a_cmd = a_prev + clip(a_q − a_prev, −δ, δ),  δ = 0.05"},
            {"name": "看门狗", "expr": "stale += Δt_ctrl (队列空);  stale > 0.35s ⇒ 受控保持"},
            {"name": "稳态队列水位", "expr": "E[L] ≈ min(64, H · f_infer / f_ctrl)"},
        ],
        "principle": "VLA 推理慢（数 Hz）而机器人底层控制要求高频率（50–1000 Hz），动作块队列把两者解耦：推理侧按自己的节奏生产，控制侧按固定周期平滑消费。稳态水位约等于 H·f_infer/f_ctrl，持续见底说明生产跟不上、指令会断续。增量钳制限制指令突变幅度，看门狗在推理超时或掉帧时强制保持上一安全值，两者共同构成闭环的时序安全网。",
    },
    "safety_inject": {
        "focus": [
            "四类注入故障：nan（非有限值）、out_of_range（越界 4.2）、stale（动作过期）、none（对照）。",
            "有限值检查：NaN/Inf 直接拒绝并保持上一安全值，不让非法数值进入控制链路。",
            "范围钳制到 [-1,1]，再做每步增量/速率钳制 ±max_delta（默认 0.08）。",
            "逐帧判定表标明每帧被哪条规则干预，验证各护栏确实生效。",
        ],
        "graph": [
            "原始指令流 (含故障)", "isfinite 检查 → 拒绝 NaN",
            "范围钳制 [-1,1]", "增量钳制 ±max_delta",
            "过期/看门狗检查", "安全指令 + 逐帧判定表",
        ],
        "formulas": [
            {"name": "范围钳制", "expr": "a₁ = clip(a_raw, −1, 1)"},
            {"name": "增量(速率)钳制", "expr": "a_safe = a_prev + clip(a₁ − a_prev, −δ, δ),  δ = max_delta"},
            {"name": "异常回退", "expr": "¬isfinite(a_raw) ∨ stale  ⇒  a_safe = a_prev"},
        ],
        "principle": "安全层必须是独立于模型的一层确定性护栏，不能假设神经网络输出永远合法——一次 NaN 或一个越界值就可能让真实机械臂失控。这里把「有限值 → 幅值 → 变化率 → 时效」四级规则串联，并用可复现的故障注入逐帧验证每条规则都实际触发，而不是只靠看曲线「感觉没问题」。这是真机部署前必须做的单元测试。",
    },
    "quantization_bench": {
        "focus": [
            "用 quant_calib.npz 中的真实校准数据与权重做对称均匀量化（FP32 / INT8 / INT4）。",
            "scale = max|W| / (2^{b−1}−1)，比较权重体积、平均绝对误差与实测 matmul 延迟。",
            "复现「量化不一定更快」：在 CPU 上反量化与算子开销可能抵消低比特收益，延迟必须实测。",
            "selective 开启后敏感层保留 INT8（混合精度），在误差与体积之间折中。",
        ],
        "graph": [
            "quant_calib.npz (calib, W)", "对称量化 scale = max|W|/qmax",
            "q = clip(round(W/scale), −qmax, qmax)", "Ŵ = q·scale",
            "体积 / MAE / 实测 matmul 延迟", "可选混合精度对比 + 误差柱状图",
        ],
        "formulas": [
            {"name": "量化步长与整数", "expr": "qmax = 2^{b−1} − 1;  s = max|W| / qmax;  q = clip(round(W/s), −qmax, qmax)"},
            {"name": "反量化", "expr": "Ŵ = q · s"},
            {"name": "平均绝对误差", "expr": "MAE = mean(|Ŵ − W|)"},
            {"name": "权重体积", "expr": "Bytes = |W| · (b / 8)"},
        ],
        "principle": "量化用更低位宽表示权重，直接减少显存占用与内存带宽，是端侧部署 VLA 的关键手段。但「体积小」不等于「算得快」：若硬件缺少原生低比特矩阵乘或算子未融合，反量化开销会让 INT8/INT4 实测延迟反而不优于 FP32，因此必须以本机实测为准。混合精度把敏感层保留更高位宽，是用少量体积换取精度损失的常见折中。",
    },

    # ---------------- 仿真与评测 ----------------
    "domain_randomization": {
        "focus": [
            "先用名义模型（m=1, fr=0.35）的 P 控制生成开环参考动作序列 u[t]，再迁移到随机化环境。",
            "五组消融：名义参数、仅质量扰动、仅摩擦扰动、仅延迟扰动、全部随机化。",
            "动力学 v ← v + Δt(u_{t−d}/m − fr·v)，动作延迟 d 从缓冲区取 d 步前的指令。",
            "成功率判据 |x_T − 1.0| < 0.06；对比各组终点分布，识别最致命的干扰源。",
        ],
        "graph": [
            "名义模型 P 控制 → 开环 u[0..T)", "随机化 (m, fr, d) 采样",
            "延迟缓冲 buf[d] + 1D 动力学 rollout", "终点 x_T 分布与成功率",
            "分组消融柱状图",
        ],
        "formulas": [
            {"name": "名义 P 控制", "expr": "u_t = clip(1.4(target − x_t) − 1.1 v_t, −2, 2)"},
            {"name": "带延迟动力学", "expr": "v_{t+1} = v_t + Δt ( u_{t−d} / m − fr · v_t );  x_{t+1} = x_t + Δt v_t"},
            {"name": "迁移成功率", "expr": "SR = mean( |x_T − target| < 0.06 ),  target = 1.0"},
        ],
        "principle": "Sim2Real 的差距来自质量、摩擦、执行延迟等物理参数在仿真与真机间不一致。域随机化在训练或测试时覆盖这些参数的分布，迫使策略不依赖某个精确名义模型。分组消融很有价值：延迟通常破坏闭环相位、导致开环序列在最不该动的时刻发力，因而比质量/摩擦扰动更致命，这直接指导真机改造应优先压缩通信与推理延迟。",
    },
    "system_id": {
        "focus": [
            "真值 m=1.35、fr=0.28、延迟 d=3；用随机阶跃输入 u ∈ {−1,0,1} 产生带噪速度观测 y。",
            "先用加速度与输入的互相关峰值定位纯滞后 d̂，再对线性化方程做最小二乘。",
            "最小二乘同时解出 1/m 与 fr，并报告相对误差与残差 RMS。",
            "调节观测噪声 σ 可观察估计精度如何退化。",
        ],
        "graph": [
            "u ~ {-1,0,1} + 真值(m,fr,d)", "仿真 v 并加噪得 y",
            "accel = diff(y)", "互相关 argmax_d |corr(accel, u_d)| → d̂",
            "延迟对齐 u_d，最小二乘 A·coef = accel",
            "m̂ = 1/coef₀, fr̂ = coef₁ + 残差",
        ],
        "formulas": [
            {"name": "真实系统", "expr": "v_t = v_{t−1} + Δt ( u_{t−d} / m − fr · v_{t−1} );  y_t = v_t + ε_t"},
            {"name": "延迟互相关", "expr": "d̂ = argmax_d | corr(Δy_t, u_{t−d}) |,  d ∈ [0, 8]"},
            {"name": "最小二乘回归", "expr": "Δy ≈ (1/m) · u_{t−d̂} − fr · y  ⇒  [coef₀, coef₁] = argmin ‖A·coef − Δy‖²"},
            {"name": "参数还原", "expr": "m̂ = 1 / coef₀;  fr̂ = coef₁"},
        ],
        "principle": "把仿真器参数对准真机是 Sim2Real 的前提。未知纯滞后会让直接最小二乘错位、拟合失真，所以先用互相关找出加速度与哪个延迟的输入最相关，定出 d̂；随后把线性化动力学整理成关于 (1/m, fr) 的线性回归，一次解出质量与摩擦。噪声越大，互相关峰越不显著、残差 RMS 越高，这解释了为什么真机辨识需要足够长度的激励与多次平均。",
    },
    "eval_protocol": {
        "focus": [
            "n 次伯努利 rollout 的成功率点估计 p̂ = k/n，以及 Wilson 95% 置信区间。",
            "小样本（如 n=20）区间很宽，绝不能把 20/20 报成「100% 成功」。",
            "ABAB 交错测试 vs 分组 AAAABBBB 在时间漂移（p_early / p_late）下的估计偏倚。",
            "按感知/抓取/选错物体/时序/恢复/硬件/超时对失败样本做分类统计。",
        ],
        "graph": [
            "设置 real_rate 与漂移 drift", "生成 ABAB 交错 / 分组两组 rollout",
            "成功计数 k → Wilson 95% CI", "置信区间误差棒对比",
            "失败原因多项分布抽样 → 失败分类表",
        ],
        "formulas": [
            {"name": "点估计", "expr": "p̂ = k / n"},
            {"name": "Wilson 置信区间", "expr": "c = (p̂ + z²/2n) / (1 + z²/n),  h = z√(p̂(1−p̂)/n + z²/4n²) / (1 + z²/n)"},
            {"name": "区间与 z", "expr": "CI = [c − h, c + h],  z = 1.96 (95%)"},
        ],
        "principle": "真机 rollout 昂贵，样本量通常只有几十次，点估计极不稳定；Wilson 区间在 p 接近 0/1 或 n 很小时仍保持良好覆盖率，比正态近似更可靠。若实验期间存在时间漂移（夹爪磨损、光照变化、电池电压下降），分组测试会把「方案顺序」与「时间趋势」混杂，而 ABAB 交错能让两种方案均匀覆盖早晚期，抵消漂移偏倚。",
    },
    "benchmark_compare": {
        "focus": [
            "4 个 benchmark 的难度梯度：LIBERO / LIBERO-Plus / RoboCasa365 / RoboTwin-Hard。",
            "从 4 个策略（ACT / Diffusion Policy / OpenVLA / pi0）的论文典型基准成功率出发做 seeded 抽样。",
            "每个 benchmark 做 k ~ Binomial(n, p) 抽样并计算 Wilson 95% CI，注意区间宽度。",
            "区分「已饱和」（LIBERO ~97%，难以区分强策略）与「未饱和」基准；此为统计复现，不运行真实仿真器。",
        ],
        "graph": [
            "选择策略 → 读取 4 个基准典型成功率 p_b",
            "每任务 k ~ Binomial(n, p_b)", "Wilson 95% CI",
            "成功率柱状图 + 误差棒", "饱和度对比结论",
        ],
        "formulas": [
            {"name": "成功数抽样", "expr": "k ~ Binomial(n, p_b),  n = episodes"},
            {"name": "点估计与区间", "expr": "p̂ = k / n;  CI = Wilson(k, n)"},
            {"name": "难度判据", "expr": "有效区分需 p̂ 远离 1（未饱和）且两策略 CI 不重叠"},
        ],
        "principle": "选 benchmark 的核心是「区分度」：LIBERO 上强策略已接近 100%（饱和），分数无法说明谁更好；更难、含干扰与长程任务的 benchmark 才能拉开差距。带置信区间的对比避免把抽样波动误读成性能提升。需要如实说明：本作业以论文典型成功率为参数做真实二项抽样与统计计算，用于演示评测协议与饱和度概念，并非运行真实仿真环境。",
    },

    # ---------------- 工程闭环 ----------------
    "experiment_manifest": {
        "focus": [
            "把参数、依赖版本、数据哈希、git commit 与配置哈希固化成一次实验的 manifest.json。",
            "配置哈希由排序后的参数 JSON 取 SHA-256 前 16 位，参数等价时哈希一致。",
            "记录 Python/平台、flask/numpy/torch/pandas 版本及 data_version / data_seed。",
            "实验备注 note 写入 manifest，便于事后检索与回滚。",
        ],
        "graph": [
            "ctx.params（排序序列化）", "SHA-256 → config_hash",
            "采集 git HEAD / Python / 依赖版本",
            "读取 .generated.json 数据版本与文件哈希",
            "汇总 manifest.json + 复现信息表",
        ],
        "formulas": [
            {"name": "配置哈希", "expr": "config_hash = SHA256( json.dumps(params, sort_keys=True) )[:16]"},
            {"name": "数据文件指纹", "expr": "data_hash_f = SHA256(file_f)[:16]"},
            {"name": "复现要素", "expr": "Reproducible ⇔ (代码 commit, 数据 hashes, 超参 params, 环境 versions) 全部固定"},
        ],
        "principle": "「我上次 87% 是怎么跑出来的」是具身智能实验中最常见也最昂贵的问题。可复现性需要同时锁定代码、数据、超参与运行环境四要素，任一要素变化都可能改变结果；对参数按键排序后再哈希，保证语义等价的配置得到同一指纹，而任何改动都会让哈希变化，从而在结果对不上时能快速定位是哪一项变了。manifest 与每次运行的 params.json / run.log 一起，构成可审计的实验档案。",
    },
    "failure_analysis": {
        "focus": [
            "读取 data/raw/failure_log.json，按原因（cause）与任务（task）分别统计失败数。",
            "计算各原因占比与累计占比，绘制 Pareto 柱状图 + 累计曲线并标出 80% 线。",
            "统计自动恢复数与恢复率，评估系统失败后的自恢复能力。",
            "top 参数控制显示前 N 类，定位贡献最大的首要失败类以指导下一轮迭代。",
        ],
        "graph": [
            "failure_log.json", "Counter(cause) / Counter(task) / recovered",
            "按频次降序 → 占比与累计占比", "Pareto 柱 + 累计曲线(80% 线)",
            "首要失败类结论",
        ],
        "formulas": [
            {"name": "原因占比", "expr": "p_c = count(c) / N_fail"},
            {"name": "累计占比", "expr": "C_i = Σ_{j≤i} count_j / N_fail"},
            {"name": "恢复率", "expr": "recovery_rate = count(recovered = True) / N_fail"},
            {"name": "Pareto 优先集", "expr": "选取使 C_i ≥ 0.8 的最小前 i 类优先修复"},
        ],
        "principle": "真机调试资源有限，不能平均用力。Pareto 分析基于二八原则：少数几类原因通常贡献了大部分失败，先解决累计占比达 80% 的那几类，成功率提升最快。按任务维度交叉统计还能发现某类失败是否集中在特定任务（如只在双臂协同或精细插入时出现），把「提升整体成功率」拆成可执行的下一轮迭代清单；恢复率则单独衡量安全兜底与重试策略是否有效。",
    },
}
