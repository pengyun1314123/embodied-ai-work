"""模型线作业：架构探针、ACT 式 chunk 回归、扩散策略、流匹配、离线 RL、成功检测器、奖励塑形。"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn

from core import GEN, Context, err, register, seed_everything
from data_gen import load_dataset

DS_PARAM = {"name": "dataset", "label": "训练数据集", "type": "select",
            "options": ["teleop_a", "sim_b", "teleop_c"], "default": "teleop_a"}


def _mlp(dims, act=nn.ReLU):
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), act()]
    layers.pop()
    return nn.Sequential(*layers)


def _squaredcos(T, s=0.008):
    t = np.arange(T + 1) / T
    a = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return a / a[0]


@register("arch_probe", "模型与训练", "⑦ VLA 架构探针（前向形状/参数量）",
          "实例化一个教学版 VLA（视觉编码器 + projector + 主干 + action expert），跑一次真实前向，逐层报告张量形状与参数量。",
          [{"name": "hidden", "label": "隐藏维度", "type": "number", "default": 128, "min": 32, "max": 512, "step": 32},
           {"name": "chunk", "label": "动作块长度 H", "type": "number", "default": 50, "min": 5, "max": 100, "step": 5}], ["模型", "原理"])
def arch_probe(ctx: Context):
    p = ctx.params
    seed_everything(7)
    h, H = int(p["hidden"]), int(p["chunk"])
    mods = nn.ModuleDict({
        "vision_encoder": _mlp([288, h, h]),
        "projector": _mlp([h, h]),
        "vlm_backbone": nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.0, batch_first=True),
        "action_expert": _mlp([h + 7 + h, h, H * 7]),
    })
    B = 4
    img = torch.randn(B, 288)
    lang = torch.randn(B, 8, h)
    state = torch.randn(B, 7)
    v = mods["vision_encoder"](img)
    proj = mods["projector"](v).unsqueeze(1)
    tokens = torch.cat([proj, lang], 1)
    out = mods["vlm_backbone"](tokens)
    feat = out[:, 0]
    act = mods["action_expert"](torch.cat([feat, state, torch.randn(B, h)], 1))
    shapes = [["图像 patch 展平", list(img.shape)], ["视觉编码输出", list(v.shape)],
              ["projector 输出", list(proj.shape)], ["VLM token 序列", list(tokens.shape)],
              ["主干 hidden", list(out.shape)], ["action expert 输入", list(torch.cat([feat, state, torch.randn(B, h)], 1).shape)],
              ["输出动作块", list(act.shape)]]
    ctx.table("前向张量形状", ["阶段", "shape"], shapes)
    pr = [[k, f"{sum(x.numel() for x in m.parameters()):,}",
           " → ".join(str(tuple(x.shape)) for x in m.parameters())[:90]] for k, m in mods.items()]
    ctx.table("模块参数量", ["模块", "参数数", "权重形状示例"], pr)
    fig, ax = ctx.new_figure("参数量分布")
    names = [x[0] for x in pr]
    vals = [int(x[1].replace(",", "")) for x in pr]
    ax.bar(names, vals, color=["#4cc9f0", "#b79cff", "#5ee6a8", "#ffb454"])
    ax.set_yscale("log"); ax.set_title("教学版 VLA 各模块参数量（log）")
    fig.tight_layout(); ctx.figure("模块参数量", fig)
    ctx.save_json("arch_config.json", {"hidden": h, "chunk": H, "batch": B,
                                       "modules": {k: sum(x.numel() for x in m.parameters()) for k, m in mods.items()}})
    return ctx.result(f"前向成功：输出 [{B}, {H}×7]；总参数 {sum(sum(x.numel() for x in m.parameters()) for m in mods.values()):,}")


@register("train_act", "模型与训练", "⑧ ACT 式动作块回归训练",
          "用 MLP 教学版 ACT 从本体状态回归 H 步动作块，真实训练并保存 checkpoint；对比执行不同步数时的误差（chunk 不是越长越好）。",
          [DS_PARAM,
           {"name": "chunk", "label": "chunk 长度", "type": "number", "default": 25, "min": 5, "max": 80, "step": 5},
           {"name": "epochs", "label": "训练轮数", "type": "number", "default": 150, "min": 20, "max": 500, "step": 10},
           {"name": "lr", "label": "学习率", "type": "number", "default": 1e-3, "min": 1e-5, "max": 1e-2, "step": 1e-4}], ["训练", "BC"])
def train_act(ctx: Context):
    p = ctx.params
    seed_everything(11)
    data, meta = load_dataset(p["dataset"])
    s = torch.tensor(data["states"].reshape(-1, 7), dtype=torch.float32)
    a = torch.tensor(data["actions"].reshape(-1, 7), dtype=torch.float32)
    H = int(p["chunk"])
    # 构造 chunk 目标：未来 H 步的累计动作
    seq = []
    for e in range(meta["episodes"]):
        ae = a[e * meta["steps"]:(e + 1) * meta["steps"]]
        for t in range(len(ae) - H):
            seq.append(ae[t:t + H].reshape(-1).numpy())
    target = torch.tensor(np.array(seq), dtype=torch.float32)
    src = s[:len(target)]
    n = len(src)
    idx = np.random.RandomState(3).permutation(n)
    tr, va = idx[:int(n * .8)], idx[int(n * .8):]
    model = _mlp([7, 128, 128, H * 7])
    opt = torch.optim.AdamW(model.parameters(), lr=float(p["lr"]), weight_decay=1e-4)
    losses = []
    for ep in range(int(p["epochs"])):
        model.train()
        b = torch.from_numpy(np.random.choice(tr, 128, replace=False))
        loss = ((model(src[b]) - target[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        tr_mse = ((model(src[tr]) - target[tr]) ** 2).mean().item()
        va_mse = ((model(src[va]) - target[va]) ** 2).mean().item()
        pred = model(src[va[:64]]).reshape(-1, H, 7)
    ckpt = ctx.dir / "act_toy.pt"
    torch.save({"state_dict": model.state_dict(), "chunk": H, "hidden": 128}, ckpt)
    ctx.files.append({"name": ckpt.name, "label": "ACT 教学版 checkpoint",
                      "url": ctx._url(ckpt.name)})
    rows = []
    for k in [1, 5, 10, 25, H]:
        k = min(k, H)
        e1 = float(((pred[:, :k] - target[va[:64]].reshape(-1, H, 7)[:, :k]) ** 2).mean())
        rows.append([k, f"{e1:.5f}", "执行短，反应快但抖动" if k <= 5 else
                     ("执行长，平滑但反应慢" if k >= 25 else "折中")])
    ctx.table("执行步数对比", ["执行步数 T_a", "MSE", "行为特征"], rows)
    fig, ax = ctx.new_figure("训练损失")
    ax.plot(losses, color="#4cc9f0", lw=1)
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE"); ax.set_title(f"ACT-toy · H={H} · lr={p['lr']}")
    fig.tight_layout(); ctx.figure("ACT 训练曲线", fig)
    ctx.save_json("train_config.json", p)
    return ctx.result(f"训练完成：train MSE={tr_mse:.5f}, val MSE={va_mse:.5f}, 共 {n} 个 chunk 样本")


@register("train_diffusion", "模型与训练", "⑨ Diffusion Policy 教学版训练与 DDIM 采样",
          "训练一个去噪 MLP（squaredcos β schedule + ε 预测），用 DDIM 从噪声采样动作，对比 10/50 步采样的误差。",
          [DS_PARAM,
           {"name": "epochs", "label": "训练轮数", "type": "number", "default": 180, "min": 20, "max": 500, "step": 10},
           {"name": "ddim_steps", "label": "DDIM 推理步数", "type": "number", "default": 10, "min": 2, "max": 50, "step": 1}], ["训练", "扩散"])
def train_diffusion(ctx: Context):
    p = ctx.params
    seed_everything(13)
    data, _ = load_dataset(p["dataset"])
    a = torch.tensor(data["actions"].reshape(-1, 7), dtype=torch.float32)
    s = torch.tensor(data["states"].reshape(-1, 7), dtype=torch.float32)
    T = 100
    ab = torch.tensor(_squaredcos(T), dtype=torch.float32)
    model = _mlp([7 + 16 + 7, 128, 128, 7])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for ep in range(int(p["epochs"])):
        i = torch.randint(0, len(a), (128,))
        t = torch.randint(0, T, (128,))
        eps = torch.randn_like(a[i])
        at = torch.sqrt(ab[t])[:, None] * a[i] + torch.sqrt(1 - ab[t])[:, None] * eps
        te = torch.zeros(128, 16); te[torch.arange(128), t % 16] = 1
        pred = model(torch.cat([at, te, s[i]], 1))
        loss = ((pred - eps) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    model.eval()
    def ddim(steps, cond, gt):
        times = np.linspace(T - 1, 0, steps).astype(int)
        x = torch.randn(1, 7)
        for k, t in enumerate(times):
            te = torch.zeros(1, 16); te[0, t % 16] = 1
            with torch.no_grad():
                eps = model(torch.cat([x, te, cond], 1))
            alpha = ab[t]
            prev = ab[times[k + 1]] if k + 1 < len(times) else torch.tensor(1.0)
            x = torch.sqrt(prev) * ((x - torch.sqrt(1 - alpha) * eps) / torch.sqrt(alpha))
        return x
    cond, gt = s[100:110], a[100:110]
    errs = {}
    for st in [int(p["ddim_steps"]), 50]:
        with torch.no_grad():
            out = torch.cat([ddim(st, c[None], g[None]) for c, g in zip(cond, gt)])
        errs[st] = float(((out - gt) ** 2).mean())
    ctx.table("DDIM 采样对比", ["推理步数", "MSE", "说明"],
              [[k, f"{v:.4f}", "少步快但误差略大" if k < 50 else "多步慢但更准"] for k, v in errs.items()])
    fig, (ax1, ax2) = ctx.subplots(1, 2, (8.2, 3.8))
    ax1.plot(losses, color="#4cc9f0", lw=1); ax1.set_title("ε 预测损失")
    ax2.plot(ab.numpy(), color="#b79cff"); ax2.set_title("squaredcos_cap_v2 ᾱ 调度")
    fig.tight_layout(); ctx.figure("扩散训练与噪声调度", fig)
    return ctx.result(f"训练完成：末轮 loss={losses[-1]:.4f}；DDIM {p['ddim_steps']} 步 MSE={errs[int(p['ddim_steps'])]:.4f}")


@register("train_flow", "模型与训练", "⑩ Flow Matching 教学版训练与 ODE 积分",
          "训练速度场 v_θ（OT 路径 + CFM 损失），对比 Euler / Heun 积分得到的动作误差，并展示流轨迹近直线特性。",
          [DS_PARAM,
           {"name": "epochs", "label": "训练轮数", "type": "number", "default": 180, "min": 20, "max": 500, "step": 10},
           {"name": "steps", "label": "积分步数", "type": "number", "default": 10, "min": 2, "max": 50, "step": 1}], ["训练", "Flow"])
def train_flow(ctx: Context):
    p = ctx.params
    seed_everything(17)
    data, _ = load_dataset(p["dataset"])
    a = torch.tensor(data["actions"].reshape(-1, 7), dtype=torch.float32)
    s = torch.tensor(data["states"].reshape(-1, 7), dtype=torch.float32)
    model = _mlp([7 + 1 + 7, 128, 128, 7])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for ep in range(int(p["epochs"])):
        i = torch.randint(0, len(a), (128,))
        t = torch.rand(128, 1)
        x0 = torch.randn_like(a[i])
        xt = (1 - t) * x0 + t * a[i]
        target = a[i] - x0
        pred = model(torch.cat([xt, t, s[i]], 1))
        loss = ((pred - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    model.eval()
    cond, gt = s[200:208], a[200:208]
    N = int(p["steps"])
    def integrate(mode):
        out = []
        for c, g in zip(cond, gt):
            x = torch.randn(1, 7)
            dt = 1.0 / N
            for k in range(N):
                t = torch.tensor([[k / N]], dtype=torch.float32)
                with torch.no_grad():
                    v1 = model(torch.cat([x, t, c[None]], 1))
                    if mode == "heun":
                        xt = x + dt * v1
                        t2 = torch.tensor([[(k + 1) / N]], dtype=torch.float32)
                        v2 = model(torch.cat([xt, t2, c[None]], 1))
                        x = x + .5 * dt * (v1 + v2)
                    else:
                        x = x + dt * v1
            out.append(x)
        return torch.cat(out)
    rows = []
    for mode in ["euler", "heun"]:
        o = integrate(mode)
        rows.append([mode, N, f"{float(((o-gt)**2).mean()):.4f}"])
    ctx.table("ODE 积分对比", ["方法", "步数", "MSE"], rows)
    fig, (ax1, ax2) = ctx.subplots(1, 2, (8.4, 3.8))
    ax1.plot(losses, color="#4cc9f0", lw=1); ax1.set_title("CFM 损失")
    xs = torch.linspace(0, 1, 20).reshape(-1, 1)
    x0, x1 = torch.randn(1), gt[0, 0].item()
    path = (1 - xs) * x0 + xs * x1
    ax2.plot(xs.numpy(), path.numpy(), color="#b79cff", marker="o", ms=3)
    ax2.set_title("OT 路径：近直线（少步采样可行）"); ax2.set_xlabel("τ")
    fig.tight_layout(); ctx.figure("Flow Matching 训练与路径", fig)
    return ctx.result(f"训练完成：末轮 loss={losses[-1]:.4f}，{N} 步积分，Heun 通常更准")


@register("train_offline_rl", "模型与训练", "⑪ 离线 RL：优势加权行为克隆（AWAC 教学版）",
          "用 4000 条离线转移训练价值网络，按 exp(β·A) 加权模仿优于平均的动作，与朴素 BC 对比策略回报与成功率。",
          [{"name": "beta", "label": "优势温度 β", "type": "number", "default": 3.0, "min": 0.5, "max": 10, "step": 0.5},
           {"name": "epochs", "label": "训练轮数", "type": "number", "default": 120, "min": 20, "max": 400, "step": 10}], ["训练", "RL"])
def train_offline_rl(ctx: Context):
    p = ctx.params
    seed_everything(19)
    with np.load(__import__("core").RAW / "rl_transitions.npz") as z:
        obs, act, rew, nxt, done = [z[k] for k in ("obs", "act", "rew", "next_obs", "done")]
    ob = torch.tensor(obs, dtype=torch.float32)
    ac = torch.tensor(np.asarray(act).reshape(-1, 1), dtype=torch.float32)
    rw = torch.tensor(rew, dtype=torch.float32)
    # 价值网络：从 (s,a) 回归即时奖励 + γ·后续最优回报近似
    gamma = .95
    y = rw + gamma * (1 - torch.tensor(done, dtype=torch.float32)) * rw.mean()
    value = _mlp([3, 64, 64, 1])
    vo = torch.cat([ob, ac], 1)
    vopt = torch.optim.Adam(value.parameters(), lr=1e-3)
    for _ in range(60):
        i = torch.randint(0, len(ob), (256,))
        loss = ((value(vo[i]).squeeze(-1) - y[i]) ** 2).mean()
        vopt.zero_grad(); loss.backward(); vopt.step()
    with torch.no_grad():
        adv = (y - value(vo).squeeze())
    w = torch.exp(torch.clamp(float(p["beta"]) * adv, -10, 10))
    w = (w / w.mean()).numpy()
    def train_policy(weights):
        net = _mlp([2, 64, 64, 1])
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        ww = torch.tensor(weights, dtype=torch.float32)
        for _ in range(int(p["epochs"])):
            i = torch.randint(0, len(ob), (256,))
            loss = ((net(ob[i]).squeeze(-1) - ac[i]) ** 2 * ww[i]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        return net
    plain, weighted = train_policy(np.ones(len(ob))), train_policy(w)
    def evaluate(net):
        x = np.linspace(-1, 1, 400)
        tgt = np.full_like(x, .35)
        with torch.no_grad():
            a = net(torch.tensor(np.stack([x, tgt], 1), dtype=torch.float32)).numpy().ravel()
        nx = np.clip(x + .22 * a, -1.5, 1.5)
        r = -np.abs(tgt - nx) + .6 * (np.abs(tgt - nx) < .08)
        return float(r.mean()), float((np.abs(tgt - nx) < .08).mean())
    rows = []
    for name, net in [("数据集动作(基线)", None), ("朴素 BC", plain), (f"AWAC β={p['beta']}", weighted)]:
        if net is None:
            a = np.clip(1.8 * (.35 - np.linspace(-1, 1, 400)), -1, 1)
            nx = np.clip(np.linspace(-1, 1, 400) + .22 * a, -1.5, 1.5)
            r = -np.abs(.35 - nx) + .6 * (np.abs(.35 - nx) < .08)
            rows.append([name, f"{r.mean():.4f}", f"{(np.abs(.35-nx)<.08).mean():.1%}"])
        else:
            rr, sr = evaluate(net)
            rows.append([name, f"{rr:.4f}", f"{sr:.1%}"])
    ctx.table("离线 RL 策略对比", ["策略", "平均回报", "到达成功率"], rows)
    fig, ax = ctx.new_figure("优势权重分布")
    ax.hist(w, bins=60, color="#b79cff"); ax.set_title("exp(β·A) 权重（只模仿好动作）")
    fig.tight_layout(); ctx.figure("优势加权分布", fig)
    ctx.save_json("rl_config.json", p)
    return ctx.result("离线 RL 完成：AWAC 通过优势加权抑制次优动作")


@register("train_success_detector", "模型与训练", "⑫ 成功检测器训练（稀疏奖励的奖励函数）",
          "在 1200 条标注特征上训练逻辑回归成功检测器，输出准确率/召回率、混淆矩阵与特征权重——HIL-SERL 的 r=log p(e|s) 前置步骤。",
          [{"name": "test_ratio", "label": "测试集比例", "type": "number", "default": 0.25, "min": .1, "max": .5, "step": .05}], ["训练", "奖励"])
def train_success_detector(ctx: Context):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
    p = ctx.params
    seed_everything(23)
    with np.load(__import__("core").RAW / "success_labels.npz") as z:
        X, y, names = z["features"], z["labels"], z["names"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=float(p["test_ratio"]), random_state=3)
    clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    cm = confusion_matrix(yte, pred)
    ctx.table("检测器指标", ["指标", "值"],
              [["准确率", f"{accuracy_score(yte, pred):.3f}"],
               ["精确率", f"{precision_score(yte, pred):.3f}"],
               ["召回率", f"{recall_score(yte, pred):.3f}"],
               ["训练集", len(Xtr)], ["测试集", len(Xte)]])
    ctx.table("特征权重", ["特征", "系数"],
              [[str(n), f"{c:.3f}"] for n, c in zip(names, clf.coef_[0])])
    fig, ax = ctx.new_figure("混淆矩阵", (5.2, 4.0))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["预测失败", "预测成功"]); ax.set_yticklabels(["真实失败", "真实成功"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white")
    ax.set_title("成功检测器混淆矩阵"); fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout(); ctx.figure("混淆矩阵", fig)
    return ctx.result(f"检测器准确率 {accuracy_score(yte, pred):.1%}，可用于稀疏奖励 r=log p(e|s)")


@register("reward_shaping", "模型与训练", "⑬ 奖励塑形：PBRS 保证最优策略不变",
          "在 21 格 1D 到达任务上对比稀疏奖励与势函数塑形 F=γΦ(s')−Φ(s) 的 Q-learning 学习曲线，并验证最终策略一致。",
          [{"name": "episodes", "label": "训练 episode 数", "type": "number", "default": 400, "min": 50, "max": 1000, "step": 50},
           {"name": "potential", "label": "势函数系数", "type": "number", "default": 1.0, "min": 0.1, "max": 3, "step": .1}], ["训练", "RL"])
def reward_shaping(ctx: Context):
    p = ctx.params
    seed_everything(29)
    N, goal, gamma = 21, 20, .95
    acts = [-1, 0, 1]
    rng = np.random.default_rng(5)

    def run(shaped):
        Q = np.zeros((N, 3))
        curve = []
        phi = lambda s: -p["potential"] * abs(goal - s) / N
        alpha = .35
        for ep in range(int(p["episodes"])):
            s = 0
            steps = 0
            while s != goal and steps < 60:
                a = int(rng.choice(3)) if rng.random() < max(.05, .5 * (1 - ep / p["episodes"])) else int(np.argmax(Q[s]))
                ns = int(np.clip(s + acts[a], 0, N - 1))
                r = 1.0 if ns == goal else (-0.02 if shaped else 0.0)
                if shaped:
                    r += gamma * phi(ns) - phi(s)
                Q[s, a] += alpha * (r + gamma * Q[ns].max() - Q[s, a])
                s, steps = ns, steps + 1
            curve.append(steps)
        return Q, curve

    Q_sparse, c_sparse = run(False)
    Q_shaped, c_shaped = run(True)
    ps, pt = np.argmax(Q_sparse, 1), np.argmax(Q_shaped, 1)
    match = int((ps == pt).sum())
    def speed(c):
        w = np.convolve(c, np.ones(25) / 25, mode="valid")
        return int(np.argmax(w < 8)) if np.any(w < 8) else len(w)
    ctx.table("奖励塑形对比", ["方案", "收敛 episode(<8步)", "末20轮平均步数", "目标策略一致格数"],
              [["稀疏奖励", speed(c_sparse), f"{np.mean(c_sparse[-20:]):.1f}", f"{match}/{N}"],
               ["PBRS 塑形", speed(c_shaped), f"{np.mean(c_shaped[-20:]):.1f}", f"{match}/{N}"]])
    fig, ax = ctx.new_figure("学习曲线", (8, 3.8))
    w1 = np.convolve(c_sparse, np.ones(25) / 25, mode="valid")
    w2 = np.convolve(c_shaped, np.ones(25) / 25, mode="valid")
    ax.plot(w1, color="#ffb454", label="稀疏奖励")
    ax.plot(w2, color="#5ee6a8", label="PBRS 塑形")
    ax.set_xlabel("episode"); ax.set_ylabel("到达步数(平滑)"); ax.legend()
    ax.set_title("势函数塑形加速学习且不改变最优策略")
    fig.tight_layout(); ctx.figure("奖励塑形学习曲线", fig)
    return ctx.result(f"PBRS 完成：策略一致 {match}/{N} 格（理论上最优策略不变）")
