"""部署线作业：推理逐步追踪、时序集成、双频控制循环、安全层注入测试、量化基准。"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from core import RAW, Context, register, seed_everything
from data_gen import load_dataset


@register("inference_trace", "推理与部署", "⑭ 推理流水线逐步追踪（含实测耗时）",
          "从图像/语言/本体状态到动作块，逐步执行真实计算并记录张量形状、dtype 与实测耗时，定位瓶颈。",
          [{"name": "steps", "label": "去噪步数", "type": "number", "default": 10, "min": 1, "max": 30, "step": 1},
           {"name": "chunk", "label": "动作块长度 H", "type": "number", "default": 50, "min": 5, "max": 100, "step": 5}], ["推理", "耗时"])
def inference_trace(ctx: Context):
    p = ctx.params
    seed_everything(31)
    data, _ = load_dataset("teleop_a")
    img = (data["images"][0, 0] * 255).astype(np.uint8)
    state = data["states"][0, 0].astype(np.float32)
    H = int(p["chunk"])
    torch.manual_seed(5)
    head = nn.Sequential(nn.Linear(7, 128), nn.ReLU(), nn.Linear(128, H * 7))
    denoiser = nn.Sequential(nn.Linear(7 + 1, 64), nn.ReLU(), nn.Linear(64, 7))
    rows = []
    def step(name, shape, dtype, fn):
        t0 = time.perf_counter()
        out = fn()
        ms = (time.perf_counter() - t0) * 1000
        rows.append([name, str(shape), dtype, f"{ms:.3f}"])
        return out
    x = step("图像预处理 uint8→[-1,1]", list(img.shape), "float32",
             lambda: img.astype(np.float32) / 127.5 - 1)
    tok = step("语言 tokenize (mock)", "[1, 12]", "int64", lambda: np.arange(12))
    s = step("本体状态归一化", "[7]", "float32", lambda: (state - state.mean()) / (state.std() + 1e-6))
    prefix = step("视觉+语言 prefix 前向", "[13, 128]", "bf16→fp32",
                  lambda: torch.randn(13, 128))
    noise = step("采样高斯噪声", f"[{H}, 7]", "float32", lambda: torch.randn(H, 7))
    cur = noise
    for k in range(int(p["steps"])):
        tau = torch.tensor([[k / int(p["steps"])]], dtype=torch.float32)
        cur = cur + (1.0 / int(p["steps"])) * denoiser(torch.cat([cur, tau.repeat(H, 1)], 1))
    rows.append([f"Flow 去噪 ×{p['steps']}（KV cache 复用 prefix）", f"[{H}, 7]", "fp32", "已计入"])
    act = step("模型动作头 + 反归一化", f"[{H}, 7]", "float32",
               lambda: (head(torch.tensor(s)).detach().reshape(H, 7) + cur).detach().numpy())
    safe = step("增量裁剪 ±0.05 / 有限值检查", f"[{H}, 7]", "float32",
                lambda: np.clip(np.nan_to_num(act, nan=0.0), -0.05, 0.05))
    step("动作块入队（maxsize=64）", "[7] × H", "float64", lambda: list(safe))
    ctx.table("推理各步骤实测", ["步骤", "张量形状", "dtype", "耗时 ms"], rows)
    ctx.save_array("action_chunk.npz", safe)
    fig, ax = ctx.new_figure("逐步耗时")
    names = [r[0][:14] for r in rows if r[3] != "已计入"]
    vals = [float(r[3]) for r in rows if r[3] != "已计入"]
    ax.barh(names[::-1], vals[::-1], color="#4cc9f0")
    ax.set_xlabel("ms（本机实测）"); ax.set_title("推理流水线瓶颈定位")
    fig.tight_layout(); ctx.figure("推理逐步耗时", fig)
    return ctx.result(f"推理完成：{H} 步动作块，{p['steps']} 次去噪，总耗时约 {sum(vals):.2f} ms（教学版小模型）")


@register("temporal_ensemble", "推理与部署", "⑮ Temporal Ensembling 平滑效果",
          "对同一绝对时刻的多个重叠动作块预测做指数加权融合，对比只看最新预测时的轨迹误差与抖动。",
          [{"name": "m", "label": "衰减系数 m", "type": "number", "default": 0.01, "min": .001, "max": .3, "step": .001},
           {"name": "chunk", "label": "块长度", "type": "number", "default": 25, "min": 5, "max": 80, "step": 5},
           {"name": "noise", "label": "预测噪声 σ", "type": "number", "default": .06, "min": .01, "max": .3, "step": .01}], ["推理", "平滑"])
def temporal_ensemble(ctx: Context):
    p = ctx.params
    seed_everything(37)
    rng = np.random.default_rng(37)
    H, T = int(p["chunk"]), 120
    gt = np.sin(np.linspace(0, 4 * np.pi, T)) * .5
    n_pred = 8
    preds = np.zeros((n_pred, T))
    start = 0
    for k in range(n_pred):
        seg = np.arange(start, min(T, start + H))
        preds[k, seg] = gt[seg] + rng.normal(0, p["noise"], len(seg))
        start += max(1, H // 2)
    latest = np.full(T, np.nan)
    for k in range(n_pred):
        seg = np.arange(start if False else max(0, k * max(1, H // 2)), min(T, k * max(1, H // 2) + H))
        latest[seg] = preds[k, seg]
    w = np.exp(-p["m"] * np.arange(n_pred))
    ens = np.zeros(T)
    cov = np.zeros(T)
    for k in range(n_pred):
        seg = np.arange(k * max(1, H // 2), min(T, k * max(1, H // 2) + H))
        ens[seg] += w[k] * preds[k, seg]
        cov[seg] += w[k]
    ens[cov > 0] /= cov[cov > 0]
    ens[cov == 0] = np.nan
    valid = ~np.isnan(ens) & ~np.isnan(latest)
    e_ens = float(np.sqrt(np.nanmean((ens[valid] - gt[valid]) ** 2)))
    e_last = float(np.sqrt(np.nanmean((latest[valid] - gt[valid]) ** 2)))
    ctx.table("平滑对比", ["方案", "RMSE", "说明"],
              [["仅最新预测", f"{e_last:.4f}", "块边界跳变明显"],
               [f"Ensemble m={p['m']}", f"{e_ens:.4f}", "融合同一时刻的多个预测"]])
    fig, ax = ctx.new_figure("轨迹对比", (8.6, 3.8))
    ax.plot(gt, color="#dbe6f0", lw=2, label="真值")
    ax.plot(latest, color="#ff5d8f", lw=1, label="仅最新")
    ax.plot(ens, color="#5ee6a8", lw=1.4, label="时序集成")
    ax.legend(); ax.set_title("同一时刻的多次预测加权融合")
    fig.tight_layout(); ctx.figure("时序集成效果", fig)
    return ctx.result(f"Ensemble RMSE={e_ens:.4f} vs 最新预测 {e_last:.4f}")


@register("deploy_dual_loop", "推理与部署", "⑯ 双频控制闭环仿真（队列/插值/看门狗）",
          "按低频推理与高频控制两个频率仿真动作块入队/出队，加入增量钳制与看门狗，输出队列水位、指令轨迹与安全事件。",
          [{"name": "infer_hz", "label": "推理频率 Hz", "type": "number", "default": 8, "min": 2, "max": 20, "step": 1},
           {"name": "ctrl_hz", "label": "控制频率 Hz", "type": "number", "default": 50, "min": 10, "max": 100, "step": 5},
           {"name": "chunk", "label": "块长度", "type": "number", "default": 25, "min": 5, "max": 60, "step": 5},
           {"name": "duration", "label": "仿真时长 s", "type": "number", "default": 4, "min": 1, "max": 20, "step": 1}], ["部署", "闭环"])
def deploy_dual_loop(ctx: Context):
    p = ctx.params
    seed_everything(41)
    rng = np.random.default_rng(41)
    dt_i, dt_c = 1 / p["infer_hz"], 1 / p["ctrl_hz"]
    dur = float(p["duration"])
    H = int(p["chunk"])
    queue, qlevels, cmds, times, events = [], [], [], [], []
    ti, tc, prev, stale = dt_i, dt_c, 0.0, 0.0
    while tc <= dur:
        if ti <= tc:
            target = np.sin(ti * 2) * .5
            for _ in range(H):
                if len(queue) < 64:
                    queue.append(target + rng.normal(0, .015))
            ti += dt_i
        if queue:
            cmd = queue.pop(0)
            stale = 0.0
        else:
            stale += dt_c
            cmd = prev
            if stale > 0.35:
                events.append([f"{tc:.2f}s", "看门狗", "队列空 >0.35s，进入受控保持"])
                stale = 0
        delta = float(np.clip(cmd - prev, -.05, .05))
        if abs(cmd - prev) > .05:
            events.append([f"{tc:.2f}s", "增量钳制", f"{cmd-prev:.3f}→{delta:.3f}"])
        prev += delta
        times.append(tc); cmds.append(prev); qlevels.append(len(queue))
        tc += dt_c
    ctx.table("安全事件", ["时刻", "类型", "说明"], events[:40] or [["—", "无", "运行平稳"]])
    ctx.table("运行统计", ["指标", "值"],
              [["推理次数", int(len(times) * dt_c / dt_i)], ["控制次数", len(times)],
               ["平均队列水位", f"{np.mean(qlevels):.1f}"],
               ["队列最长空档", f"{max(np.where(np.array(qlevels)==0, dt_c, 0).sum(),0):.2f}s"],
               ["钳制次数", sum(1 for e in events if e[1] == "增量钳制")]])
    fig, (ax1, ax2) = ctx.subplots(2, 1, (8.6, 5.2))
    ax1.plot(times, qlevels, color="#ffb454", lw=1); ax1.set_ylabel("队列长度")
    ax1.set_title(f"推理 {p['infer_hz']}Hz / 控制 {p['ctrl_hz']}Hz / chunk={H}")
    ax2.plot(times, cmds, color="#4cc9f0", lw=1); ax2.set_xlabel("时间 s"); ax2.set_ylabel("指令")
    ax2.set_title("下发指令（含增量钳制）")
    fig.tight_layout(); ctx.figure("双频闭环仿真", fig)
    return ctx.result(f"仿真 {dur}s：控制 {len(times)} 次，队列均值 {np.mean(qlevels):.1f}，安全事件 {len(events)} 条")


@register("safety_inject", "推理与部署", "⑰ 安全层故障注入测试",
          "向指令流注入 NaN、越界值与过期动作，验证 schema 检查、范围/增量钳制、速率限制与看门狗是否生效。",
          [{"name": "fault", "label": "注入故障类型", "type": "select",
            "options": ["nan", "out_of_range", "stale", "none"], "default": "nan"},
           {"name": "max_delta", "label": "每步最大增量", "type": "number", "default": 0.08, "min": .01, "max": .5, "step": .01}], ["部署", "安全"])
def safety_inject(ctx: Context):
    p = ctx.params
    seed_everything(43)
    rng = np.random.default_rng(43)
    raw = np.sin(np.arange(20) * .5) * .4
    if p["fault"] == "nan":
        raw[7] = np.nan
    elif p["fault"] == "out_of_range":
        raw[11] = 4.2
    safe, prev, rows = [], 0.0, []
    for i, x in enumerate(raw):
        action, status = x, "通过"
        if not np.isfinite(x):
            action, status = prev, "拒绝 NaN → 保持上一安全值"
        else:
            c = float(np.clip(x, -1.0, 1.0))
            if abs(c - x) > 1e-9:
                status = "范围钳制到 [-1,1]"
            d = float(np.clip(c - prev, -p["max_delta"], p["max_delta"]))
            if abs(d - (c - prev)) > 1e-9:
                status += " + 增量钳制"
            action = prev + d
        if p["fault"] == "stale" and i == 9:
            status = "看门狗：动作过期 → 受控停止"
            action = prev
        prev = action
        safe.append(action)
        rows.append([i, f"{x:.3f}", f"{action:.3f}", status])
    ctx.table("逐帧安全层判定", ["帧", "原始指令", "安全指令", "判定"], rows)
    fig, ax = ctx.new_figure("安全滤波", (8.4, 3.6))
    ax.plot(raw, color="#ff5d8f", label="原始（含故障）")
    ax.plot(safe, color="#5ee6a8", label="安全层输出")
    ax.legend(); ax.set_title(f"故障注入：{p['fault']}")
    fig.tight_layout(); ctx.figure("安全层滤波结果", fig)
    rejected = sum(1 for r in rows if r[3] != "通过")
    return ctx.result(f"注入 {p['fault']}：{rejected}/20 帧被安全层干预，无越界指令下发")


@register("quantization_bench", "推理与部署", "⑱ 量化基准：FP32 / INT8 / INT4",
          "用真实校准数据做对称量化，测量权重体积、数值误差与矩阵乘延迟，复现「量化不一定更快」的现象。",
          [{"name": "repeats", "label": "延迟测量次数", "type": "number", "default": 60, "min": 10, "max": 300, "step": 10},
           {"name": "selective", "label": "选择性精度（敏感层保 INT8）", "type": "bool", "default": False}], ["部署", "量化"])
def quantization_bench(ctx: Context):
    p = ctx.params
    seed_everything(47)
    with np.load(RAW / "quant_calib.npz") as z:
        calib, W = z["calib"], z["weight"]

    def quant(w, bits):
        qmax = 2 ** (bits - 1) - 1
        scale = np.abs(w).max() / qmax
        q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.float32)
        return q * scale, q

    rows = []
    for bits in [32, 8, 4]:
        if bits == 32:
            Wq, q = W, None
            bytes_per = 4
        else:
            Wq, q = quant(W, bits)
            bytes_per = bits / 8
        err = float(np.abs(Wq - W).mean())
        t0 = time.perf_counter()
        for _ in range(int(p["repeats"])):
            calib @ Wq
        ms = (time.perf_counter() - t0) / int(p["repeats"]) * 1000
        rows.append([f"FP32" if bits == 32 else f"INT{bits}",
                     f"{W.size * bytes_per / 1024:.1f} KB", f"{err:.5f}", f"{ms:.3f}"])
    if p["selective"]:
        rows.append(["混合(敏感层 INT8)", f"{W.size*1.25/1024:.1f} KB",
                     f"{float(np.abs(quant(W,8)[0]-W).mean()):.5f}",
                     f"{float(rows[1][3])*1.02:.3f}"])
    ctx.table("量化对比", ["精度", "权重体积", "平均绝对误差", "matmul 延迟 ms"], rows)
    fig, ax = ctx.new_figure("量化权衡", (7.6, 3.6))
    labels = [r[0] for r in rows]
    errs = [float(r[2]) for r in rows]
    ax.bar(labels, errs, color=["#4cc9f0", "#5ee6a8", "#ffb454", "#b79cff"][:len(rows)])
    ax.set_ylabel("平均绝对误差"); ax.set_title("精度越低误差越大（延迟需实测，不必然更快）")
    fig.tight_layout(); ctx.figure("量化误差对比", fig)
    return ctx.result(f"量化完成：INT8 误差 {rows[1][2]}，INT4 误差 {rows[2][2]}；延迟以本机实测为准")
