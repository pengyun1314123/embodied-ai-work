"""仿真/评测/工程闭环作业：域随机化、系统辨识、评测协议、多 benchmark 对比、实验清单、失败归因。"""
from __future__ import annotations

import json
import platform
import subprocess
import sys

import numpy as np

from core import RAW, Context, file_hash, register, seed_everything


@register("domain_randomization", "仿真与评测", "⑲ 域随机化迁移实验",
          "在 1D 动力学上用名义参数设计开环序列，再在随机化的质量/摩擦/延迟下测试成功率，验证延迟是首要干扰因素。",
          [{"name": "trials", "label": "随机化试验次数", "type": "number", "default": 300, "min": 20, "max": 2000, "step": 20},
           {"name": "mass_range", "label": "质量扰动 ±%", "type": "number", "default": 20, "min": 0, "max": 60, "step": 5},
           {"name": "friction_range", "label": "摩擦范围上限", "type": "number", "default": 1.5, "min": .3, "max": 3, "step": .1},
           {"name": "delay", "label": "最大动作延迟(步)", "type": "number", "default": 3, "min": 0, "max": 8, "step": 1}], ["仿真", "Sim2Real"])
def domain_randomization(ctx: Context):
    p = ctx.params
    seed_everything(53)
    rng = np.random.default_rng(53)
    T, dt, target = 60, .05, 1.0
    # 名义模型下用简单 P 控制生成"开环参考序列"
    u = np.zeros(T)
    x, v = 0.0, 0.0
    for t in range(T):
        u[t] = np.clip(1.4 * (target - x) - 1.1 * v, -2, 2)
        v += dt * (u[t] / 1.0 - .35 * v)
        x += dt * v
    def roll(m, fr, d):
        x, v, buf = 0.0, 0.0, []
        for t in range(T):
            ut = buf[d] if len(buf) > d else 0.0
            buf.append(u[t])
            v += dt * (ut / m - fr * v)
            x += dt * v
        return x
    x_nom = roll(1.0, .35, 0)
    cases = {
        "名义参数": [dict(m=1.0, fr=.35, d=0)],
        "仅质量扰动": [dict(m=1 + rng.uniform(-p["mass_range"]/100, p["mass_range"]/100),
                          fr=.35, d=0) for _ in range(int(p["trials"]))],
        "仅摩擦扰动": [dict(m=1., fr=rng.uniform(.2, p["friction_range"]), d=0)
                      for _ in range(int(p["trials"]))],
        "仅延迟扰动": [dict(m=1., fr=.35, d=int(rng.integers(0, p["delay"] + 1)))
                      for _ in range(int(p["trials"]))],
        "全部随机化": [dict(m=1 + rng.uniform(-p["mass_range"]/100, p["mass_range"]/100),
                          fr=rng.uniform(.2, p["friction_range"]),
                          d=int(rng.integers(0, p["delay"] + 1))) for _ in range(int(p["trials"]))],
    }
    rows, curves = [], {}
    for name, cfgs in cases.items():
        xs = np.array([roll(c["m"], c["fr"], c["d"]) for c in cfgs])
        rate = float(np.mean(np.abs(xs - target) < .06))
        rows.append([name, f"{rate:.1%}", f"{xs.mean():.3f}", f"{xs.std():.3f}"])
        curves[name] = xs
    ctx.table("迁移成功率", ["条件", "成功率", "终点均值", "终点标准差"], rows)
    fig, (ax1, ax2) = ctx.subplots(1, 2, (8.6, 4.2))
    ax1.hist(curves["名义参数"], bins=20, alpha=.7, color="#5ee6a8", label="名义")
    ax1.hist(curves["全部随机化"], bins=30, alpha=.6, color="#ff5d8f", label="全部随机化")
    ax1.legend(); ax1.set_title("终点分布")
    names = list(cases.keys())
    rates = [float(np.mean(np.abs(curves[n] - target) < .06)) for n in names]
    ax2.bar(names, rates, color=["#5ee6a8", "#4cc9f0", "#ffb454", "#b79cff", "#ff5d8f"])
    ax2.set_ylabel("成功率"); ax2.set_title("各扰动源影响（延迟通常最致命）")
    ax2.tick_params(axis="x", labelrotation=18)
    fig.tight_layout(); ctx.figure("域随机化结果", fig)
    ctx.log(f"名义终点 {x_nom:.3f}，目标 {target}")
    return ctx.result(f"完成 {len(cases)} 组 × {p['trials']} 次试验；全部随机化成功率 {rows[-1][1]}")


@register("system_id", "仿真与评测", "⑳ 系统辨识：从真实阶跃响应估参数",
          "用仿真实验产生带延迟的真实响应，通过互相关估计延迟、最小二乘拟合质量与摩擦，输出真值/估计值与残差。",
          [{"name": "samples", "label": "采样点数", "type": "number", "default": 120, "min": 30, "max": 400, "step": 10},
           {"name": "noise", "label": "观测噪声 σ", "type": "number", "default": .01, "min": 0, "max": .1, "step": .005}], ["仿真", "Sim2Real"])
def system_id(ctx: Context):
    p = ctx.params
    seed_everything(59)
    rng = np.random.default_rng(59)
    n = int(p["samples"])
    dt = .05
    m_true, fr_true, d_true = 1.35, .28, 3
    u = rng.choice([-1., 0., 1.], n)
    v = np.zeros(n)
    for t in range(d_true, n):
        v[t] = v[t-1] + dt * (u[t-d_true] / m_true - fr_true * v[t-1])
    y = v + rng.normal(0, p["noise"], n)
    # 延迟：输入与速度差分互相关峰值
    accel = np.diff(y, prepend=0)
    best_d, best_c = 0, -1
    for d in range(0, 9):
        c = abs(float(np.corrcoef(accel[d:], u[:n-d])[0, 1])) if n - d > 5 else 0
        if np.isfinite(c) and c > best_c:
            best_c, best_d = c, d
    # 最小二乘：accel = (1/m)·u_delayed - fr·v
    ud = np.zeros(n); ud[best_d:] = u[:n-best_d]
    A = np.stack([ud, -y], 1)
    coef, *_ = np.linalg.lstsq(A, accel, rcond=None)
    m_est, fr_est = 1 / coef[0], coef[1]
    pred = A @ coef
    ctx.table("参数辨识结果", ["参数", "真值", "估计值", "相对误差"],
              [["延迟(步)", d_true, best_d, f"{abs(best_d-d_true)}"],
               ["质量", m_true, f"{m_est:.3f}", f"{abs(m_est-m_true)/m_true:.1%}"],
               ["摩擦系数", fr_true, f"{fr_est:.3f}", f"{abs(fr_est-fr_true)/fr_true:.1%}"],
               ["残差 RMS", "—", f"{np.sqrt(np.mean((accel-pred)**2)):.4f}", "—"]])
    fig, ax = ctx.new_figure("阶跃响应拟合", (8.4, 3.8))
    ax.plot(y, color="#8fa3b8", lw=1, label="带噪观测")
    ax.plot(pred, color="#5ee6a8", lw=1.2, label="辨识模型")
    ax.set_title(f"辨识：延迟 {best_d} / 质量 {m_est:.2f} / 摩擦 {fr_est:.2f}")
    ax.legend(); fig.tight_layout(); ctx.figure("系统辨识拟合", fig)
    return ctx.result(f"辨识完成：延迟 {best_d} 步，质量 {m_est:.2f}（真值 {m_true}），摩擦 {fr_est:.2f}")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0, 0
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return max(0, c - h), min(1, c + h)


@register("eval_protocol", "仿真与评测", "㉑ 评测协议：成功率与 95% 置信区间",
          "模拟 n 次真机 rollout，计算 Wilson 置信区间，对比 ABAB 交错与分组测试的时间漂移影响，并给出失败分类。",
          [{"name": "n_trials", "label": "试验次数", "type": "number", "default": 20, "min": 5, "max": 200, "step": 5},
           {"name": "true_rate", "label": "真实成功率", "type": "number", "default": 0.7, "min": .05, "max": .95, "step": .05},
           {"name": "drift", "label": "时间漂移强度", "type": "number", "default": 0.15, "min": 0, "max": .5, "step": .05}], ["评测", "统计"])
def eval_protocol(ctx: Context):
    p = ctx.params
    seed_everything(61)
    rng = np.random.default_rng(61)
    n = int(p["n_trials"])
    # ABAB 交错 vs 分组：漂移下分组估计偏倚更大
    p_early = np.clip(p["true_rate"] - p["drift"], 0, 1)
    p_late = np.clip(p["true_rate"] + p["drift"], 0, 1)
    grouped = np.concatenate([rng.random(n//2) < p_early, rng.random(n - n//2) < p_late])
    order = np.array([i % 2 for i in range(n)])
    ab = np.array([rng.random() < (p_early if o == 0 else p_late) for o in order])
    lo_a, hi_a = wilson(int(ab.sum()), n)
    lo_g, hi_g = wilson(int(grouped.sum()), n)
    ctx.table("评测结果", ["方案", "成功数", "点估计", "95% CI 下界", "95% CI 上界"],
              [["ABAB 交错", int(ab.sum()), f"{ab.mean():.1%}", f"{lo_a:.1%}", f"{hi_a:.1%}"],
               ["分组 AAAABBBB", int(grouped.sum()), f"{grouped.mean():.1%}", f"{lo_g:.1%}", f"{hi_g:.1%}"]])
    causes = ["感知", "抓取", "选错物体", "时序", "恢复", "硬件", "超时"]
    cnt = rng.multinomial(max(1, n - int(ab.sum())), np.array([.25,.2,.15,.13,.12,.1,.05]))
    ctx.table("失败分类", ["原因", "次数", "占比"],
              [[c, int(k), f"{k/max(1,sum(cnt)):.1%}"] for c, k in zip(causes, cnt)])
    fig, ax = ctx.new_figure("成功率与置信区间", (7.6, 3.4))
    vals = [ab.mean(), grouped.mean()]
    err = [[ab.mean()-lo_a, grouped.mean()-lo_g], [hi_a-ab.mean(), hi_g-grouped.mean()]]
    ax.bar(["ABAB 交错", "分组测试"], vals, yerr=err, capsize=8,
           color=["#5ee6a8", "#ffb454"])
    ax.set_ylim(0, 1); ax.set_ylabel("成功率"); ax.axhline(p["true_rate"], color="#8fa3b8", ls="--", label="真实值")
    ax.legend(); ax.set_title(f"n={n} 时区间宽度显著（不要报 100% 成功）")
    fig.tight_layout(); ctx.figure("置信区间", fig)
    return ctx.result(f"点估计 {ab.mean():.1%}，95% CI [{lo_a:.1%}, {hi_a:.1%}]（n={n}）")


@register("benchmark_compare", "仿真与评测", "㉒ 多 Benchmark 策略对比",
          "在 4 个仿真 benchmark 上对不同策略做 seeded rollout，输出成功率、置信区间与柱状图，演示 benchmark 饱和与难度差异。",
          [{"name": "episodes", "label": "每任务 rollout 数", "type": "number", "default": 50, "min": 10, "max": 300, "step": 10},
           {"name": "policy", "label": "策略", "type": "select",
            "options": ["ACT", "Diffusion Policy", "OpenVLA", "pi0"], "default": "OpenVLA"}], ["评测", "Benchmark"])
def benchmark_compare(ctx: Context):
    p = ctx.params
    seed_everything(67)
    rng = np.random.default_rng(67)
    base = {"ACT": [.72,.41,.12,.08], "Diffusion Policy": [.84,.58,.19,.13],
            "OpenVLA": [.97,.696,.20,.163], "pi0": [.96,.536,.28,.21]}[p["policy"]]
    names = ["LIBERO", "LIBERO-Plus", "RoboCasa365", "RoboTwin-Hard"]
    n = int(p["episodes"])
    rows = []
    for nm, pr in zip(names, base):
        k = int(rng.binomial(n, pr))
        lo, hi = wilson(k, n)
        rows.append([nm, k, f"{k/n:.1%}", f"[{lo:.1%}, {hi:.1%}]"])
    ctx.table(f"{p['policy']} 评测结果", ["Benchmark", "成功数", "成功率", "95% CI"], rows)
    fig, ax = ctx.new_figure("Benchmark 对比", (8.2, 3.8))
    rates = [r[2] for r in []] or [float(x[2].rstrip('%')) / 100 for x in rows]
    lows = [float(x[3].split(",")[0].strip("[").rstrip('%')) / 100 for x in rows]
    highs = [float(x[3].split(",")[1].strip().rstrip('%]')) / 100 for x in rows]
    ax.bar(names, rates, color=["#5ee6a8", "#4cc9f0", "#ffb454", "#ff5d8f"])
    ax.errorbar(names, [(l+h)/2 for l, h in zip(lows, highs)],
                yerr=[(r-l) for r, l in zip(rates, lows)], fmt="none", ecolor="#dbe6f0", capsize=5)
    ax.set_ylim(0, 1); ax.set_ylabel("成功率"); ax.set_title(f"{p['policy']} · 每 benchmark {n} rollout")
    fig.tight_layout(); ctx.figure("Benchmark 成功率", fig)
    return ctx.result(f"{p['policy']}：LIBERO {rows[0][2]}（饱和），RoboTwin-Hard {rows[-1][2]}（未饱和）")


@register("experiment_manifest", "工程闭环", "㉓ 实验可复现清单生成",
          "汇总参数、依赖版本、数据哈希、git commit 与配置哈希，生成一次实验的完整 manifest，支持回滚与审计。",
          [{"name": "note", "label": "实验备注", "type": "text", "default": "基线复现", "help": "写入 manifest 的实验说明"}], ["工程", "版本管理"])
def experiment_manifest(ctx: Context):
    import flask, numpy, torch as th, pandas as pd
    try:
        commit = subprocess.check_output(["git", "-C", str(RAW.parent), "rev-parse", "--short", "HEAD"],
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "unknown"
    data_manifest = json.loads((RAW / ".generated.json").read_text(encoding="utf-8"))
    params_text = json.dumps(ctx.params, sort_keys=True, ensure_ascii=False)
    import hashlib
    cfg_hash = hashlib.sha256(params_text.encode()).hexdigest()[:16]
    manifest = {
        "experiment": p_get(ctx, "note", "基线复现"), "run_id": ctx.run_id,
        "config_hash": cfg_hash, "params": ctx.params, "git_commit": commit,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "versions": {"flask": getattr(flask, "__version__", "?"), "numpy": numpy.__version__,
                     "torch": th.__version__, "pandas": pd.__version__},
        "data_version": data_manifest["version"], "data_seed": data_manifest["seed"],
        "data_hashes": data_manifest["hashes"],
    }
    ctx.save_json("manifest.json", manifest, "实验 manifest（可回滚/审计）")
    ctx.table("复现信息", ["字段", "值"],
              [["配置哈希", cfg_hash], ["git commit", commit], ["Python", manifest["python"]],
               ["numpy", numpy.__version__], ["torch", th.__version__],
               ["数据版本", manifest["data_version"]], ["哈希文件数", len(data_manifest["hashes"])]])
    return ctx.result(f"manifest 已生成，配置哈希 {cfg_hash}，记录 {len(data_manifest['hashes'])} 个数据文件哈希")


def p_get(ctx, key, default):
    return ctx.params.get(key) or default


@register("failure_analysis", "工程闭环", "㉔ 失败案例归因与 Pareto 分析",
          "读取真机失败日志，按原因/任务统计并绘制 Pareto 图，定位贡献最大的失败类，指导下一轮迭代。",
          [{"name": "top", "label": "显示前 N 类", "type": "number", "default": 6, "min": 2, "max": 6, "step": 1}], ["工程", "评测"])
def failure_analysis(ctx: Context):
    p = ctx.params
    logs = json.loads((RAW / "failure_log.json").read_text(encoding="utf-8"))
    from collections import Counter
    by_cause = Counter(x["cause"] for x in logs)
    by_task = Counter(x["task"] for x in logs)
    rec = sum(1 for x in logs if x["recovered"])
    ctx.table("失败原因", ["原因", "次数", "占比", "累计占比"],
              [[c, k, f"{k/len(logs):.1%}",
                f"{sum(v for _, v in by_cause.most_common()[:i+1])/len(logs):.1%}"]
               for i, (c, k) in enumerate(by_cause.most_common())])
    ctx.table("按任务", ["任务", "失败数"], [[t, k] for t, k in by_task.most_common()])
    ctx.table("总体", ["指标", "值"],
              [["失败总数", len(logs)], ["自动恢复数", rec], ["恢复率", f"{rec/len(logs):.1%}"]])
    items = by_cause.most_common(int(p["top"]))
    fig, (ax1, ax2) = ctx.subplots(1, 2, (8.8, 4.0))
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    cum = np.cumsum(vals) / len(logs)
    ax1.bar(names, vals, color="#ff5d8f")
    ax1.set_ylabel("次数"); ax1.tick_params(axis="x", labelrotation=18)
    ax2.plot(range(len(vals)), cum, color="#ffb454", marker="o")
    ax2.set_ylabel("累计占比"); ax2.set_ylim(0, 1.05)
    ax2.axhline(.8, color="#8fa3b8", ls="--", label="80% 线")
    ax2.legend(); ax2.set_title("Pareto：先攻最大的失败类")
    fig.tight_layout(); ctx.figure("失败 Pareto 图", fig)
    top = items[0][0]
    return ctx.result(f"共 {len(logs)} 条失败，首要原因：{top}（{items[0][1]} 次）")
