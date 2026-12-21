"""数据线作业：总览、质量审计、清洗、归一化统计、格式转换、加权混合。"""
from __future__ import annotations

import json
import shutil

import numpy as np

from core import GEN, RAW, Context, err, register, file_hash
from data_gen import ensure_sample_data, list_datasets, load_dataset

DS_PARAM = {"name": "dataset", "label": "数据集", "type": "select",
            "options": ["teleop_a", "sim_b", "teleop_c"], "default": "teleop_a",
            "help": "teleop_a=主线真机；sim_b=仿真平滑数据；teleop_c=低质量数据"}


@register("data_overview", "数据与标注", "① 样例数据总览与生成",
          "检查/生成 data/raw 下的样例数据，列出每个数据集的 episode 数、频率、维度、文件大小与校验哈希。",
          [{"name": "force", "label": "强制重新生成样例数据", "type": "bool", "default": False,
            "help": "勾选后覆盖现有样例数据（会改变哈希）"}], ["数据", "入门"])
def data_overview(ctx: Context):
    p = ctx.params
    m = ensure_sample_data(force=bool(p.get("force")))
    rows = []
    for name, info in m["datasets"].items():
        f = RAW / name / "episodes.npz"
        rows.append([name, info["episodes"], info["steps"], info["fps"], 7, 2,
                     f"{f.stat().st_size / 1024:.1f} KB", info["desc"]])
    ctx.table("数据集清单", ["数据集", "episodes", "步数/集", "fps", "动作维度", "相机", "文件大小", "说明"], rows)
    frows = [[k, v] for k, v in m["files"].items()]
    ctx.table("其他样例数据", ["文件", "用途"], frows)
    ctx.log(f"数据版本 {m['version']}，随机种子 {m['seed']}")
    return ctx.result(f"已就绪：{len(m['datasets'])} 个轨迹数据集 + {len(m['files'])} 类辅助数据")


@register("data_quality_audit", "数据与标注", "② 数据质量审计",
          "逐 episode 检查时间对齐、有效采样率、动作平滑度（jerk）、静止段占比、NaN 与成功率，输出问题清单。",
          [DS_PARAM,
           {"name": "jerk_thresh", "label": "jerk 告警阈值", "type": "number", "default": 300000, "min": 10000, "max": 1000000, "step": 10000,
            "help": "三阶差分/Δt³ 的量级很大；样例数据典型值在 2e5~4.7e5"},
           {"name": "static_thresh", "label": "静止判定阈值", "type": "number", "default": 1e-3, "min": 1e-5, "max": 0.1, "step": 1e-4}], ["数据", "验收"])
def data_quality_audit(ctx: Context):
    p = ctx.params
    data, meta = load_dataset(p["dataset"])
    states, actions, ts = data["states"], data["actions"], data["timestamps"]
    succ, eids = data["success"], data["episode_ids"]
    rows, bad = [], []
    for e in range(meta["episodes"]):
        m = eids == e
        q, a, t = states[m], actions[m], ts[m]
        dt = np.diff(t)
        jerk = np.diff(q, n=3, axis=0) / np.maximum(dt[2:] ** 3, 1e-6)[:, None]
        jmax = float(np.max(np.abs(jerk)))
        static = float(np.mean(np.linalg.norm(a, axis=1) < p["static_thresh"]))
        nan = int(np.isnan(q).sum() + np.isnan(a).sum())
        align = float(np.std(dt) * 1000)
        eff_fps = float(1 / np.mean(dt))
        ok = (jmax < p["jerk_thresh"] and align < 10 and nan == 0 and static < 0.5)
        rows.append([e, f"{eff_fps:.1f}", f"{align:.2f}", f"{jmax:.1f}",
                     f"{static:.1%}", nan, "成功" if succ[e] else "失败", "通过" if ok else "需清洗"])
        if not ok:
            bad.append(e)
    ctx.table("逐集质量报告", ["episode", "有效fps", "时间抖动ms", "最大jerk", "静止占比", "NaN", "结果", "判定"], rows)
    # 可视化：第 0 集动作范数 + jerk
    fig, (ax1, ax2) = ctx.subplots(1, 2, (8.2, 4.2))
    m = eids == 0
    q, a = states[m], actions[m]
    dt = np.diff(ts[m])
    jn = np.linalg.norm(np.diff(q, n=3, axis=0) / np.maximum(dt[2:] ** 3, 1e-6)[:, None], axis=1)
    ax1.plot(np.linalg.norm(a, axis=1), color="#4cc9f0", lw=1.2)
    ax1.axhline(p["static_thresh"], color="#ffb454", ls="--", lw=1, label="静止阈值")
    ax1.set_title("动作范数（逐帧）"); ax1.legend(loc="upper right")
    ax2.plot(jn, color="#ff5d8f", lw=1)
    ax2.axhline(p["jerk_thresh"], color="#ffb454", ls="--", lw=1, label="jerk 阈值")
    ax2.set_title("三阶差分 jerk（超阈=接触抖动/尖峰）"); ax2.legend(loc="upper right")
    fig.tight_layout(); ctx.figure("质量曲线：动作范数与 jerk", fig)
    ctx.log(f"检出 {len(bad)} / {meta['episodes']} 个需清洗 episode: {bad[:12]}")
    return ctx.result(f"审计完成：{len(rows)} 集，{len(bad)} 集需清洗，平均成功率 {succ.mean():.1%}")


@register("data_clean", "数据与标注", "③ 数据清洗：静止段/平滑/异常值",
          "裁掉长静止段，Savitzky–Golay 平滑动作，按速度 3σ 剔除孤立尖峰，输出清洗后的 NPZ 到 data/generated。",
          [DS_PARAM,
           {"name": "static_thresh", "label": "静止速度阈值", "type": "number", "default": 0.008, "min": 1e-4, "max": 0.1, "step": 1e-3},
           {"name": "window", "label": "平滑窗口(奇数)", "type": "number", "default": 7, "min": 3, "max": 21, "step": 2},
           {"name": "sigma", "label": "异常值 σ 倍数", "type": "number", "default": 3.0, "min": 1.5, "max": 6, "step": 0.1}], ["数据", "清洗"])
def data_clean(ctx: Context):
    from scipy.signal import savgol_filter
    p = ctx.params
    data, meta = load_dataset(p["dataset"])
    states, actions, eids = data["states"], data["actions"], data["episode_ids"]
    win = int(p["window"]) if int(p["window"]) % 2 else int(p["window"]) + 1
    new_states = states.copy()
    removed = 0
    clipped = 0
    for e in range(meta["episodes"]):
        q = states[e].copy()
        speed = np.linalg.norm(np.diff(q, prepend=q[:1], axis=0), axis=1)
        static = speed < p["static_thresh"]
        # 只删连续 >=3 帧的静止段
        keep = np.ones(len(q), bool)
        i = 0
        while i < len(static):
            if static[i]:
                j = i
                while j < len(static) and static[j]:
                    j += 1
                if j - i >= 3:
                    keep[max(0, i - 1):min(len(q), j + 1)] = False
                    removed += j - i
                i = j
            else:
                i += 1
        keep[0] = True
        q2 = q[keep]
        if len(q2) > win:
            q2 = savgol_filter(q2, win, 2, axis=0)
        v = np.linalg.norm(np.diff(q2, prepend=q2[:1], axis=0), axis=1)
        med, mad = np.median(v), np.median(np.abs(v - np.median(v))) + 1e-6
        spike = np.abs(v - med) > p["sigma"] * 1.4826 * mad
        spike[:2] = False
        q2[spike] = q2[np.clip(np.where(spike)[0] - 1, 0, len(q2) - 1)]
        clipped += int(spike.sum())
        new_states[e] = 0  # 先清零该 episode
        n = min(len(q2), meta["steps"])
        new_states[e, :n] = q2[:n]
    new_actions = np.diff(new_states, prepend=new_states[:, :1], axis=1).astype(np.float32)
    out = GEN / f"{p['dataset']}_clean.npz"
    np.savez_compressed(out, states=new_states, actions=new_actions,
                        timestamps=data["timestamps"], episode_ids=eids,
                        success=data["success"], images=data["images"])
    before = float(np.mean(np.linalg.norm(np.diff(states, axis=1), axis=2)))
    after = float(np.mean(np.linalg.norm(np.diff(new_states, axis=1), axis=2)))
    ctx.table("清洗效果", ["指标", "清洗前", "清洗后"],
              [["平均动作速度", f"{before:.5f}", f"{after:.5f}"],
               ["删除静止帧", removed, "—"], ["尖峰修正帧", clipped, "—"],
               ["输出文件", str(out.relative_to(out.parents[2])), f"{out.stat().st_size/1024:.1f} KB"]])
    fig, ax = ctx.new_figure("清洗前后对比")
    ax.plot(np.linalg.norm(actions[0], axis=1), label="原始", color="#ff5d8f", lw=1)
    ax.plot(np.linalg.norm(new_actions[0], axis=1), label="清洗后", color="#5ee6a8", lw=1)
    ax.set_title("第 0 集动作范数"); ax.legend()
    fig.tight_layout(); ctx.figure("清洗前后动作对比", fig)
    return ctx.result(f"清洗完成：删除静止帧 {removed}，修正尖峰 {clipped}，产物 {out.name}")


@register("data_stats_norm", "数据与标注", "④ 归一化统计与往返验证",
          "计算 min/max/mean/std/q01/q99，按指定模式归一化并反归一化，验证误差；生成可直接使用的 stats.json。",
          [DS_PARAM,
           {"name": "mode", "label": "归一化模式", "type": "select",
            "options": ["min_max", "mean_std", "quantile"], "default": "min_max"},
           {"name": "target", "label": "统计对象", "type": "select", "options": ["action", "observation.state"], "default": "action"}], ["数据", "训练前准备"])
def data_stats_norm(ctx: Context):
    p = ctx.params
    data, meta = load_dataset(p["dataset"])
    x = (data["actions"] if p["target"] == "action" else data["states"]).reshape(-1, 7)
    stats = {
        "min": x.min(0).tolist(), "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
        "q01": np.quantile(x, .01, axis=0).tolist(),
        "q99": np.quantile(x, .99, axis=0).tolist(), "count": int(x.size),
    }
    if p["mode"] == "min_max":
        lo, hi = np.array(stats["min"]), np.array(stats["max"])
        xn = (x - lo) / np.maximum(hi - lo, 1e-8) * 2 - 1
        back = (xn + 1) / 2 * (hi - lo) + lo
    elif p["mode"] == "mean_std":
        mu, sd = np.array(stats["mean"]), np.maximum(np.array(stats["std"]), 1e-8)
        xn = (x - mu) / sd
        back = xn * sd + mu
    else:
        lo, hi = np.array(stats["q01"]), np.array(stats["q99"])
        xn = np.clip((x - lo) / np.maximum(hi - lo, 1e-8), 0, 1) * 2 - 1
        back = (xn + 1) / 2 * (hi - lo) + lo
    err_max = float(np.max(np.abs(back - x)))
    rows = [[i] + [f"{stats[k][i]:.4f}" for k in ("min", "max", "mean", "std", "q01", "q99")]
            for i in range(7)]
    ctx.table("逐维统计量", ["维度", "min", "max", "mean", "std", "q01", "q99"], rows)
    path = ctx.save_json("stats.json", {p["target"]: stats, "mode": p["mode"]}, "stats.json（可直接给模型用）")
    ctx.log(f"归一化模式 {p['mode']}，往返最大误差 {err_max:.3e}")
    return ctx.result(f"统计完成，往返误差 {err_max:.2e}；π0.5 请使用 quantile 模式")


@register("data_format_convert", "数据与标注", "⑤ 格式转换：NPZ → LeRobot v3 风格",
          "把样例轨迹转换成 LeRobotDataset v3 风格的目录（meta/info.json + stats.json + parquet + 视频占位），并对比存储体积。",
          [DS_PARAM], ["数据", "格式"])
def data_format_convert(ctx: Context):
    p = ctx.params
    data, meta = load_dataset(p["dataset"])
    root = GEN / f"{p['dataset']}_lerobot_v3"
    if root.exists():
        shutil.rmtree(root)
    for sub in ("meta", "data/chunk-000", "videos/camera_0", "videos/camera_1"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    actions, states = data["actions"].reshape(-1, 7), data["states"].reshape(-1, 7)
    info = {
        "codebase_version": "v3.0", "robot_type": "sample_arm",
        "total_episodes": meta["episodes"], "total_frames": int(actions.shape[0]),
        "total_tasks": len(meta["tasks"]), "fps": meta["fps"], "chunks_size": 1000,
        "splits": {"train": f"0:{meta['episodes']}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [7], "fps": meta["fps"]},
            "action": {"dtype": "float32", "shape": [7], "fps": meta["fps"]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "next.success": {"dtype": "bool", "shape": [1]},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "meta/stats.json").write_text(json.dumps({
        "action": {"min": actions.min(0).tolist(), "max": actions.max(0).tolist(),
                   "mean": actions.mean(0).tolist(), "std": actions.std(0).tolist(),
                   "q01": np.quantile(actions, .01, 0).tolist(), "q99": np.quantile(actions, .99, 0).tolist()},
        "observation.state": {"min": states.min(0).tolist(), "max": states.max(0).tolist()}},
        indent=2), encoding="utf-8")
    import pandas as pd
    df = pd.DataFrame({
        "episode_index": data["episode_ids"].reshape(-1),
        "frame_index": np.tile(np.arange(meta["steps"]), meta["episodes"]),
        "timestamp": data["timestamps"].reshape(-1),
        "task_index": np.zeros(data["episode_ids"].size, dtype=np.int64),
        "next.success": data["success"][data["episode_ids"].reshape(-1)],
    })
    for i in range(7):
        df[f"state_{i}"] = states[:, i]
        df[f"action_{i}"] = actions[:, i]
    try:
        df.to_parquet(root / "data/chunk-000/file-000.parquet", index=False)
        fmt = "parquet"
    except Exception as e:
        ctx.log(f"parquet 写入失败({e})，降级为 CSV")
        df.to_csv(root / "data/chunk-000/file-000.csv", index=False)
        fmt = "csv"
    for c in range(2):
        np.savez_compressed(root / f"videos/camera_{c}/file-000.npz",
                            frames=data["images"][:, :, c].reshape(-1, 12, 12))
    raw_size = (RAW / p["dataset"] / "episodes.npz").stat().st_size
    new_size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    ctx.table("格式转换结果", ["项目", "值"],
              [["输出目录", str(root.relative_to(root.parents[2]))],
               ["表格格式", fmt], ["帧数", len(df)],
               ["原始 NPZ", f"{raw_size/1024:.1f} KB"],
               ["v3 风格目录", f"{new_size/1024:.1f} KB"],
               ["体积比", f"{new_size/raw_size:.2f}×"],
               ["注意", "视频为 npz 占位，真实项目需编码 MP4(av1/h264)"]])
    ctx.save_json("info_snapshot.json", info, "info.json 快照")
    return ctx.result(f"已生成 {root.name}，{len(df)} 帧，表格格式 {fmt}")


@register("data_mix", "数据与标注", "⑥ 多源数据加权混合",
          "按 uniform / 规模^0.75 / 质量加权三种策略从三个数据集抽样，统计各源占比、重复率与覆盖率，验证小数据集 weighting 陷阱。",
          [{"name": "strategy", "label": "采样策略", "type": "select",
            "options": ["uniform", "size_075", "quality"], "default": "size_075",
            "help": "uniform=等权；size_075=w∝规模^0.75；quality=按成功率加权"},
           {"name": "total_steps", "label": "总采样步数", "type": "number", "default": 10000, "min": 1000, "max": 100000, "step": 1000}], ["数据", "训练前准备"])
def data_mix(ctx: Context):
    p = ctx.params
    names = ["teleop_a", "sim_b", "teleop_c"]
    loaded = {n: load_dataset(n) for n in names}
    sizes = np.array([len(loaded[n][0]["actions"].reshape(-1, 7)) for n in names], float)
    succ = np.array([loaded[n][0]["success"].mean() for n in names])
    if p["strategy"] == "uniform":
        w = np.ones(3)
        note = "等权：小数据集被过度采样，容易过拟合"
    elif p["strategy"] == "size_075":
        w = sizes ** .75
        note = "w ∝ 规模^0.75：行业推荐的折中方案"
    else:
        w = sizes ** .75 * (0.3 + succ)
        note = "规模 + 成功率加权：抑制低质量数据"
    w = w / w.sum()
    rng = np.random.default_rng(7)
    picks = rng.choice(3, size=int(p["total_steps"]), p=w)
    counts = np.bincount(picks, minlength=3)
    rows = []
    for i, n in enumerate(names):
        ep = loaded[n][0]["episode_ids"]
        uniq = len(np.unique(ep))
        rows.append([n, f"{w[i]:.3f}", int(counts[i]), f"{counts[i]/len(picks):.1%}",
                     f"{succ[i]:.1%}", uniq])
    ctx.table("采样分布", ["数据集", "权重", "采样步数", "实际占比", "成功率", "可用 episode"], rows)
    fig, ax = ctx.new_figure("采样占比")
    ax.bar(names, counts / counts.sum(), color=["#4cc9f0", "#5ee6a8", "#ffb454"])
    ax.set_ylabel("占比"); ax.set_title(f"策略：{p['strategy']}")
    fig.tight_layout(); ctx.figure("多源采样占比", fig)
    ctx.log(note)
    return ctx.result(f"{p['strategy']} 策略完成：{note}；最大源占比 {counts.max()/counts.sum():.1%}")
