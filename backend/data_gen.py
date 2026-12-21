"""生成 data/ 下的样例数据：遥操作轨迹、成功标签、RL 转移、sim/real 轨迹、量化校准数据。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core import RAW, GEN, file_hash, seed_everything


def _episodes(n_ep, steps, seed, dim=7, fps=50, jitter=0.012, fail=0.15,
              static=0.16, scale=1.0, cams=2):
    rng = np.random.default_rng(seed)
    states = np.zeros((n_ep, steps, dim), dtype=np.float32)
    imgs = np.zeros((n_ep, steps, cams, 12, 12), dtype=np.float32)
    succ = np.zeros(n_ep, dtype=bool)
    ep_id = np.repeat(np.arange(n_ep), steps)
    ts = np.tile(np.arange(steps, dtype=np.float32) / fps, (n_ep, 1))
    for e in range(n_ep):
        base = rng.uniform(-0.8, 0.8, size=dim) * scale
        freq = rng.uniform(0.7, 1.9)
        phase = rng.uniform(0, 2 * np.pi)
        prog = np.linspace(0, 1, steps)
        q = base + 0.45 * scale * np.sin(prog * np.pi * freq + phase)[:, None] * np.linspace(1, .3, dim)
        q += 0.12 * scale * rng.standard_normal((steps, dim))
        # 静止段：模拟操作员停顿（清洗流水线要处理）
        s0 = int(steps * (0.25 + rng.random() * 0.3))
        sl = int(steps * static * rng.uniform(0.6, 1.4))
        q[s0:s0 + sl] = q[s0]
        # 接触瞬间的抖动
        c = int(steps * 0.72)
        q[c:c + 4] += rng.standard_normal((4, dim)) * jitter * 6
        # 少量尖峰异常值
        if rng.random() < 0.35:
            k = rng.integers(5, steps - 5)
            q[k] += rng.choice([-1, 1]) * 0.8 * scale
        q = np.clip(q, -2.2, 2.2)
        states[e] = q.astype(np.float32)
        for cam in range(cams):
            drift = np.linspace(0.2, 0.8, steps)[:, None, None]
            imgs[e, :, cam] = np.clip(
                0.45 + 0.25 * np.sin(prog[:, None, None] * 4 + cam) + drift
                + rng.normal(0, 0.03, (steps, 12, 12)), 0, 1).astype(np.float32)
        succ[e] = rng.random() > fail
    actions = np.diff(states, prepend=states[:, :1], axis=1).astype(np.float32)
    return dict(states=states, actions=actions, timestamps=ts, episode_ids=ep_id,
                success=succ, images=imgs)


def _save_dataset(name, data, meta):
    d = RAW / name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "episodes.npz", **data)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    return d


def ensure_sample_data(force=False):
    """幂等生成；若数据已存在则跳过（force=True 重建）。"""
    marker = RAW / ".generated.json"
    if marker.exists() and not force:
        return json.loads(marker.read_text(encoding="utf-8"))

    seed_everything(2026)
    manifest = {"version": "v1", "seed": 2026, "datasets": {}, "files": {}, "hashes": {}}

    specs = [
        ("teleop_a", dict(n_ep=40, steps=80, seed=11, fps=50, jitter=0.010,
                          fail=0.15, static=0.14, scale=1.0),
         "真机遥操作主线数据（双臂外单臂 7DoF），含停顿与接触抖动"),
        ("sim_b", dict(n_ep=24, steps=60, seed=22, fps=50, jitter=0.003,
                       fail=0.05, static=0.06, scale=0.85),
         "仿真生成数据：动作更平滑、成功率更高"),
        ("teleop_c", dict(n_ep=12, steps=100, seed=33, fps=30, jitter=0.035,
                          fail=0.35, static=0.22, scale=1.2),
         "低质量遥操作数据：抖动大、失败多、30Hz"),
    ]
    for name, kw, desc in specs:
        data = _episodes(**kw)
        _save_dataset(name, data, {
            "name": name, "description": desc, "source": "synthetic-sample",
            "fps": kw["fps"], "dim": 7, "episodes": kw["n_ep"],
            "steps": kw["steps"], "steps_per_episode": kw["steps"], "cameras": 2,
            "tasks": ["pick_and_place", "open_drawer", "insert_peg"],
        })
        manifest["datasets"][name] = {
            "episodes": kw["n_ep"], "steps": kw["steps"], "fps": kw["fps"], "desc": desc,
        }

    # 成功检测器标注数据：5 维特征 + 二值标签
    rng = np.random.default_rng(44)
    n = 1200
    feat = rng.normal(size=(n, 5)).astype(np.float32)
    logit = (-0.5 + 2.6 * feat[:, 0] - 1.4 * feat[:, 1] + 1.1 * feat[:, 2]
             - .7 * feat[:, 3] + .5 * feat[:, 4] + rng.normal(0, .6, n))
    prob = 1 / (1 + np.exp(-logit))
    label = (rng.random(n) < prob).astype(np.float32)
    np.savez_compressed(RAW / "success_labels.npz",
                        features=feat, labels=label,
                        names=np.array(["grasp_force", "object_distance", "wrist_stability",
                                        "image_contrast", "motion_progress"]))
    manifest["files"]["success_labels.npz"] = "成功检测器：5 维特征 + 二值成败标签"

    # RL 离线转移：1D 目标到达任务，来自带噪声的策略
    n = 4000
    x = rng.uniform(-1, 1, n).astype(np.float32)
    target = rng.uniform(-1, 1, n).astype(np.float32)
    a = np.clip(1.8 * (target - x) + rng.normal(0, .45, n), -1, 1).astype(np.float32)
    nx = np.clip(x + .22 * a + rng.normal(0, .02, n), -1.5, 1.5).astype(np.float32)
    r = (-np.abs(target - nx) + 0.6 * (np.abs(target - nx) < .08)).astype(np.float32)
    done = (np.abs(target - nx) < .08).astype(np.float32)
    np.savez_compressed(RAW / "rl_transitions.npz",
                        obs=np.stack([x, target], 1), act=a, rew=r,
                        next_obs=np.stack([nx, target], 1), done=done)
    manifest["files"]["rl_transitions.npz"] = "离线 RL：4000 条 (s,a,r,s',done) 转移"

    # sim / real 末端轨迹（2D），真机有系统偏差与噪声
    T = 120
    u = np.linspace(0, 1, T)
    base = np.stack([-0.6 + 1.4 * u, 0.25 * np.sin(u * 2 * np.pi)], 1)
    sim = base + rng.normal(0, .012, (T, 2))
    real = base + np.array([0.055, -0.028]) + rng.normal(0, .022, (T, 2))
    real[70:78] += np.array([0.02, -0.03])  # 夹爪闭合慢导致局部滞后
    np.savez_compressed(RAW / "trajectories.npz", sim=sim, real=real)
    manifest["files"]["trajectories.npz"] = "Sim2Real：仿真/真机末端轨迹（含系统偏差）"

    # 量化校准数据：模拟激活张量
    calib = rng.normal(0, 1, (256, 128)).astype(np.float32)
    weight = rng.normal(0, .35, (128, 96)).astype(np.float32)
    np.savez_compressed(RAW / "quant_calib.npz", calib=calib, weight=weight)
    manifest["files"]["quant_calib.npz"] = "量化校准：256×128 激活 + 128×96 权重"

    # 失败案例日志
    causes = ["感知-反光过曝", "抓取-夹爪打滑", "时序-动作延迟", "恢复-无重试策略",
              "硬件-线缆拉扯", "超时-路径绕远"]
    counts = [31, 24, 17, 11, 8, 5]
    tasks = ["pick_and_place"] * 45 + ["open_drawer"] * 28 + ["insert_peg"] * 23
    log = []
    k = 0
    for cause, cnt in zip(causes, counts):
        for _ in range(cnt):
            log.append({"id": f"F{k:03d}", "task": tasks[k % len(tasks)],
                        "cause": cause, "step": int(rng.integers(10, 90)),
                        "recovered": bool(rng.random() < 0.22)})
            k += 1
    (RAW / "failure_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["files"]["failure_log.json"] = "真机失败案例：96 条，含归因标签"

    for f in RAW.rglob("*"):
        if f.is_file() and f.name != ".generated.json":
            manifest["hashes"][f.name] = file_hash(f)
    marker.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_dataset(name):
    d = RAW / name
    if not (d / "episodes.npz").exists():
        ensure_sample_data()
    with np.load(d / "episodes.npz") as z:
        out = {k: z[k] for k in z.files}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    out["episode_ids"] = out["episode_ids"].reshape(meta["episodes"], meta["steps"])
    return out, meta


def list_datasets():
    if not (RAW / ".generated.json").exists():
        ensure_sample_data()
    m = json.loads((RAW / ".generated.json").read_text(encoding="utf-8"))
    return m
