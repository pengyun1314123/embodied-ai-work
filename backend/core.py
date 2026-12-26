"""共享基础设施：作业注册表、运行上下文、图表样式、路径工具。"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np

from job_docs import JOB_DOCS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
GEN = DATA / "generated"
RUNS = DATA / "runs"
for _p in (DATA, RAW, GEN, RUNS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------- matplotlib: Agg + 暗色主题 + 中文字体 ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.facecolor": "#0e151e",
    "axes.facecolor": "#0e151e",
    "axes.edgecolor": "#33465a",
    "axes.grid": True,
    "grid.color": "#1d2b39",
    "grid.linewidth": 0.7,
    "text.color": "#dbe6f0",
    "axes.labelcolor": "#dbe6f0",
    "xtick.color": "#8fa3b8",
    "ytick.color": "#8fa3b8",
    "font.size": 9,
    "font.sans-serif": ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "legend.facecolor": "#131e29",
    "legend.edgecolor": "#33465a",
})


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
    except Exception:
        pass


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class Job:
    def __init__(self, job_id, group, title, desc, params, fn, tags=None):
        self.id = job_id
        self.group = group
        self.title = title
        self.desc = desc
        self.params = params or []
        self.fn = fn
        self.tags = tags or []

    def schema(self):
        return {
            "id": self.id, "group": self.group, "title": self.title,
            "desc": self.desc, "params": self.params, "tags": self.tags,
            "doc": JOB_DOCS.get(self.id, {}),
        }


REGISTRY: "OrderedDict[str, Job]" = OrderedDict()


def check_docs():
    """核对说明元数据与已注册作业是否一一对应，返回 (缺失作业ID, 多余说明ID)。"""
    missing = [jid for jid in REGISTRY if jid not in JOB_DOCS
               or not all(JOB_DOCS[jid].get(k) for k in ("focus", "graph", "formulas", "principle"))]
    extra = [jid for jid in JOB_DOCS if jid not in REGISTRY]
    return missing, extra


def register(job_id, group, title, desc, params=None, tags=None):
    def deco(fn):
        REGISTRY[job_id] = Job(job_id, group, title, desc, params, fn, tags)
        return fn
    return deco


class Context:
    """一次作业执行的产物收集器。前端统一消费 result 中的表格/图表/文件/日志。"""

    def __init__(self, job_id, params):
        self.job_id = job_id
        self.params = dict(params or {})
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.run_id = f"{job_id}_{stamp}_{uuid.uuid4().hex[:5]}"
        self.dir = RUNS / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.logs = []
        self.tables = []
        self.figures = []
        self.files = []
        (self.dir / "params.json").write_text(
            json.dumps(self.params, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log(f"开始作业 {job_id}")

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.logs.append(line)
        (self.dir / "run.log").write_text("\n".join(self.logs) + "\n", encoding="utf-8")

    def table(self, title, columns, rows):
        import csv
        rows = [[_plain(v) for v in row] for row in rows]
        self.tables.append({"title": title, "columns": list(columns), "rows": rows})
        name = f"table_{len(self.tables)}.csv"
        with open(self.dir / name, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(columns)
            w.writerows(rows)
        self.files.append({"name": name, "label": title + " (CSV)",
                           "url": self._url(name)})
        return self.tables[-1]

    def figure(self, title, fig):
        name = f"figure_{len(self.figures) + 1}.png"
        path = self.dir / name
        fig.savefig(path, dpi=115, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        self.figures.append({"title": title, "url": self._url(name)})
        return self.figures[-1]

    def new_figure(self, title=None, size=(7.6, 3.8)):
        fig, ax = plt.subplots(figsize=size)
        fig.set_facecolor("#0e151e")
        ax.set_facecolor("#0e151e")
        return fig, ax

    def subplots(self, rows=1, cols=1, size=(7.6, 3.8)):
        fig, axs = plt.subplots(rows, cols, figsize=size)
        fig.set_facecolor("#0e151e")
        for ax in np.ravel(np.asarray(axs, dtype=object)):
            ax.set_facecolor("#0e151e")
        return fig, axs

    def save_json(self, name, obj, label=None):
        path = self.dir / name
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
        self.files.append({"name": name, "label": label or name,
                           "url": self._url(name)})
        return path

    def save_array(self, name, arr):
        path = self.dir / name
        np.savez_compressed(path, data=np.asarray(arr))
        self.files.append({"name": name, "label": name, "url": self._url(name)})
        return path

    def _url(self, name):
        return f"/api/file/{self.run_id}/{name}"

    def result(self, summary, extra=None):
        self.log("作业完成")
        out = {
            "ok": True, "run_id": self.run_id, "summary": summary,
            "logs": self.logs, "tables": self.tables,
            "figures": self.figures, "files": self.files,
        }
        if extra:
            out.update(extra)
        (self.dir / "result.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return out


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, (list, tuple, np.ndarray)):
        return ", ".join(str(_plain(x)) for x in np.asarray(v).ravel()[:12])
    if isinstance(v, (dict,)):
        return json.dumps(v, ensure_ascii=False)[:180]
    return v


def err(ctx, message):
    ctx.log("ERROR: " + message)
    return {"ok": False, "run_id": ctx.run_id, "error": message, "logs": ctx.logs}
