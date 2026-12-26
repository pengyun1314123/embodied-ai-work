"""具身智能实操平台 · Flask 后端。

启动： ~/.local/bin/python3.11 backend/app.py --port 8000
或项目根目录执行 ./start.sh
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, redirect

import core
from core import REGISTRY, RUNS, Context, check_docs, err
from data_gen import ensure_sample_data, list_datasets

# 导入作业模块以注册全部工作项
import jobs_data   # noqa: F401
import jobs_train  # noqa: F401
import jobs_deploy # noqa: F401
import jobs_sim    # noqa: F401

# 文档与实现一致性校验：每个作业都必须有完整的本环节说明
_MISSING_DOCS, _EXTRA_DOCS = check_docs()
if _MISSING_DOCS or _EXTRA_DOCS:
    print(f"警告：作业说明与注册表不一致 缺失={_MISSING_DOCS} 多余={_EXTRA_DOCS}", file=sys.stderr)

ROOT = core.ROOT
app = Flask(__name__, static_folder=None)


@app.after_request
def _cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return resp


@app.get("/")
def index():
    return redirect("/frontend/index.html")


@app.get("/frontend/<path:filename>")
def frontend(filename):
    return send_from_directory(ROOT / "frontend", filename)


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "service": "embodied-ops", "jobs": len(REGISTRY),
                    "docs": len(REGISTRY) - len(_MISSING_DOCS), "docs_complete": not _MISSING_DOCS})


@app.get("/api/jobs")
def jobs():
    m = list_datasets()
    return jsonify({"ok": True, "jobs": [j.schema() for j in REGISTRY.values()],
                    "data_version": m["version"], "groups": list(dict.fromkeys(j.group for j in REGISTRY.values()))})


@app.get("/api/data")
def data():
    return jsonify({"ok": True, "data": list_datasets()})


@app.post("/api/jobs/<job_id>/run")
def run_job(job_id):
    job = REGISTRY.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": f"未知作业 {job_id}"}), 404
    provided = request.get_json(silent=True) or {}
    params = {p["name"]: p.get("default") for p in job.params}
    params.update(provided)  # 前端默认值由服务端兜底，批量运行可传空对象
    ctx = Context(job_id, params)
    try:
        core.seed_everything(int(params.get("seed", 42)))
        result = job.fn(ctx)
        return jsonify(result)
    except Exception as e:
        ctx.log("EXCEPTION: " + repr(e))
        ctx.log(traceback.format_exc()[-1200:])
        return jsonify(err(ctx, f"{type(e).__name__}: {e}"))


@app.get("/api/file/<run_id>/<name>")
def artifact(run_id, name):
    # 严格限制在 runs/<run_id>/ 目录内
    target = (RUNS / run_id).resolve()
    if ".." in run_id or not target.parent.resolve() == RUNS.resolve() or ".." in name or "/" in name:
        return "forbidden", 403
    return send_from_directory(target, name)


@app.get("/api/runs")
def runs():
    items = []
    for d in sorted(RUNS.iterdir(), reverse=True) if RUNS.exists() else []:
        if d.is_dir():
            items.append({"run_id": d.name,
                          "has_result": (d / "result.json").exists(),
                          "time": d.stat().st_mtime})
    return jsonify({"ok": True, "runs": items[:50]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    ensure_sample_data()
    print(f"具身智能实操平台：http://{args.host}:{args.port}")
    print(f"已加载 {len(REGISTRY)} 个工作项，数据目录 {core.DATA}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
