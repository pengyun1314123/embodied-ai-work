"""把 24 个作业的真实计算结果导出为 GitHub Pages 可用的纯静态站点。

用法：
    ~/.local/bin/python3.11 backend/export_static.py [--out docs]

导出内容（默认到项目根 docs/）：
    index.html       由 frontend/index.html 注入 window.EMBODIED_STATIC=true 生成
    site.json        /api/jobs 元数据 + 每个作业预计算结果的相对路径
    runs/<run_id>/   每次运行的 params.json / run.log / result.json / 图表 / 表格 / 产物
    具身智能算法工程师工作手册.html  复制自项目根，供「查看理论手册」链接使用

所有结果均由后端 Python 真实计算（复用 Flask test_client 调用 /api/jobs/<id>/run），
仅把产物改写为相对路径，不引入任何模拟数据。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import app as flask_app  # 触发全部作业注册 + 说明一致性校验
import core
from data_gen import ensure_sample_data

ROOT = core.ROOT
MANUAL = "具身智能算法工程师工作手册.html"


def _rel_url(url: str, run_id: str) -> str:
    """把 /api/file/<run_id>/<name> 转成静态站点相对路径 runs/<run_id>/<name>。"""
    prefix = f"/api/file/{run_id}/"
    if url.startswith(prefix):
        return "runs/" + run_id + "/" + url[len(prefix):]
    return url


def export(out: Path) -> int:
    out = out.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "runs").mkdir(parents=True, exist_ok=True)

    ensure_sample_data()
    client = flask_app.app.test_client()

    meta = client.get("/api/jobs").get_json()
    if not meta.get("ok"):
        raise RuntimeError("/api/jobs 失败")
    jobs = meta["jobs"]
    missing, extra = core.check_docs()
    if missing or extra:
        print(f"警告：作业说明与注册表不一致 缺失={missing} 多余={extra}", file=sys.stderr)

    results = {}
    failed = []
    t0 = time.time()
    for j in jobs:
        jid = j["id"]
        r = client.post(f"/api/jobs/{jid}/run", json={}).get_json()
        if not r.get("ok"):
            failed.append((jid, r.get("error")))
            print(f"✗ {jid}: {r.get('error')}", file=sys.stderr)
            continue
        run_id = r["run_id"]
        src = core.RUNS / run_id
        dst = out / "runs" / run_id
        shutil.copytree(src, dst)

        # 结果内所有产物 URL 改为相对路径，便于纯静态打开
        r["result_url"] = f"runs/{run_id}/result.json"
        for f in r.get("figures", []):
            f["url"] = _rel_url(f["url"], run_id)
        for f in r.get("files", []):
            f["url"] = _rel_url(f["url"], run_id)
        (dst / "result.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        results[jid] = r["result_url"]
        print(f"✓ {jid} -> {run_id}")

    site = {
        "ok": True,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_version": meta["data_version"],
        "groups": meta["groups"],
        "jobs": jobs,
        "results": results,
    }
    (out / "site.json").write_text(
        json.dumps(site, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # 生成静态首页：注入静态模式标记，修正手册与静态资源相对路径
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    html = html.replace("</head>",
                        "<script>window.EMBODIED_STATIC=true;</script>\n</head>", 1)
    html = html.replace("../" + MANUAL, "./" + MANUAL)
    (out / "index.html").write_text(html, encoding="utf-8")

    manual_src = ROOT / MANUAL
    if manual_src.exists():
        shutil.copy2(manual_src, out / MANUAL)

    print(f"\n静态站点已生成：{out}（{len(results)}/{len(jobs)} 作业，耗时 {time.time()-t0:.1f}s）")
    if failed:
        print(f"失败 {len(failed)} 项：{failed}", file=sys.stderr)
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description="导出 GitHub Pages 静态站点")
    ap.add_argument("--out", default=str(ROOT / "docs"), help="输出目录（默认项目根 docs/）")
    args = ap.parse_args()
    sys.exit(export(Path(args.out)))


if __name__ == "__main__":
    main()
