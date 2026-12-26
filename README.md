# embodied-ai-work

具身智能算法工程师工作/学习资料库。

## 交付物

- `具身智能算法工程师工作手册.md`：完整操作手册（v1.0，2026-12-21）。覆盖岗位职责与准备工作、数据流水线、模型/算法原理（BC、VLA、Diffusion/Flow、RL）、训练流水线、推理与真机部署、仿真与 Sim2Real、评测体系、12 周路线图、故障排查与参考文献。
- `具身智能算法工程师工作手册.html`：与 Markdown 同内容的自包含交互式文档。内嵌 Three.js 与手册全文，提供 8 个可交互 3D 场景（流水线总览、遥操作采集、VLA 架构、扩散/Flow 去噪、训练损失地形、推理双闭环、Sim2Real、评测置信区间），支持播放/暂停、进度拖动、步骤定位、拖拽旋转与滚轮缩放。

## 使用说明

- 直接用浏览器打开 `具身智能算法工程师工作手册.html` 即可离线运行（Three.js 已内嵌，无需联网）。
- 文档中的延迟、成功率、随机化范围等均为论文/平台典型值，真机操作必须独立做安全设计与本机复测。

## 实操平台（frontend / backend / data）

一个可在网页上逐项执行具身智能工作的演示环境。所有作业由后端 Python 真实计算，非静态展示。

### 启动

```bash
cd /Users/apple/Desktop/gh_work/embodied-ai-work
./start.sh
# 浏览器打开 http://127.0.0.1:8000
```

使用系统 `~/.local/bin/python3.11`（不新建虚拟环境）；可设 `PORT=8080 ./start.sh` 改端口。依赖以本机已验证版本为准，见 `backend/requirements.txt`。

### 目录

```
frontend/index.html        操作台单页：作业导航、动态参数表单、结果表格/图表/日志/产物、双模式切换
backend/app.py             Flask API：/api/jobs、/api/jobs/<id>/run、/api/file/...
backend/core.py            作业注册表、运行上下文、暗色图表样式、说明字段合并与一致性校验
backend/job_docs.py        24 个作业的本环节说明（关注点/核心计算图/核心公式/原理说明）
backend/export_static.py   导出 GitHub Pages 静态站点（真实跑完全部作业并改写为相对路径）
backend/data_gen.py        样例数据生成（幂等，v1，seed=2026）
backend/jobs_data.py       数据线作业
backend/jobs_train.py      模型线作业
backend/jobs_deploy.py     推理/部署线作业
backend/jobs_sim.py        仿真/评测/工程闭环作业
.github/workflows/pages.yml  GitHub Actions：CI 真算 24 项并发布到 GitHub Pages
data/raw/                  样例数据（轨迹 NPZ、成功标签、RL 转移、sim/real 轨迹、量化校准、失败日志）
data/generated/            作业产物（清洗数据、LeRobot v3 风格目录）
data/runs/<run_id>/        每次运行的参数、日志、表格、图表、checkpoint
docs/                      导出生成的静态站点（由 Actions 现场构建，不入库）
```

`data/` 由 `backend/data_gen.py` 与各作业自动生成，`docs/` 由 `backend/export_static.py` 生成，两者均在 `.gitignore` 中排除、不入库；换机器后首次执行 `./start.sh` 会按需重建 v1（seed=2026）样例数据，无需手工拷贝。`.workbuddy/`、缓存、日志等本地状态同样不入库。

### 已实现工作项（24 项，全部验证通过）

| 分组 | 工作项 |
|---|---|
| 数据与标注 | 样例数据总览与生成、数据质量审计、清洗（静止段/平滑/异常值）、归一化统计与往返验证、NPZ→LeRobot v3 风格格式转换、多源加权混合 |
| 模型与训练 | VLA 架构探针、ACT 式 chunk 回归训练、Diffusion Policy 训练 + DDIM 采样、Flow Matching 训练 + Euler/Heun 积分、AWAC 离线 RL、成功检测器、PBRS 奖励塑形 |
| 推理与部署 | 推理流水线逐步耗时追踪、Temporal Ensembling、双频控制闭环仿真、安全层故障注入、FP32/INT8/INT4 量化基准 |
| 仿真与评测 | 域随机化迁移实验、系统辨识、成功率与 95% 置信区间、多 Benchmark 策略对比 |
| 工程闭环 | 可复现实验 manifest、失败案例 Pareto 归因 |

操作台支持：单作业参数配置与执行、按注册表顺序运行全部作业（当前 24 项，数量由后端动态返回）、结果分栏（概览/表格/图表/日志/产物）、产物文件查看与下载链接。每次运行独立目录，便于回滚与审计。

### 每个作业的本环节说明（2026-12-26 新增）

- 选中任一作业后，顶部展示该作业专属的「本环节说明」卡片（可折叠），包含四部分：**本环节要关注的点**、**核心计算图**、**核心公式**、**原理说明**；卡片底部保留通用说明（后端 Python 真实计算、`data/raw/`、`data/runs/<run_id>/`）。
- 说明内容以结构化元数据集中定义在 `backend/job_docs.py`，按作业 ID 与 `backend/jobs_*.py` 的真实实现一一对应；`core.Job.schema()` 将其作为 `doc` 字段合并进 `/api/jobs`，前端动态渲染，不硬编码任何作业文案。
- 启动时 `core.check_docs()` 校验 24 个作业是否都有完整的 `focus / graph / formulas / principle`，缺失会在 stderr 打印警告；`/api/health` 返回 `docs` 与 `docs_complete` 供核对。**新增或修改作业时须同步更新 `backend/job_docs.py` 与本 README。**

### GitHub Pages 展示（2026-12-26 新增，A+B 双模式）

GitHub Pages 只托管静态文件，不能运行 Flask/Python。因此前端保持**单份代码**，支持两种数据源：

- **静态快照模式（Pages 默认）**：`.github/workflows/pages.yml` 在 push 到 `main`/`master` 或手动触发时，于 Ubuntu 22.04 + Python 3.11 上 `pip install -r backend/requirements.txt`，再执行 `python backend/export_static.py --out docs`。导出脚本通过 Flask `test_client` 真实运行全部 24 个作业，把 `index.html`（注入 `window.EMBODIED_STATIC=true`）、`site.json`、各次运行的 `runs/<run_id>/`（参数/日志/表格/图表/产物）与理论手册复制到 `docs/`，产物 URL 全部改写为相对路径，最后交给 `actions/deploy-pages` 发布。访客点开任一作业即可查看真实计算得到的概览/表格/图表/日志/产物，但**不能改参数重算**（页面明确标注「静态快照」）。
- **实时计算模式（可选）**：Pages 页面顶部点「连接实时后端」，填入公网可访问的 Flask 后端地址（HTTPS，需允许 CORS；`app.py` 已开启 `Access-Control-Allow-Origin: *`），即可切回在线改参数真实重算，地址保存在浏览器 `localStorage`。本地 `./start.sh` 打开时默认即为实时计算模式。
- 用户需在仓库 **Settings → Pages → Build and deployment → Source 选 GitHub Actions** 后首次推送/手动运行工作流即可上线；无需把 `docs/` 提交入库。

本地手动生成静态站点预览：

```bash
~/.local/bin/python3.11 backend/export_static.py --out docs
python3 -m http.server 8089 -d docs   # 打开 http://127.0.0.1:8089
```

**状态**：已实现并验证（2026-12-21，2026-12-26 增补逐作业说明与 GitHub Pages 双模式）。24 项作业在进程中及静态导出中均全部执行成功（24/24）；HTTP API、前端页面与静态产物相对链接经冒烟测试无错误。本环境是教学/演示用小规模实现，不接入真实机器人与真实大模型权重；`benchmark_compare` 以论文典型成功率为参数做真实二项抽样统计，不运行真实仿真器（已在对应环节原理说明中标明）。

### 文档与实现一致性核对

- `具身智能算法工程师工作手册.md` / `.html` 描述**行业完整实践**；本目录的前端 + 后端是可运行的**教学/演示子集**，两者定位不同，实操项以本节注册表为准。
- 以代码为唯一事实源核对（启动服务后执行）：

```bash
curl -s http://127.0.0.1:8000/api/jobs | python3 -c \
  'import json,sys;d=json.load(sys.stdin);print(len(d["jobs"]),d["groups"],sum(1 for j in d["jobs"] if j.get("doc")))'
# 期望：24 ['数据与标注', '模型与训练', '推理与部署', '仿真与评测', '工程闭环'] 24
curl -s http://127.0.0.1:8000/api/health
# 期望：docs_complete = true，docs = jobs = 24
```

- 作业 ID、分组、标题均由 `backend/core.py` 的 `REGISTRY` 定义，前端导航与批量运行直接从 `/api/jobs`（静态模式为 `docs/site.json`）读取，不硬编码；增删作业后前端自动同步，只需同步更新上表与数量。
- 静态导出产物与注册表的一致性：`docs/site.json` 中的 `jobs` 与 `results` 应一一对应（24/24），且每个 `result.json` 的 `figures[].url`、`files[].url` 均指向 `docs/runs/<run_id>/` 下实际存在的文件；CI 每次构建都会重新真算并覆盖，不存在陈旧快照。
- 每次功能变更须同步更新本 README 的「已实现工作项」表与数量，以及手册/演示中对应说明，避免出现文档与代码脱节。
