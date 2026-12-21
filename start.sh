#!/bin/bash
# 具身智能实操平台启动脚本（使用系统 python3.11，不新建虚拟环境）
set -e
cd "$(dirname "$0")"

PY="$HOME/.local/bin/python3.11"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3.11 || command -v python3)"
fi

PORT="${PORT:-8000}"
echo "==> 使用解释器: $PY"
echo "==> 打开浏览器: http://127.0.0.1:$PORT"
exec "$PY" backend/app.py --port "$PORT"
