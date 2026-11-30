#!/usr/bin/env bash
# ==========================================================
# OpenEval 启动脚本 (Linux / macOS)
#
#   ./start.sh            启动全部子系统
#   ./start.sh --webui    仅启动 WebUI (20080)
#   ./start.sh --llm      仅启动模型服务 (20001)
#   ./start.sh --eval     仅启动评测服务 (20002)
#   ./start.sh --dl       仅启动下载服务 (20003)
#
# 参数会原样传给 `uv run openeval`，可用组合。
# ==========================================================

set -euo pipefail

# 切到脚本所在目录（仓库根），保证 uv 能找到 pyproject.toml
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] 未找到 uv，请先安装：https://docs.astral.sh/uv/" >&2
    exit 1
fi

# 端口向导先于服务进程运行，后续进程统一读取保存的配置。
uv run --frozen --all-packages python -m common.ports "$@"
args=()
for arg in "$@"; do
    [[ "$arg" == "--ports" ]] || args+=("$arg")
done
set -- "${args[@]}"

echo "[INFO] 启动 OpenEval ..."
echo "[INFO] 参数：${*:-（无）}"
echo ""

# 首次运行时 uv 会自动创建虚拟环境并安装 workspace 成员
uv run --frozen --all-packages python scripts/ensure_frontend.py "$@"
exec uv run --frozen --all-packages openeval "$@"
