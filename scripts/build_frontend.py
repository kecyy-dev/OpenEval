"""构建 WebUI 前端产物（等价于在 apps/webui/frontend 下执行 npm run build）。"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from common.registry import repo_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 WebUI 前端")
    parser.add_argument("--skip-install", action="store_true", help="跳过 npm install")
    args = parser.parse_args(argv)

    frontend = repo_root() / "apps" / "webui" / "frontend"
    if not (frontend / "package.json").is_file():
        print(f"错误：找不到 {frontend / 'package.json'}", file=sys.stderr)
        return 1

    npm = shutil.which("npm")
    if npm is None:
        print("错误：未找到 npm，请先安装 Node.js。", file=sys.stderr)
        return 1

    if not args.skip_install and not (frontend / "node_modules").is_dir():
        print("安装前端依赖 ...")
        if subprocess.run([npm, "install"], cwd=frontend, check=False).returncode != 0:
            return 1

    print("构建前端产物 ...")
    result = subprocess.run([npm, "run", "build"], cwd=frontend, check=False)
    if result.returncode == 0:
        print(f"完成：{frontend / 'dist'}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
