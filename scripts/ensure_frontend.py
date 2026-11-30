"""启动前检查前端：首次启动或源码变化时构建，未变化直接复用。"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path


def source_digest(frontend: Path) -> str:
    digest = hashlib.sha256()
    files = [*frontend.joinpath("src").rglob("*"), *frontend.glob("*.json"),
             *frontend.glob("vite.config.*"), frontend / "index.html"]
    for path in sorted(set(files)):
        if path.is_file():
            digest.update(path.relative_to(frontend).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def ensure_frontend(frontend: Path) -> None:
    stamp = frontend / "dist/.source-sha256"
    expected = source_digest(frontend)
    if (frontend.joinpath("dist/index.html").is_file() and stamp.is_file()
            and stamp.read_text().strip() == expected and any(frontend.glob("dist/assets/*.js"))):
        print("[frontend] Build is up to date.", flush=True)
        return
    node, npm = shutil.which("node"), shutil.which("npm")
    if not node:
        raise RuntimeError("Frontend build needs Node.js. Please install the Node.js LTS runtime.")
    if not frontend.joinpath("node_modules/vite/bin/vite.js").is_file():
        if not npm:
            raise RuntimeError("Missing frontend dependencies. Please install npm with Node.js.")
        subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=frontend, check=True)
    print("[frontend] Source changed or build missing; building...", flush=True)
    subprocess.run([node, "node_modules/vue-tsc/bin/vue-tsc.js", "-b"], cwd=frontend, check=True)
    subprocess.run([node, "node_modules/vite/bin/vite.js", "build"], cwd=frontend, check=True)
    stamp.write_text(expected, encoding="utf-8")


def main() -> int:
    args = sys.argv[1:]
    if args and "--webui" not in args:
        return 0
    try:
        ensure_frontend(Path(__file__).resolve().parents[1] / "apps/webui/frontend")
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[frontend] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
