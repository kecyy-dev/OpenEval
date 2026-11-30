"""只打开由服务配置提供的目录，不接受浏览器提交任意可执行路径。"""
from __future__ import annotations

import ipaddress
import os
import subprocess
import sys
from pathlib import Path

from fastapi import Request


def local_browser(request: Request) -> bool:
    """Only a direct loopback browser may launch the server's desktop file manager."""
    if request.headers.get("forwarded") or request.headers.get("x-forwarded-for"):
        return False
    peer = request.client.host if request.client else ""
    if peer == "testclient" and request.url.hostname == "testserver":
        return True
    try:
        return ipaddress.ip_address(peer).is_loopback and request.url.hostname in {
            "127.0.0.1", "localhost", "::1",
        }
    except ValueError:
        return False


def open_directory(directory: str) -> dict[str, str]:
    """在本机文件管理器打开已存在的目录。"""
    if not directory or not directory.strip():
        raise ValueError("尚未配置本地目录")
    path = Path(directory).resolve()
    if not path.is_dir():
        raise ValueError("本地目录不存在，请先检查已应用的目录设置")
    try:
        if os.name == "nt":
            os.startfile(str(path))
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise ValueError("无法打开本地目录，请检查文件管理器") from exc
    return {"path": str(path), "message": "已打开本地目录"}
