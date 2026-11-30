"""守护进程：启动、监控并自动重启 OpenEval 子系统。

命令实现位于 ``daemon.cli``，入口点 ``daemon.cli:main``。
"""

from .main import DaemonProcess

__all__ = ["DaemonProcess"]
