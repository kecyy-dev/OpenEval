"""运行期设置的落盘存储。

服务把设置放在进程内存里（`Settings` 单例）会随重启丢失：用户在 WebUI 里
改的下载目录下次启动就没了。这里用一个 JSON 文件补上持久化，只存"UI 可调、
且跨机器仍然成立"的字段。

优先级：代码默认值 < 本文件 < 环境变量 / ``.env``。
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class StateStore:
    """扁平 KV 的 JSON 存储，写入走临时文件 + 原子替换。

    读侧对缺失/损坏的文件一律降级为空字典，写侧失败只记日志——持久化是增强，
    不该让请求失败。
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> dict[str, Any]:
        """读取全部设置；文件缺失或损坏时返回空字典，不阻塞启动。"""
        try:
            raw = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            logger.warning("读取运行期设置失败 %s：%s", self._path, exc)
            return {}
        try:
            data = json.loads(raw)
        except ValueError as exc:
            logger.warning("运行期设置文件格式非法 %s：%s", self._path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def get(self, key: str) -> Any | None:
        return self.load().get(key)

    def save(self, values: dict[str, Any]) -> None:
        """整体覆盖写入。失败只记日志——持久化不该让请求失败。"""
        payload = json.dumps(values, ensure_ascii=False, indent=2, sort_keys=True)
        tmp_name: str | None = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=self._path.name,
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_name = handle.name
                handle.write(payload)
            os.replace(tmp_name, self._path)
        except OSError as exc:
            logger.warning("写入运行期设置失败 %s：%s", self._path, exc)
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    def set(self, key: str, value: Any) -> None:
        values = self.load()
        values[key] = value
        self.save(values)

    def remove(self, key: str) -> None:
        values = self.load()
        if key in values:
            del values[key]
            self.save(values)


__all__ = ["StateStore"]
