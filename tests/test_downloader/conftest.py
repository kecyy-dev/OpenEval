"""下载服务测试的公共约束：**不访问外部网络**。

``huggingface_hub`` 的默认端点在本机常常可达（只是慢），一旦某个用例忘了
替换网络调用，它会真的去连 huggingface.co 并挂满超时——既拖慢套件，又让失败
原因难以定位。这里在 session 级拦下对外连接，任何漏网的调用都会立刻失败。

回环地址放行：``TestClient`` 自身通过本地 socket 与 ASGI 应用通信。
"""

from __future__ import annotations

import ipaddress
import socket

import pytest

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain", "", None}


class NetworkAccessDeniedError(RuntimeError):
    """用例试图访问外部网络。"""


def _is_loopback(host: object) -> bool:
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create = socket.create_connection

    def guard(host: object = None, *_args: object, **_kwargs: object) -> None:
        raise NetworkAccessDeniedError(
            f"下载服务测试不得访问外部网络（目标 {host}），请替换 huggingface_hub 的调用"
        )

    def connect(self, address, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(address, tuple) and _is_loopback(address[0]):
            return original_connect(self, address, *args, **kwargs)
        return guard(address)

    def connect_ex(self, address, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(address, tuple) and _is_loopback(address[0]):
            return original_connect_ex(self, address, *args, **kwargs)
        return guard(address)

    def create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
        if isinstance(address, tuple) and _is_loopback(address[0]):
            return original_create(address, *args, **kwargs)
        return guard(address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "create_connection", create_connection)
