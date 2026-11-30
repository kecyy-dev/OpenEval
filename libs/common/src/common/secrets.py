"""Authenticated encryption for recoverable service credentials."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

PREFIX = "fernet:v1:"


class SecretBox:
    def __init__(self, key_path: Path | None) -> None:
        self.path = key_path
        self._cipher: Fernet | None = None

    def _load(self, create: bool) -> Fernet:
        if self._cipher is not None:
            return self._cipher
        if self.path is None:
            self._cipher = Fernet(Fernet.generate_key())
            return self._cipher
        if not self.path.exists() and create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".secret-key-", dir=self.path.parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(Fernet.generate_key())
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    # Publish the complete key only if another worker has not done so.
                    publish = os.rename if os.name == "nt" else os.link
                    publish(name, self.path)
                except FileExistsError:
                    pass
            finally:
                Path(name).unlink(missing_ok=True)
        try:
            self._cipher = Fernet(self.path.read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError("凭据加密密钥缺失或无效，请恢复原密钥文件") from exc
        return self._cipher

    def encrypt(self, value: str) -> str:
        if not value:
            return ""
        return PREFIX + self._load(True).encrypt(value.encode()).decode()

    def decrypt(self, value: str) -> str:
        if not value.startswith(PREFIX):
            return value  # Legacy plaintext is migrated by its owning store.
        try:
            return self._load(False).decrypt(value[len(PREFIX) :].encode()).decode()
        except (InvalidToken, UnicodeError) as exc:
            raise ValueError("凭据无法解密，请确认原加密密钥文件仍然存在") from exc


def mask_secret(value: str) -> str:
    if len(value) <= 8:
        return "*" * len(value)
    return value[:4] + "*" * min(16, len(value) - 8) + value[-4:]
