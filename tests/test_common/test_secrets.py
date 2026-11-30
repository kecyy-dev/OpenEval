from pathlib import Path

import pytest
from common.secrets import PREFIX, SecretBox, mask_secret


def test_encrypt_restart_tampering_and_missing_key(tmp_path: Path):
    key = tmp_path / "credential.key"
    secret = "test-secret-with-prefix-and-suffix"
    encrypted = SecretBox(key).encrypt(secret)
    assert encrypted.startswith(PREFIX) and secret not in encrypted
    assert SecretBox(key).decrypt(encrypted) == secret
    assert len(key.read_bytes()) == 44
    with pytest.raises(ValueError):
        SecretBox(key).decrypt(encrypted[:-5] + "xxxxx")
    key.unlink()
    with pytest.raises(ValueError):
        SecretBox(key).decrypt(encrypted)
    assert not key.exists()


def test_mask_never_reveals_short_secret():
    assert mask_secret("short") == "*****"
    assert mask_secret("prefix-middle-suffix") == "pref************ffix"


def test_empty_credentials_do_not_create_key(tmp_path: Path):
    key = tmp_path / "empty.key"
    assert SecretBox(key).encrypt("") == ""
    assert not key.exists()
