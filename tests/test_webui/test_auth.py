from __future__ import annotations

import sqlite3
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from webui.auth import COOKIE, AuthStore
from webui.server import create_app

PASSWORD = "isolated-test-password-123"


@pytest.mark.parametrize('path', ['/api/models/open-directory',
                                  '/api/evaluators/datasets/open-directory'])
def test_remote_cannot_launch_file_manager_but_can_browse(path, tmp_path):
    with TestClient(create_app(), base_url='http://server.example',
                    client=('192.0.2.10',12345)) as client:
        assert client.get('/api/auth/status').json()['local_browser'] is False
        assert client.post(path).status_code == 403
        with patch('webui.routers.models.service.browse_directory',
                   new_callable=AsyncMock, return_value=[]) as browse:
            response = client.get('/api/models/browse', params={'path':''})
            assert response.status_code == 200
            browse.assert_awaited_once()


def enable(client):
    result = client.post(
        "/api/auth/settings",
        json={
            "enabled": True,
            "username": "test_admin",
            "new_password": PASSWORD,
        },
    )
    assert result.status_code == 200


def test_default_open_and_random_initial_credentials_once(client):
    status = client.get("/api/auth/status").json()
    assert status["enabled"] is False
    assert status["username"].startswith("user_")
    first = client.post("/api/auth/initial-credentials").json()["credentials"]
    assert first["username"] == status["username"]
    assert len(first["password"]) >= 24
    assert client.post("/api/auth/initial-credentials").json()["credentials"] is None
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/auth/login", json=first).status_code == 200


def test_only_password_digest_persisted(client):
    secret = client.post("/api/auth/initial-credentials").json()["credentials"]["password"]
    from webui.config import settings

    with sqlite3.connect(settings.auth_db) as db:
        row = db.execute("SELECT * FROM account").fetchone()
        assert secret not in str(row)
        assert len(row[-1]) == 64


def test_protection_blocks_all_management_routes_and_redirects_pages(client):
    enable(client)
    client.cookies.clear()
    for path in [
        "/api/tasks",
        "/api/services",
        "/api/models/public-api",
        "/api/docs",
        "/api/auth/initial-credentials",
        "/openapi.json",
    ]:
        assert client.get(path).status_code == 401
    with patch("webui.routers.models.service.unload_model", new_callable=AsyncMock) as unload:
        assert client.post("/api/models/unload").status_code == 401
        unload.assert_not_called()
    page = client.get("/datasets", follow_redirects=False)
    assert page.status_code == 303
    assert page.headers["location"].startswith("/login?next=")
    assert client.get("/api/auth/status").json()["username"] == ""
    assert client.get("/api/health").status_code == 200


def test_login_cookie_logout_and_no_cache(client):
    enable(client)
    client.cookies.clear()
    result = client.post("/api/auth/login", json={"username": "test_admin", "password": PASSWORD})
    assert result.status_code == 200
    cookie = result.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert "no-store" == result.headers["cache-control"]
    assert client.get("/api/auth/status").json()["authenticated"] is True
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/status").json()["authenticated"] is False


def test_wrong_password_throttled(client):
    enable(client)
    client.cookies.clear()
    for _ in range(5):
        assert (
            client.post(
                "/api/auth/login",
                json={
                    "username": "test_admin",
                    "password": "wrong",
                },
            ).status_code
            == 401
        )
    assert (
        client.post(
            "/api/auth/login",
            json={
                "username": "test_admin",
                "password": PASSWORD,
            },
        ).status_code
        == 429
    )


def test_password_change_revokes_other_sessions_and_requires_current_password(client):
    enable(client)
    first = client.cookies.get(COOKIE)
    assert (
        client.post(
            "/api/auth/login",
            json={
                "username": "test_admin",
                "password": PASSWORD,
            },
        ).status_code
        == 200
    )
    body = {"enabled": True, "username": "renamed_admin", "new_password": PASSWORD + "new"}
    assert client.post("/api/auth/settings", json=body).status_code == 403
    result = client.post("/api/auth/settings", json={**body, "current_password": PASSWORD})
    assert result.status_code == 200
    assert client.get("/api/auth/status").json()["authenticated"] is True
    fresh = client.cookies.get(COOKIE)
    assert fresh != first
    client.cookies.clear()
    client.cookies.set(COOKIE, first)
    assert client.get("/api/auth/status").json()["authenticated"] is False
    assert (
        client.post(
            "/api/auth/login",
            json={
                "username": "renamed_admin",
                "password": PASSWORD + "new",
            },
        ).status_code
        == 200
    )


def test_disable_needs_current_password_then_allows_direct_access(client):
    enable(client)
    body = {"enabled": False, "username": "test_admin"}
    assert client.post("/api/auth/settings", json=body).status_code == 403
    assert (
        client.post("/api/auth/settings", json={**body, "current_password": PASSWORD}).status_code
        == 200
    )
    client.cookies.clear()
    assert client.get("/api/auth/status").json()["enabled"] is False
    assert client.get("/api/services").status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://untrusted.invalid"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Origin": "http://["},
    ],
)
def test_reject_cross_origin_mutations_even_when_disabled(client, headers):
    with patch("webui.routers.models.service.unload_model", new_callable=AsyncMock) as unload:
        assert client.post("/api/models/unload", headers=headers).status_code == 403
        unload.assert_not_called()
    assert client.post("/api/auth/initial-credentials", headers=headers).status_code == 403


def test_same_origin_and_dev_proxy_allowed(client):
    for origin in ["http://testserver", "http://127.0.0.1:25173"]:
        assert (
            client.post("/api/auth/initial-credentials", headers={"Origin": origin}).status_code
            == 200
        )


def test_initial_enable_requires_known_password_or_new_password(client):
    credentials = client.post("/api/auth/initial-credentials").json()["credentials"]
    body = {"enabled": True, "username": credentials["username"]}
    assert client.post("/api/auth/settings", json=body).status_code == 403
    assert (
        client.post(
            "/api/auth/settings",
            json={
                **body,
                "current_password": credentials["password"],
            },
        ).status_code
        == 200
    )


def test_settings_and_sessions_survive_new_store(client):
    enable(client)
    from pathlib import Path

    from webui.config import settings

    store = AuthStore(Path(settings.auth_db))
    state = store.status(client.cookies.get(COOKIE))
    assert state["enabled"] and state["authenticated"]
    assert state["username"] == "test_admin"
    with pytest.raises(HTTPException) as rejected:
        store.initial_credentials()
    assert rejected.value.status_code == 403


def test_expired_session_rejected(client):
    enable(client)
    from webui.config import settings

    with sqlite3.connect(settings.auth_db) as db:
        db.execute("UPDATE session SET expires=0")
    assert client.get("/api/auth/status").json()["authenticated"] is False
    assert client.get("/api/services").status_code == 401


def test_auth_body_limit_and_short_password(client):
    assert client.post("/api/auth/login", content=b"x" * 16385).status_code == 413
    assert (
        client.post(
            "/api/auth/settings",
            json={
                "enabled": True,
                "username": "test_admin",
                "new_password": "short",
            },
        ).status_code
        == 422
    )


def test_https_secure_cookie(tmp_path):
    with TestClient(create_app(), base_url="https://testserver") as client:
        enable(client)
        result = client.post(
            "/api/auth/login", json={"username": "test_admin", "password": PASSWORD}
        )
        assert "Secure" in result.headers["set-cookie"]
