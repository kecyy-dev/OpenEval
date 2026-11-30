"""WebUI SPA 静态托管的路径安全与 CORS 策略测试。"""

from __future__ import annotations

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient


@pytest.fixture
def dist_dir(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    (dist / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOP-SECRET", encoding="utf-8")
    return dist


@pytest.fixture
def spa_client(dist_dir, monkeypatch):
    from webui.config import settings
    from webui.server import create_app

    monkeypatch.setattr(settings, "frontend_dist", str(dist_dir))
    with TestClient(create_app()) as c:
        yield c


class TestSpaFallback:
    def test_serves_index(self, spa_client: TestClient) -> None:
        resp = spa_client.get("/")
        assert resp.status_code == 200
        assert "ok" in resp.text

    def test_serves_asset(self, spa_client: TestClient) -> None:
        resp = spa_client.get("/app.js")
        assert resp.status_code == 200
        assert "console.log" in resp.text

    def test_unknown_route_falls_back_to_index(self, spa_client: TestClient) -> None:
        resp = spa_client.get("/models")
        assert resp.status_code == 200
        assert "ok" in resp.text

    def test_api_path_is_not_shadowed(self, spa_client: TestClient) -> None:
        assert spa_client.get("/api/does-not-exist").status_code == 404


class TestPathTraversal:
    @pytest.mark.parametrize(
        "target",
        [
            "/../secret.txt",
            "/../../secret.txt",
            "/%2e%2e/secret.txt",
            "/..%2fsecret.txt",
            "/assets/../../secret.txt",
        ],
    )
    def test_escaping_dist_is_rejected(self, spa_client: TestClient, target: str) -> None:
        resp = spa_client.get(target)
        assert "TOP-SECRET" not in resp.text
        assert resp.status_code in (200, 404)


class TestCorsPolicy:
    @staticmethod
    def _cors_kwargs():
        from webui.server import create_app

        app = create_app()
        middleware = next(m for m in app.user_middleware if m.cls is CORSMiddleware)
        return middleware.kwargs

    def test_credentials_are_disabled(self) -> None:
        assert self._cors_kwargs()["allow_credentials"] is False

    def test_origins_are_localhost_only(self) -> None:
        origins = self._cors_kwargs()["allow_origins"]
        assert "*" not in origins
        assert all("localhost" in o or "127.0.0.1" in o for o in origins)

    def test_methods_are_restricted(self) -> None:
        methods = self._cors_kwargs()["allow_methods"]
        # DELETE 供 /api/tasks/{id} 删除任务用；不允许 PUT/PATCH。
        assert methods == ["GET", "POST", "DELETE", "OPTIONS"]


class TestMissingFrontend:
    def test_root_explains_how_to_build(self, tmp_path, monkeypatch) -> None:
        from webui.config import settings
        from webui.server import create_app

        monkeypatch.setattr(settings, "frontend_dist", str(tmp_path / "absent"))
        with TestClient(create_app()) as c:
            resp = c.get("/")
        assert resp.status_code == 200
        assert "Frontend not built" in resp.text
