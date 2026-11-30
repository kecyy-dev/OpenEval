"""Optional single-account WebUI authentication, separate from model API keys."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .services.local_directories import local_browser

COOKIE = "ope_session"
SESSION_SECONDS = 12 * 60 * 60


def password_hash(password: str, salt: str) -> str:
    return hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=16384, r=8, p=1, dklen=32
    ).hex()


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SettingsBody(BaseModel):
    enabled: bool
    username: str = Field(pattern=r"^[A-Za-z0-9_.@-]{3,64}$")
    new_password: str = Field(default="", max_length=256)
    current_password: str = Field(default="", max_length=256)


class AuthStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._ready = False
        self._initial: dict[str, str] | None = None

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if not self._ready:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive, owner-only creation where the OS supports POSIX modes.
                try:
                    import os

                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    os.close(fd)
                except FileExistsError:
                    pass
                with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY, "
                        "enabled INTEGER NOT NULL, username TEXT NOT NULL, "
                        "salt TEXT NOT NULL, password_hash TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS session (digest TEXT PRIMARY KEY, "
                        "expires REAL NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS failure (peer TEXT NOT NULL, "
                        "created REAL NOT NULL)"
                    )
                    db.execute("BEGIN IMMEDIATE")
                    if db.execute("SELECT 1 FROM account WHERE id=1").fetchone() is None:
                        username = "user_" + secrets.token_hex(4)
                        password = secrets.token_urlsafe(24)
                        salt = secrets.token_hex(16)
                        db.execute(
                            "INSERT INTO account VALUES (1,0,?,?,?)",
                            (username, salt, password_hash(password, salt)),
                        )
                        self._initial = {"username": username, "password": password}
                self._ready = True
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            yield db

    @staticmethod
    def _account(db: sqlite3.Connection) -> tuple[Any, ...]:
        return db.execute(
            "SELECT enabled,username,salt,password_hash FROM account WHERE id=1"
        ).fetchone()

    @staticmethod
    def _valid(row: tuple[Any, ...], password: str) -> bool:
        return hmac.compare_digest(password_hash(password, row[2]), row[3])

    @staticmethod
    def _authenticated(db: sqlite3.Connection, token: str) -> bool:
        if not token or len(token) > 128:
            return False
        return (
            db.execute(
                "SELECT 1 FROM session WHERE digest=? AND expires>?",
                (hashlib.sha256(token.encode()).hexdigest(), time.time()),
            ).fetchone()
            is not None
        )

    def status(self, token: str) -> dict[str, Any]:
        with self.connect() as db:
            row = self._account(db)
            authenticated = self._authenticated(db, token)
        return {
            "enabled": bool(row[0]),
            "authenticated": authenticated,
            "username": row[1] if authenticated or not row[0] else "",
        }

    def initial_credentials(self) -> dict[str, str] | None:
        with self.connect() as db:
            if self._account(db)[0]:
                raise HTTPException(403, "登录保护已开启，不提供初始凭据")
        with self._lock:
            result, self._initial = self._initial, None
        return result

    @staticmethod
    def _issue(db: sqlite3.Connection) -> str:
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM session WHERE expires<=?", (time.time(),))
        db.execute(
            "INSERT INTO session VALUES (?,?)",
            (hashlib.sha256(token.encode()).hexdigest(), time.time() + SESSION_SECONDS),
        )
        return token

    def login(self, username: str, password: str, peer: str) -> str:
        rejected = False
        token = ""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM failure WHERE created<?", (time.time() - 300,))
            count = db.execute("SELECT COUNT(*) FROM failure WHERE peer=?", (peer,)).fetchone()[0]
            if count >= 5:
                raise HTTPException(429, "登录失败次数过多，请在 5 分钟后重试")
            row = self._account(db)
            valid = self._valid(row, password)
            if not hmac.compare_digest(username.encode(), row[1].encode()) or not valid:
                db.execute("INSERT INTO failure VALUES (?,?)", (peer, time.time()))
                rejected = True
            else:
                db.execute("DELETE FROM failure WHERE peer=?", (peer,))
                token = self._issue(db)
        if rejected:
            raise HTTPException(401, "用户名或密码不正确")
        return token

    def update(self, body: SettingsBody, token: str) -> str:
        if body.new_password and len(body.new_password) < 12:
            raise HTTPException(422, "新密码至少需要 12 个字符")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self._account(db)
            if row[0] and not self._authenticated(db, token):
                raise HTTPException(401, "请先登录")
            if (row[0] or (body.enabled and not body.new_password)) and not self._valid(
                row, body.current_password
            ):
                raise HTTPException(403, "当前密码不正确")
            salt = secrets.token_hex(16) if body.new_password else row[2]
            digest = password_hash(body.new_password, salt) if body.new_password else row[3]
            db.execute(
                "UPDATE account SET enabled=?,username=?,salt=?,password_hash=? WHERE id=1",
                (body.enabled, body.username, salt, digest),
            )
            db.execute("DELETE FROM session")
            db.execute("DELETE FROM failure")
            fresh = self._issue(db) if body.enabled else ""
        with self._lock:
            self._initial = None
        return fresh

    def logout(self, token: str) -> None:
        with self.connect() as db:
            db.execute(
                "DELETE FROM session WHERE digest=?", (hashlib.sha256(token.encode()).hexdigest(),)
            )


def install_auth(app: Any, path: Path) -> None:
    store = AuthStore(path)
    app.state.auth = store
    router = APIRouter(prefix="/api/auth", tags=["auth"])

    def cookie(response: Response, token: str, request: Request) -> None:
        if token:
            response.set_cookie(
                COOKIE,
                token,
                max_age=SESSION_SECONDS,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="strict",
                path="/",
            )
        else:
            response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict")

    @app.middleware("http")
    async def access_control(request: Request, call_next: Any) -> Response:
        route = request.url.path
        # Reject browser cross-origin writes even while optional login is disabled.
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            try:
                origin_url = urlsplit(origin or "")
            except ValueError:
                return JSONResponse({"detail": "请求来源不正确"}, status_code=403)
            own_origin = (request.url.scheme, request.url.netloc)
            dev_origin = origin in {"http://127.0.0.1:25173", "http://localhost:25173"}
            if (
                origin is not None
                and (origin_url.scheme, origin_url.netloc) != own_origin
                and not dev_origin
            ) or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "不允许跨来源修改 WebUI"}, status_code=403)
            if route.startswith("/api/auth/"):
                raw = bytearray()
                async for chunk in request.stream():
                    raw.extend(chunk)
                    if len(raw) > 16384:
                        return JSONResponse({"detail": "请求体过大"}, status_code=413)
                request._body = bytes(raw)
        state = await run_in_threadpool(store.status, request.cookies.get(COOKIE, ""))
        public = route in {"/api/auth/status", "/api/auth/login", "/api/health", "/login"}
        asset = route.startswith("/assets/") or route == "/favicon.ico"
        if state["enabled"] and not state["authenticated"] and not public and not asset:
            if route.startswith("/api/") or route in {"/openapi.json", "/docs", "/redoc"}:
                return JSONResponse({"detail": "请先登录"}, status_code=401)
            return RedirectResponse("/login?next=" + quote(route, safe=""), status_code=303)
        if (
            route in {"/api/models/open-directory", "/api/evaluators/datasets/open-directory"}
            and request.method == "POST"
            and not local_browser(request)
        ):
            return JSONResponse(
                {"detail": "远程访问不能打开服务器文件管理器，请使用网页浏览目录"}, status_code=403
            )
        response = await call_next(request)
        if route.startswith("/api/") or (state["enabled"] and not asset):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @router.get("/status")
    async def status(request: Request) -> dict[str, Any]:
        state = await run_in_threadpool(store.status, request.cookies.get(COOKIE, ""))
        return state | {"local_browser": local_browser(request)}

    @router.post("/initial-credentials")
    async def initial() -> dict[str, Any]:
        return {"credentials": await run_in_threadpool(store.initial_credentials)}

    @router.post("/login")
    async def login(body: LoginBody, request: Request, response: Response) -> dict[str, bool]:
        peer = request.client.host if request.client else "unknown"
        token = await run_in_threadpool(store.login, body.username, body.password, peer)
        cookie(response, token, request)
        return {"ok": True}

    @router.post("/logout")
    async def logout(request: Request, response: Response) -> dict[str, bool]:
        await run_in_threadpool(store.logout, request.cookies.get(COOKIE, ""))
        cookie(response, "", request)
        return {"ok": True}

    @router.post("/settings")
    async def update(body: SettingsBody, request: Request, response: Response) -> dict[str, bool]:
        token = await run_in_threadpool(store.update, body, request.cookies.get(COOKIE, ""))
        cookie(response, token, request)
        return {"ok": True}

    app.include_router(router)
