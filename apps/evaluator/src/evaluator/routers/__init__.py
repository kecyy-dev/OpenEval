"""HTTP 路由。分组方式对齐 llm_server 的 ``routers/`` 约定。"""

from __future__ import annotations

from .catalog import build_router as build_catalog_router
from .reports import build_router as build_reports_router
from .tasks import build_router as build_tasks_router

__all__ = ["build_catalog_router", "build_reports_router", "build_tasks_router"]
