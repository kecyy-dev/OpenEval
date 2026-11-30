"""报告端点。一个任务一份报告，按生成时间倒序列出。"""

from __future__ import annotations

import io
import json
import zipfile

from fastapi import APIRouter, Query, Request
from fastapi.responses import Response

from ..repository import ReportNotFoundError, Repository, result_to_public


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get("/reports")
    async def list_reports(
        request: Request,
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ):
        repo: Repository = request.app.state.repository
        reports = await repo.reports.list(limit=limit, offset=offset)
        return {
            "reports": [
                {
                    "task_id": report.task_id,
                    "task_name": report.task_name,
                    "metrics": report.metrics,
                    "created_at": report.created_at,
                }
                for report in reports
            ]
        }

    @router.get("/reports/{task_id}")
    async def get_report(request: Request, task_id: str):
        repo: Repository = request.app.state.repository
        await repo.tasks.get(task_id)
        report = await repo.reports.get(task_id)
        if report is None:
            raise ReportNotFoundError(task_id)
        return {
            "task_id": report.task_id,
            "task_name": report.task_name,
            "metrics": report.metrics,
            "created_at": report.created_at,
        }

    @router.get("/reports/{task_id}/download")
    async def download_report(request: Request, task_id: str) -> Response:
        repo: Repository = request.app.state.repository
        task = await repo.tasks.get(task_id)
        report = await repo.reports.get(task_id)
        if report is None:
            raise ReportNotFoundError(task_id)
        from ..output_processing import performance_summary, split_reasoning
        rows = [result_to_public(row) for row in await repo.results.list(task_id)]
        for row in rows:
            row["prediction"], row["tagged_reasoning"] = split_reasoning(row["output"] or "")
        metrics = dict(report.metrics)
        metrics.setdefault("performance", performance_summary([
            row["generation"] for row in rows if row["generation"]
        ]))
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            def write(name: str, data: object) -> None:
                archive.writestr(name, json.dumps(data, ensure_ascii=False, indent=2))
            write("report.json", {"task_id": task_id, "task_name": task.name,
                                  "created_at": report.created_at, "metrics": metrics})
            write("configuration.json", task.to_public())
            write("results.json", rows)
            archive.writestr("predictions.jsonl", "\n".join(
                json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
            archive.writestr("README.txt", "output 保留原始回复；"
                             "prediction 是去除思考后的评分答案。\n"
                             "generation 记录思考、token、字符数和实际生成耗时；"
                             "旧记录缺失值不估算。\n"
                             "scores/score/extracted 保存逐项分数、聚合分数及标签抽取；"
                             "report.json 包含语料级指标、聚合规则和性能汇总。\n"
                             "input_snapshot 保存原始输入与发送消息，"
                             "configuration 保存配置与指标脚本。\n")
        return Response(stream.getvalue(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="evaluation-{task_id}.zip"',
        })

    return router
