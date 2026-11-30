"""三源独立搜索，只有经过版本或文件哈希核验的同名资源才聚合。"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from .hub import RepoIdError, validate_repo_id
from .source_check import check_source, enrich_for_comparison, equivalent


async def search_resources(query: str, limit: int, mirror: str, token: str = "",
                           modelscope_token: str = "", kind: str = "all",
                           mirror_fallback_enabled: bool = False) -> dict[str, Any]:
    started = asyncio.get_running_loop().time()
    async def fetch(source: str, endpoint: str, kind: str) -> tuple[list[dict], str | None]:
        try:
            ms = source == "modelscope"
            url = (f"{endpoint}/openapi/v1/{'models' if kind == 'model' else 'datasets'}" if ms
                   else f"{endpoint.rstrip('/')}/api/{'models' if kind == 'model' else 'datasets'}")
            auth = modelscope_token if ms else token
            async with httpx.AsyncClient(timeout=httpx.Timeout(8, connect=4),
                                         follow_redirects=False) as client:
                response = await asyncio.wait_for(client.get(
                    url, params={"search": query, **({"page_size": limit, "page_number": 1,
                        "sort": "downloads"} if ms else {"limit": limit, "sort": "downloads",
                                                         "direction": -1})},
                    headers={"Authorization": f"Bearer {auth}"} if auth else {},
                ), timeout=10)
                response.raise_for_status()
                data = response.json()
                if ms:
                    if data.get("success") is False:
                        raise ValueError("ModelScope search failed")
                    data = data.get("data", {})
                    data = data if isinstance(data, list) else data.get(
                        "models" if kind == "model" else "datasets", [])
                if not isinstance(data, list):
                    raise ValueError("Invalid results")
                rows = []
                for row in data[:limit]:
                    if not isinstance(row, dict):
                        continue
                    repo_id = row.get("id")
                    if ms and row.get("owner") and row.get("name"):
                        repo_id = f"{row['owner']}/{row['name']}"
                    if not isinstance(repo_id, str) or "/" not in repo_id:
                        continue
                    try:
                        repo_id = validate_repo_id(repo_id)
                    except RepoIdError:
                        continue
                    rows.append({**row, "id": repo_id, "kind": kind, "sources": [source],
                                 "author": row.get("author") or repo_id.split("/")[0],
                                 "pipeline_tag": row.get("pipeline_tag")
                                 or next(iter(row.get("tasks") or []), None),
                                 "display_source": source, "aggregation": "single"})
                return rows, None
        except (httpx.HTTPError, ValueError, TypeError, AttributeError, asyncio.TimeoutError):
            label = {"official": "HF 官方", "mirror": "HF 镜像", "modelscope": "ModelScope"}[source]
            resource = "模型" if kind == "model" else "数据集"
            return [], f"{label}的{resource}搜索暂不可用或超时"

    kinds = ("model", "dataset") if kind == "all" else (kind,)
    responses = await asyncio.gather(*(fetch(source, endpoint, resource_kind)
        for source, endpoint in (("official", "https://huggingface.co"),
                                 ("modelscope", "https://modelscope.cn"))
        for resource_kind in kinds))
    # 仅对官方搜索失败的资源类型尝试镜像；空搜索结果不触发回退。
    if mirror_fallback_enabled:
        failed = [i for i in range(len(kinds)) if responses[i][1]]
        fallback = await asyncio.gather(*(fetch("mirror", mirror, kinds[i]) for i in failed))
        for i, response in zip(failed, fallback):
            if response[1] is None:
                responses[i] = response
            else:
                responses.append(response)
    unavailable = all(warning is not None for _, warning in responses)
    candidates: dict[tuple[str, str], list[dict]] = {}
    warnings = [warning for _, warning in responses if warning]
    for rows, _ in responses:
        for row in rows:
            key = row["kind"], row["id"]
            if not any(x["sources"] == row["sources"] for x in candidates.get(key, [])):
                candidates.setdefault(key, []).append(row)
    semaphore = asyncio.Semaphore(6)
    async def verify(row: dict) -> dict:
        async with semaphore:
            source = row["display_source"]
            return await check_source(source, row["id"], row["kind"],
                                      token=modelscope_token if source == "modelscope" else token)

    async def group(rows: list[dict]) -> list[dict]:
        if len(rows) == 1:
            return rows
        checks = await asyncio.gather(*(verify(row) for row in rows))
        await enrich_for_comparison(checks, rows[0]["id"], rows[0]["kind"], token)
        result: list[tuple[dict, dict]] = []
        for row, check in zip(rows, checks):
            row["reference_sha"] = check.get("sha")
            for existing, reference in result:
                if equivalent(reference, check):
                    existing["sources"].extend(row["sources"])
                    existing["aggregation"] = "verified_files"
                    break
            else:
                row["aggregation"] = "unconfirmed"
                result.append((row, check))
        return [row for row, _ in result]

    tasks = [asyncio.create_task(group(rows)) for rows in candidates.values()]
    # 为 WebUI 的 30 秒代理超时留出响应时间，慢回退不额外延长核验等待。
    budget = min(12, max(0, 27 - (asyncio.get_running_loop().time() - started)))
    done, pending = await asyncio.wait(tasks, timeout=budget) if tasks else (set(), set())
    merged = []
    for task, rows in zip(tasks, candidates.values()):
        if task in done and not task.cancelled() and task.exception() is None:
            merged.extend(task.result())
        else:
            task.cancel()
            merged.extend({**row, "aggregation": "unconfirmed"} for row in rows)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
        warnings.append("部分重复资源核验超时，暂时保留独立结果")
    return {"results": sorted(merged, key=lambda row: row.get("downloads") or 0, reverse=True),
            "warnings": warnings, "unavailable": unavailable}
