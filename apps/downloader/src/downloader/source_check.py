"""独立检查每个下载源的仓库元数据，不改动进程环境或全局设置。"""

from __future__ import annotations

import asyncio
import hashlib
from collections import OrderedDict
from typing import Any
from urllib.parse import quote

import httpx

from . import modelscope
from .config import SOURCE_LABELS, SOURCE_PRESETS
from .hub import WEIGHT_SUFFIXES


async def check_source(
    source: str, repo_id: str, kind: str, *, token: str = "",
    revision: str = "", selected_files: list[str] | None = None,
) -> dict[str, Any]:
    """验证仓库身份与所选文件；超时、拒绝访问与不存在分别报告。"""
    if source == "modelscope":
        result = {"value": source, "kind": kind, "label": "ModelScope", "url": modelscope.ENDPOINT,
                  "available": False, "status": "error", "message": ""}
        try:
            info = await modelscope.inspect_async(repo_id, kind, token, revision)
            missing = set(selected_files or []) - {f["path"] for f in info["files"]}
            if missing:
                result.update(status="missing_files", message="缺少所选文件")
            else:
                result.update(available=True, status="available", message="仓库与文件已验证",
                              sha=info["sha"], revision=info["revision"],
                              file_count=info["file_count"], files=info["files"])
        except modelscope.DownloadError as exc:
            result["message"] = str(exc)
        return result
    endpoint = SOURCE_PRESETS[source] or "https://huggingface.co"
    result: dict[str, Any] = {
        "value": source, "kind": kind, "label": SOURCE_LABELS[source], "url": endpoint,
        "available": False, "status": "error", "message": "",
    }
    path = f"/api/{'models' if kind == 'model' else 'datasets'}/{repo_id}"
    if revision:
        path += f"/revision/{quote(revision, safe='')}"
    try:
        async with httpx.AsyncClient(timeout=8, follow_redirects=True) as client:
            response = await client.get(
                endpoint + path,
                params={"blobs": "true"},
                headers={"Authorization": f"Bearer {token}"} if token else {},
            )
        if response.status_code == 404:
            result.update(status="missing", message="未找到该仓库或版本（私有仓库也可能不可见）")
            return result
        if response.status_code in (401, 403):
            result.update(status="denied", message="无访问权限或访问令牌无效")
            return result
        response.raise_for_status()
        info = response.json()
        identity = info.get("id") or info.get("modelId")
        if not isinstance(identity, str) or identity.casefold() != repo_id.casefold():
            raise ValueError("仓库身份不匹配")
        if not isinstance(info.get("sha"), str) or not info["sha"]:
            raise ValueError("缺少仓库版本信息")
        siblings = info.get("siblings")
        if not isinstance(siblings, list) or not siblings:
            raise ValueError("仓库没有可验证的文件清单")
        if info.get("gated") and not token:
            result.update(status="denied", message="该仓库需要授权，请先配置有权限的访问令牌")
            return result
        files = {item["rfilename"] for item in siblings if isinstance(item, dict)
                 and isinstance(item.get("rfilename"), str)}
        if not files:
            raise ValueError("文件清单格式无效")
        missing = set(selected_files or []) - files
        if missing:
            names = ', '.join(sorted(missing)[:3])
            result.update(status="missing_files", message=f"缺少所选文件：{names}")
            return result
        result.update(available=True, status="available", message="仓库与文件清单已验证",
                      sha=info["sha"], file_count=len(files), files=[{
                          "path": f["rfilename"], "size": f.get("size"),
                          "hashes": modelscope.hashes((f.get("lfs") or {}).get("sha256"),
                                                      f.get("blobId")),
                      } for f in siblings if isinstance(f, dict) and f.get("rfilename")])
    except httpx.TimeoutException:
        result.update(status="timeout", message="连接超时，暂时无法验证")
    except httpx.HTTPStatusError as exc:
        result["message"] = f"来源返回 HTTP {exc.response.status_code}，暂时无法验证"
    except httpx.RequestError:
        result["message"] = "无法连接来源，暂时无法验证"
    except (ValueError, TypeError, AttributeError):
        result["message"] = "来源返回的仓库或文件信息不完整，无法验证"
    return result


def equivalent(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """相同 HF commit，或完整运行文件路径/大小/可比较哈希均一致。"""
    import re

    if not left.get("available") or not right.get("available"):
        return False
    if (left.get("value") != "modelscope" and right.get("value") != "modelscope"
            and re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", left.get("sha") or "")
            and left["sha"] == right.get("sha")):
        return True
    ignored = {"readme.md", "license", "license.txt", "license.md", ".gitattributes", ".gitignore",
               }
    if left.get("kind") == right.get("kind") == "model":
        ignored.add("configuration.json")  # ModelScope 平台配置；HF 推理不读取此文件。

    def payload(info: dict[str, Any]) -> dict[str, Any]:
        return {f["path"]: f for f in info.get("files", [])
                if f["path"].lower() not in ignored}

    a, b = payload(left), payload(right)
    if not a or set(a) != set(b):
        return False
    for path, f in a.items():
        other = b[path]
        common = f.get("hashes", {}).keys() & other.get("hashes", {}).keys()
        if "sha256" in common:
            common = {"sha256"}  # Git LFS 的 blob ID 是指针哈希，不是权重内容哈希。
        if (f.get("size") is None or f["size"] != other.get("size") or not common
                or any(f["hashes"][h] != other["hashes"][h] for h in common)):
            return False
    return True


_CONTENT_HASHES: OrderedDict[tuple, str] = OrderedDict()


async def enrich_for_comparison(checks: list[dict], repo_id: str, kind: str, token: str) -> None:
    """为跨平台比较补齐少量非权重文件的 SHA256；共享同一核验规则。"""
    content_slots = asyncio.Semaphore(6)

    async def content_hash(check: dict, repo: str, f: dict) -> str | None:
        """只读少量非权重文件，将 HF Git SHA1 与 MS SHA256 衔接；不落盘。"""
        size = f.get("size")
        if (not isinstance(size, int) or size > 3 * 1024**2
                or any(f["path"].lower().endswith(suffix) for suffix in WEIGHT_SUFFIXES)):
            return None
        key = (kind, repo, check["sha"], f["path"])
        if key in _CONTENT_HASHES:
            return _CONTENT_HASHES[key]
        url = (f"{check['url']}/{'datasets/' if kind == 'dataset' else ''}"
               f"{repo}/resolve/{quote(check['sha'], safe='')}/{quote(f['path'], safe='/')}")
        async with content_slots:
            try:
                async with httpx.AsyncClient(timeout=5, follow_redirects=True) as client:
                    async with client.stream("GET", url, headers={
                        "Authorization": f"Bearer {token}"} if token else {}) as response:
                        response.raise_for_status()
                        data = bytearray()
                        async for chunk in response.aiter_bytes():
                            if len(data) + len(chunk) > size:
                                return None
                            data.extend(chunk)
                if len(data) != size:
                    return None
                expected = f.get("hashes", {}).get("git_sha1")
                actual = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
                if not expected or actual != expected:
                    return None
                value = hashlib.sha256(data).hexdigest()
                _CONTENT_HASHES[key] = value
                while len(_CONTENT_HASHES) > 256:
                    _CONTENT_HASHES.popitem(last=False)
                return value
            except (httpx.HTTPError, ValueError):
                return None

    content_cache: dict[tuple[str, str, str], asyncio.Task] = {}
    ms = next((c for c in checks if c.get("value") == "modelscope" and c.get("available")), None)
    if ms:
        ms_files = {f["path"]: f for f in ms.get("files", [])}
        for check in checks:
            if check.get("value") == "modelscope" or not check.get("available"):
                continue
            small = [f for f in check.get("files", []) if f["path"] in ms_files
                     and "sha256" not in f.get("hashes", {})
                     and "sha256" in ms_files[f["path"]].get("hashes", {})
                     and f.get("size") == ms_files[f["path"]].get("size")
                     and isinstance(f.get("size"), int)
                     and f["path"].lower() not in {"readme.md", "license", "license.txt",
                                                  "license.md", ".gitattributes", ".gitignore"}]
            budget = 6 * 1024**2
            chosen = []
            for f in small[:8]:
                if f["size"] <= budget:
                    chosen.append(f)
                    budget -= f["size"]
            for f in chosen:
                key = repo_id, check.get("sha", ""), f["path"]
                if key not in content_cache:
                    content_cache[key] = asyncio.create_task(content_hash(check, repo_id, f))
            values = await asyncio.gather(*(content_cache[(repo_id, check.get("sha", ""),
                                                           f["path"])] for f in chosen))
            for f, value in zip(chosen, values):
                if value:
                    f["hashes"]["sha256"] = value
