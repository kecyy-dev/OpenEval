"""OpenEval CLI：查询子系统状态、日志、模型并做快速对话验证。"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import httpx
from common.logs import LOG_LEVELS, filter_by_level, read_log_tail
from common.registry import SERVICES, log_path_for, repo_root

TIMEOUT = 10
CHAT_TIMEOUT = 300


def _get(url: str, timeout: int = TIMEOUT) -> Any:
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def _post(url: str, payload: dict[str, Any], timeout: int = TIMEOUT) -> Any:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def _fail(message: str) -> int:
    print(f"错误：{message}", file=sys.stderr)
    return 1


def cmd_status(_args: argparse.Namespace) -> int:
    """逐个探测子系统健康端点。"""
    failures = 0
    for spec in SERVICES.values():
        try:
            data = _get(spec.health_url)
        except Exception as exc:
            failures += 1
            print(f"{spec.label:<8} {spec.base_url:<24} 不可用  {exc}")
            continue

        detail = ""
        model = data.get("model") or data.get("model_name")
        ready = data.get("ready")
        if model:
            detail = f"model={model}"
        if ready is not None:
            detail = f"{detail} ready={ready}".strip()
        print(f"{spec.label:<8} {spec.base_url:<24} 正常    {detail}")

    return 1 if failures == len(SERVICES) else 0


def cmd_logs(args: argparse.Namespace) -> int:
    """读取指定服务的日志，可按级别过滤。"""
    spec = SERVICES[args.service]
    path = log_path_for(args.service)

    if spec.key == "webui":
        try:
            text = _get(f"{spec.base_url}/api/models/logs?tail={args.lines}", timeout=CHAT_TIMEOUT)
        except Exception as exc:
            return _fail(f"无法读取 {spec.label} 日志：{exc}")
        print(text if isinstance(text, str) else "\n".join(text.get("lines", [])))
        return 0

    result = read_log_tail(path, args.lines, args.level)
    if result.total == 0:
        print(f"{spec.label} 日志为空或无 {args.level or ''} 级别记录（{path}）。")
        return 0
    if result.truncated:
        print(
            f"# 扫描窗口内命中 {result.total} 行，仅显示末尾 {len(result.lines)} 行\n",
            file=sys.stderr,
        )
    for line in filter_by_level(result.lines, args.level):
        print(line)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    """列出模型服务已发现的模型。"""
    base = SERVICES["llm"].base_url
    try:
        data = _get(f"{base}/v1/models")
    except Exception as exc:
        return _fail(f"无法连接模型服务：{exc}")

    entries = data.get("data", [])
    if not entries:
        print("未发现任何模型。")
        return 0
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
        return 0
    for entry in entries:
        mark = "*" if entry.get("loaded") else " "
        print(f" {mark} {entry.get('id')}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """向当前已加载的模型发一条消息，验证推理链路。"""
    base = SERVICES["llm"].base_url
    try:
        health = _get(f"{base}/health")
    except Exception as exc:
        return _fail(f"无法连接模型服务：{exc}")

    model = health.get("model") or health.get("model_name")
    if not model:
        return _fail("模型服务尚未加载模型，请先在 WebUI 的模型页加载。")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": args.prompt}],
    }
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if not args.thinking:
        payload["enable_thinking"] = False

    try:
        result = _post(f"{base}/v1/chat/completions", payload, timeout=CHAT_TIMEOUT)
    except Exception as exc:
        return _fail(f"推理失败：{exc}")

    choices = result.get("choices") or [{}]
    message = choices[0].get("message") or {}
    usage = result.get("usage") or {}
    print(message.get("content", ""))
    print(
        f"\n-- model={result.get('model')} finish={choices[0].get('finish_reason')} "
        f"tokens={usage.get('total_tokens', '?')}",
        file=sys.stderr,
    )
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """显式下载模型或数据集到本地目录。"""
    import sys

    sys.path.insert(0, str(repo_root() / "scripts"))
    try:
        import hf_download
    except ImportError as exc:
        return _fail(f"无法加载 scripts/hf_download.py：{exc}")

    try:
        hf_download.download(
            repo_id=args.repo_id,
            dest=args.dest,
            filename=args.file,
            mirror=args.mirror,
            token=args.token,
        )
    except SystemExit as exc:
        return int(exc.code or 1)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openeval-cli", description="OpenEval 命令行管理工具")
    parser.add_argument("--version", action="version", version="openeval-cli 0.1.0")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="查看各子系统健康状态").set_defaults(func=cmd_status)

    logs = sub.add_parser("logs", help="查看服务日志")
    logs.add_argument("-s", "--service", choices=sorted(SERVICES), default="llm", help="目标服务")
    logs.add_argument("-n", "--lines", type=int, default=100, help="显示末尾行数")
    logs.add_argument(
        "-l",
        "--level",
        type=str.upper,
        choices=list(LOG_LEVELS),
        default="",
        help="按级别过滤（不区分大小写）",
    )
    logs.set_defaults(func=cmd_logs)

    models = sub.add_parser("models", help="列出已发现的模型")
    models.add_argument("--json", action="store_true", help="以 JSON 输出")
    models.set_defaults(func=cmd_models)

    chat = sub.add_parser("chat", help="向已加载模型发送一条消息")
    chat.add_argument("prompt", help="提示词")
    chat.add_argument("-n", "--max-tokens", type=int, default=None, help="最大输出 token")
    chat.add_argument("-t", "--temperature", type=float, default=None, help="采样温度")
    chat.add_argument("--no-thinking", dest="thinking", action="store_false", help="关闭 thinking")
    chat.set_defaults(func=cmd_chat)

    download = sub.add_parser("download", help="从 HuggingFace 下载模型或数据集到本地")
    download.add_argument("repo_id", help="仓库 ID，如 Qwen/Qwen3-4B")
    download.add_argument("--dest", default="", help="目标父目录，默认 models/")
    download.add_argument("--file", default="", help="只下载单个文件")
    download.add_argument("-m", "--mirror", action="store_true", help="使用 hf-mirror.com 镜像")
    download.add_argument("--token", default="", help="HuggingFace 访问令牌")
    download.set_defaults(func=cmd_download)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
