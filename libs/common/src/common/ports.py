"""本机服务端口配置与首次启动向导（只使用标准库）。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DEFAULT_PORTS = {"webui": 20080, "llm": 20001, "evaluator": 20002, "downloader": 20003}
LABELS = {"webui": "WebUI", "llm": "模型服务", "evaluator": "评测服务", "downloader": "下载服务"}
PORT_ENV = {"webui": "OPE_PORT", "llm": "OPE_LLM_PORT",
            "evaluator": "OPE_EVALUATOR_PORT", "downloader": "OPE_DOWNLOADER_PORT"}


def config_path() -> Path:
    """端口配置固定在项目运行数据目录。"""
    return Path(__file__).resolve().parents[4] / "data/ports.json"


def validate_ports(values: dict[str, object]) -> dict[str, int]:
    """拒绝未知服务、非整数、越界和重复端口。"""
    if set(values) - DEFAULT_PORTS.keys():
        raise ValueError("端口配置包含未知服务")
    ports = {**DEFAULT_PORTS, **values}
    for key, value in ports.items():
        if type(value) is not int or not 1 <= value <= 65535:
            raise ValueError(f"{LABELS[key]} 端口必须是 1～65535 的整数")
    if len(set(ports.values())) != len(ports):
        raise ValueError("各服务端口不能重复")
    return ports


def load_ports(path: Path | None = None) -> dict[str, int]:
    """读取配置，显式环境变量优先。"""
    path = path if path is not None else config_path()
    values = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(values, dict):
        raise ValueError("端口配置必须是 JSON 对象")
    for key, env in PORT_ENV.items():
        if env in os.environ:
            try:
                values[key] = int(os.environ[env])
            except ValueError:
                raise ValueError(f"{env} 必须是整数") from None
    return validate_ports(values)


def configure_ports(path: Path, *, interactive: bool, reset: bool = False) -> None:
    """首次交互启动时配置；中断输入不写入文件。"""
    ports = load_ports(path)
    if interactive and (reset or not path.exists()):
        print("首次启动：配置各服务端口（回车保留当前值）。")
        while True:
            proposed = {}
            for key, current in ports.items():
                while True:
                    prompt = f"{LABELS[key]} 默认 {DEFAULT_PORTS[key]}，当前 [{current}]："
                    raw = input(prompt).strip()
                    try:
                        value = int(raw) if raw else current
                        if not 1 <= value <= 65535:
                            raise ValueError
                    except ValueError:
                        print("请输入 1～65535 的整数。")
                        continue
                    if value in proposed.values():
                        print("该端口已分配给其他服务，请重新输入。")
                        continue
                    proposed[key] = value
                    break
            ports = validate_ports(proposed)
            locked = [key for key, env in PORT_ENV.items()
                      if env in os.environ and ports[key] != int(os.environ[env])]
            if not locked:
                break
            print("以下端口被环境变量固定，请修改环境变量或保留当前值："
                  + ", ".join(PORT_ENV[key] for key in locked))
        path.parent.mkdir(parents=True, exist_ok=True)
        # 独占创建首次配置，防止并行首次启动覆盖另一终端的选择。
        mode = "w" if reset else "x"
        with path.open(mode, encoding="utf-8") as stream:
            stream.write(json.dumps(ports, ensure_ascii=False, indent=2) + "\n")
        print(f"端口配置已保存：{path}")
    for key, port in ports.items():
        print(f"[端口] {LABELS[key]}：http://127.0.0.1:{port}")


def main() -> int:
    """供 start.sh 调用；--help/--version 不触发配置。"""
    if any(arg in sys.argv[1:] for arg in ("--help", "-h", "--version")):
        return 0
    reset = "--ports" in sys.argv[1:]
    if reset and not sys.stdin.isatty():
        print("重新配置端口需要交互终端。", file=sys.stderr)
        return 1
    try:
        configure_ports(config_path(), interactive=sys.stdin.isatty(), reset=reset)
    except (OSError, ValueError, EOFError, KeyboardInterrupt) as exc:
        print(f"端口配置未完成：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
