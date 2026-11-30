"""为浏览器人工验收启动隔离服务；stdin 仅控制故障注入和自有进程生命周期。"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx


def main(output: Path) -> None:
    """创建小样本环境，支持 control、eval-off、eval-on、status、quit 命令。"""
    ports = {"fault": 18071, "evaluator": 18072, "webui": 18080}
    for port in ports.values():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    output.mkdir(parents=True, exist_ok=False)
    datasets = output / "datasets"
    datasets.mkdir()
    for name, size, profile in [("qa", 3, "mapfin_QA"), ("quick", 1, "mapfin_QA"),
                                ("summary", 1, "mapfin_TS")]:
        rows = [{"query": f"2+2 等于多少？样本 {index}", "answer": "4",
                 "mapfin_task": profile, "scoring_protocol": "mapfinben-v1"}
                for index in range(size)]
        (datasets / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "NO_PROXY": "*",
                "OPE_EVALUATOR_SQLITE_PATH": str(output / "eval.db"),
                "OPE_TASK_CENTER_PATH": str(output / "task-center.db"),
                "OPE_EVALUATOR_LOG_FILE": str(output / "evaluator.log"),
                "OPE_EVALUATOR_DATASET_DIR": str(datasets),
                "OPE_EVALUATOR_LLM_BASE_URL": "http://127.0.0.1:18071/v1",
                "OPE_EVALUATOR_LLM_API_MODE": "openai_chat",
                "OPE_EVALUATOR_LLM_MODEL_ID": "Qwen2.5-7B-Instruct",
                "OPE_EVALUATOR_INFERENCE_TIMEOUT": "45",
                "OPE_EVALUATOR_EMBEDDING_BASE_URL": "http://127.0.0.1:18071/v1",
                "OPE_EVALUATOR_EMBEDDING_MODEL": "Qwen3-Embedding-0.6B",
                "OPE_EVALUATOR_EMBEDDING_TIMEOUT": "2",
                "OPE_EVALUATOR_EMBEDDING_RETRIES": "1",
                "OPE_EVALUATOR_RUNNER_QUEUE_SIZE": "1",
                "OPE_EVALUATOR_ENDPOINT": "http://127.0.0.1:18072",
                "OPE_LLM_SERVER_ENDPOINT": "http://127.0.0.1:18071",
                "OPE_DOWNLOADER_ENDPOINT": "http://127.0.0.1:18071",
                "OPE_WORKFLOW_FIXTURE_PATH": str(output),
                "OPE_EVALUATOR_PLUGINS": '["evaluator.example_plugin"]',
                "OPE_RELOAD": "false"})
    processes: dict[str, subprocess.Popen[str]] = {}
    handles: list[Any] = []
    history: list[Any] = []
    client = httpx.Client(timeout=5, trust_env=False)
    script = Path(__file__).with_name("runtime_acceptance.py")

    def start(name: str) -> None:
        if name in processes and processes[name].poll() is None:
            return
        handle = (output / f"{name}-{len(handles)}.log").open("w", encoding="utf-8")
        handles.append(handle)
        processes[name] = subprocess.Popen([sys.executable, str(script), "--serve", name,
            "--port", str(ports[name])], env=env, cwd=output, stdin=subprocess.PIPE,
            stdout=handle, stderr=handle, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        url = f"http://127.0.0.1:{ports[name]}" + (
            "/api/health" if name == "webui" else "/health")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if processes[name].poll() is not None:
                raise RuntimeError(f"{name} startup failed: {handle.name}")
            try:
                if client.get(url).is_success:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise TimeoutError(name)

    def stop(name: str) -> None:
        process = processes[name]
        if process.poll() is None:
            assert process.stdin is not None
            try:
                process.stdin.write("stop\n")
                process.stdin.flush()
            except OSError:
                pass  # 子进程可能已退出；仍须 wait 回收。
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    try:
        for name in ports:
            start(name)
        print("READY http://127.0.0.1:18080/evaluator", flush=True)
        for line in sys.stdin:
            command, _, payload = line.strip().partition(" ")
            result: Any = None
            if command == "control":
                response = client.post("http://127.0.0.1:18071/control", json=json.loads(payload))
                response.raise_for_status()
                result = response.json()
            elif command == "eval-off":
                stop("evaluator")
                result = "evaluator stopped"
            elif command == "eval-on":
                start("evaluator")
                result = "evaluator started"
            elif command == "status":
                result = client.get("http://127.0.0.1:18072/tasks").json()
            elif command == "quit":
                break
            else:
                result = "unknown command"
            history.append({"command": command, "result": result})
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)
            (output / "control-history.json").write_text(
                json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        for name in processes:
            stop(name)
        for handle in handles:
            handle.close()
        client.close()
        print("STOPPED all owned processes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.output.resolve())
