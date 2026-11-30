"""evaluator 测试的公共 fixture。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from evaluator.inference import Completion
from fastapi.testclient import TestClient


class FakeLlmClient:
    """``LlmClient`` 的测试替身。按样本序号脚本化输出，永不触网。"""

    def __init__(self, outputs: list[str] | None = None, loaded: str = "Qwen3-4B") -> None:
        self.outputs = outputs
        self.loaded = loaded
        self.calls: list[dict] = []

    @property
    def base_url(self) -> str:
        return "http://fake-llm"

    async def ensure_model(self, model_id: str) -> str:
        from evaluator.inference import InferenceError

        if self.loaded is None:
            raise InferenceError("llm_server 未加载模型")
        if self.loaded != model_id:
            raise InferenceError(f"模型不匹配：任务 {model_id}，已加载 {self.loaded}")
        return self.loaded

    async def complete(self, *, model: str, messages: list[dict], **kwargs) -> Completion:
        index = len(self.calls)
        self.calls.append({"model": model, "messages": messages, **kwargs})
        text = "答案：2"
        if self.outputs and index < len(self.outputs):
            text = self.outputs[index]
        return Completion(
            text=text,
            model=model,
            finish_reason="stop",
            prompt_tokens=5,
            completion_tokens=2,
            total_tokens=7,
        )

    async def aclose(self) -> None:
        return None


@pytest.fixture
def fake_llm() -> FakeLlmClient:
    return FakeLlmClient(["2", "北京", "append"])


@pytest.fixture
def dataset_dir(tmp_path: Path) -> Path:
    """给app.state.dataset_dir 用的临时数据集目录，含一个 3 条样本的数据集。"""
    directory = tmp_path / "datasets"
    directory.mkdir()
    (directory / "ds.jsonl").write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {"question": "1+1=?", "answer": "2"},
                {"question": "中国的首都是哪里？", "answer": "北京"},
                {"question": "列表的追加方法？", "answer": "append"},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def log_file(tmp_path):
    """把 evaluator 日志重定向到 tmp_path，避免污染仓库并隔离用例。

    同时清掉上一个用例留下的 handler：``configure_file_logging`` 只在
    logger 首次挂 handler 时生效，不清会继续写旧文件。
    """
    import logging

    from evaluator.config import settings

    logger = logging.getLogger("evaluator")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    path = tmp_path / "evaluator.log"
    previous = settings.log_file
    settings.log_file = str(path)
    yield path
    settings.log_file = previous


@pytest.fixture
def app(log_file, tmp_path, dataset_dir, fake_llm):
    """每个用例独立的数据库路径与数据集目录。

    lifespan 在 ``TestClient`` 进入上下文时才执行，因此这里必须用 yield 保持
    ``sqlite_path`` 生效到用例结束，否则会落到真实的 ``data/eval.db``。
    ``llm_factory`` 注入假客户端，端点测试不触网。
    """
    from evaluator.config import settings
    from evaluator.server import create_app

    previous_db = settings.sqlite_path
    settings.sqlite_path = str(tmp_path / "eval.db")
    application = create_app(llm_factory=lambda: fake_llm)
    application.state.dataset_dir = str(dataset_dir)
    try:
        yield application
    finally:
        settings.sqlite_path = previous_db


@pytest.fixture
def client(app) -> Iterator[TestClient]:
    with TestClient(app) as instance:
        yield instance


@pytest.fixture
def write_log(log_file):
    def _write(text: str, name: str = "evaluator.log") -> Path:
        target = log_file.parent / name
        target.write_text(text, encoding="utf-8")
        from evaluator.config import settings

        settings.log_file = str(target)
        return target

    return _write
