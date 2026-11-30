from __future__ import annotations

import asyncio

import pytest
from webui.services.model_service import MAX_CHAT_TASKS, ModelService


@pytest.fixture
def service() -> ModelService:
    return ModelService()


class TestChatTaskTable:
    def test_scan_dir_is_not_cached_in_process(self, service: ModelService) -> None:
        """模型目录由模型服务持久化，WebUI 进程内不再保留副本。"""
        import asyncio

        assert not hasattr(service, "_scan_dir")
        assert asyncio.iscoroutinefunction(service.get_scan_directory)

    def test_task_ids_are_unique(self, service: ModelService) -> None:
        ids = {service._next_chat_task_id() for _ in range(100)}
        assert len(ids) == 100
        assert all(i.startswith("chat_") for i in ids)

    async def test_eviction_drops_oldest_finished_tasks(self, service: ModelService) -> None:
        for i in range(MAX_CHAT_TASKS):
            service._chat_tasks[f"chat_{i}"] = {"status": "completed"}

        service._evict_chat_tasks()
        service._chat_tasks["chat_new"] = {"status": "running"}

        assert len(service._chat_tasks) <= MAX_CHAT_TASKS
        assert "chat_0" not in service._chat_tasks

    async def test_running_tasks_are_preserved(self, service: ModelService) -> None:
        for i in range(MAX_CHAT_TASKS):
            service._chat_tasks[f"chat_{i}"] = {"status": "running"}

        service._evict_chat_tasks()

        assert len(service._chat_tasks) == MAX_CHAT_TASKS

    async def test_table_stays_bounded_over_many_submits(
        self, service: ModelService, monkeypatch
    ) -> None:
        async def instant(*_args, **_kwargs):
            return {"choices": []}

        monkeypatch.setattr(service, "chat_completion", instant)
        for _ in range(MAX_CHAT_TASKS + 40):
            await service.chat_submit([{"role": "user", "content": "hi"}], {})
            await asyncio.sleep(0)  # 让后台任务落地为终态

        assert len(service._chat_tasks) <= MAX_CHAT_TASKS


class TestChatResult:
    async def test_unknown_task(self, service: ModelService) -> None:
        assert await service.get_chat_result("nope") == {"status": "not_found"}

    async def test_running(self, service: ModelService) -> None:
        service._chat_tasks["t"] = {"status": "running"}
        assert await service.get_chat_result("t") == {"status": "running"}

    async def test_completed(self, service: ModelService) -> None:
        service._chat_tasks["t"] = {"status": "completed", "result": {"id": "x"}}
        result = await service.get_chat_result("t")
        assert result["status"] == "completed"
        assert result["result"] == {"id": "x"}

    async def test_failed_carries_error(self, service: ModelService) -> None:
        service._chat_tasks["t"] = {"status": "failed", "error": "boom"}
        assert await service.get_chat_result("t") == {"status": "failed", "error": "boom"}

    async def test_unknown_status_is_reported_as_failed(self, service: ModelService) -> None:
        service._chat_tasks["t"] = {"status": "weird"}
        result = await service.get_chat_result("t")
        assert result["status"] == "failed"
        assert "error" in result


class TestLogTail:
    async def test_joins_lines(self, service: ModelService, monkeypatch) -> None:
        async def fake(tail: int = 100, level: str = ""):
            return {"lines": ["a", "b"], "total": 2}

        monkeypatch.setattr(service, "get_log_tail", fake)
        assert await service.get_logs() == "a\nb"

    async def test_error_payload_degrades_gracefully(
        self, service: ModelService, monkeypatch
    ) -> None:
        class _BoomCtx:
            async def __aenter__(self):
                raise RuntimeError("refused")

            async def __aexit__(self, *_exc):
                return False

        import webui.services.model_service as module

        monkeypatch.setattr(module.httpx, "AsyncClient", lambda **_kw: _BoomCtx())
        result = await service.get_log_tail()
        assert result["lines"] == []
        assert result["total"] == 0
        assert result["truncated"] is False
        assert "error" in result


class TestReloadParamMapping:
    def test_frontend_keys_are_translated(self, service: ModelService) -> None:
        mapped = service._map_reload_params(
            {
                "engine": "vllm",
                "tensor_parallel_size": 2,
                "device_map": "auto",
                "lm_eval_dtype": "auto",
            }
        )
        assert mapped["backend"] == "vllm"
        assert mapped["vllm_tensor_parallel_size"] == 2
        assert mapped["hf_device_map"] == "auto"
        assert mapped["lm_eval_dtype"] == "auto"

    def test_backend_defaults_to_auto(self, service: ModelService) -> None:
        assert service._map_reload_params({})["backend"] == "auto"

    def test_windows_path_is_reduced_to_basename(self, service: ModelService) -> None:
        mapped = service._map_reload_params({"model_name": r"D:\models\Qwen3-4B"})
        assert mapped["model_name"] == "Qwen3-4B"

    def test_posix_path_is_reduced_to_basename(self, service: ModelService) -> None:
        mapped = service._map_reload_params({"model_name": "/srv/models/Qwen3-4B/"})
        assert mapped["model_name"] == "Qwen3-4B"
