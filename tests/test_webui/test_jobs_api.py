from unittest.mock import AsyncMock

import pytest


@pytest.fixture
def jobs(client):
    service = client.app.state.jobs
    service.models = AsyncMock()
    service.models._endpoint = "http://local-model"
    service.models.get_runtime.return_value = {"model": "local", "ready": True}
    service.models.list_models.return_value = [{"id": "local"}]
    service.models.get_model_dir.return_value = {"models": [], "directory": "models"}
    service.evaluations = AsyncMock()
    service.evaluations.list_tasks.return_value = {"tasks": []}
    service.evaluations._request.return_value = {
        "llm_model_id": "external",
        "llm_base_url": "http://external/v1",
        "llm_api_mode": "openai_chat",
        "embedding_base_url": "http://embed/v1",
        "embedding_model": "embedding",
    }
    service.downloads = AsyncMock()
    service.downloads.tasks.return_value = {"tasks": []}
    service.downloads.local.return_value = {"repos": []}
    return service


def test_instance_catalog_distinguishes_ready_and_configured(client, jobs):
    response = client.get("/api/jobs/instances")
    assert response.is_success, response.text
    rows = response.json()["instances"]
    assert next(row for row in rows if row["id"] == "local")["status"] == "ready"
    assert next(row for row in rows if row["id"] == "external")["status"] == "configured_only"
    assert next(row for row in rows if row["id"] == "embedding")["role"] == "embedding"


def test_invalid_submissions_do_not_create_jobs(client, jobs):
    assert (
        client.post(
            "/api/jobs",
            json={
                "kind": "connect",
                "payload": {"endpoint": "http://user:secret@host", "model_id": "m"},
            },
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/jobs",
            json={"kind": "download", "payload": {"repo_id": "demo"}, "depends_on": ["missing"]},
        ).status_code
        == 400
    )
    assert client.get("/api/jobs").json()["total"] == 0


def test_library_merges_by_path_and_exposes_incomplete_files(client, jobs):
    jobs.downloads.local.return_value = {
        "repos": [
            {
                "name": "complete",
                "path": "models/complete",
                "weights": ["weights"],
                "repo_id": "org/complete",
            },
            {"name": "partial", "path": "models/partial", "weights": []},
        ]
    }
    jobs.models.get_model_dir.return_value = {
        "directory": "models",
        "models": [{"name": "complete", "path": "models/complete", "valid": True}],
    }
    rows = client.get("/api/jobs/library").json()["models"]
    assert len(rows) == 2
    assert next(row for row in rows if row["name"] == "complete")["repo_id"] == "org/complete"
    assert next(row for row in rows if row["name"] == "partial")["valid"] is False
