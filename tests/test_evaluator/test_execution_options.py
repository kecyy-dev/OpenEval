import pytest


def test_api_freezes_subset_inputs_and_model_parameters(client):
    payload = {
        "name": "scope",
        "model_id": "Qwen3-4B",
        "dataset_id": "ds",
        "temperature": 0.2,
        "max_tokens": 42,
        "prompt_template": "Answer: {question}",
        "runtime_config": {
            "execution_mode": "staged",
            "sample_selection": {"mode": "percent", "value": 30},
            "generation_config": {"top_k": 5, "thinking": False, "system_prompt": "Be brief"},
        },
    }
    validated = client.post("/tasks/validate", json=payload)
    assert validated.status_code == 200, validated.text
    config = validated.json()["configuration"]
    assert validated.json()["sample_count"] == 1
    assert validated.json()["dataset_total"] == 3
    assert len(config["runtime_config"]["dataset_fingerprint"]) == 64
    assert config["runtime_config"]["generation_config"]["top_k"] == 5
    assert config["temperature"] == 0.2 and config["max_tokens"] == 42
    assert client.post("/tasks", json=config).status_code == 201


@pytest.mark.parametrize("runtime", [
    {"sample_selection":{"mode":"percent","value":101}},
    {"sample_selection":{"mode":"count","value":True}},
    {"generation_config":{"top_k":4},"api_mode":"openai"},
    {"generation_config":{"reasoning_effort":"high"}},
    {"generation_config":{"unexpected":4}},
])
def test_api_rejects_unsupported_options_before_generation(client, runtime):
    result=client.post("/tasks/validate",json={"name":"bad","model_id":"Qwen3-4B","dataset_id":"ds",
        "runtime_config":{"execution_mode":"staged",**runtime}})
    assert result.status_code in {400,422}, result.text


def test_special_metric_configuration_required_and_validated(client):
    code = (
        'CONFIG_SCHEMA={"threshold":{"type":"number","min":0,"max":1,"required":True}}\n'
        'def score(p,r,s): return s["metric_config"]["threshold"]'
    )
    payload={"name":"config","model_id":"Qwen3-4B","dataset_id":"ds","metrics":["threshold_metric"],
        "runtime_config":{"execution_mode":"staged","metric_definitions":{"threshold_metric":{"code":code}}}}
    missing=client.post("/tasks/validate",json=payload)
    assert missing.status_code in {400,422}
    payload["runtime_config"]["metric_configs"]={"threshold_metric":{"threshold":0.4}}
    result=client.post("/tasks/validate",json=payload)
    assert result.status_code == 200, result.text
    assert result.json()["configuration"]["runtime_config"]["metric_configs"][
        "threshold_metric"
    ] == {"threshold": 0.4}
