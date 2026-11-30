# ruff: noqa: F811
from .test_evaluation_plans import definitions, service  # noqa: F401


async def test_batch_freezes_per_model_options_and_sampling(service):
    _, _, tasks, _ = await definitions(service)
    request={"request_id":"controls","model_keys":["m1","m2"],
        "targets":[f"definitions:{tasks[0]['id']}"],
        "sample_selection":{"mode":"count","value":5},
        "model_configs":{"m1":{"temperature":0.1,"reasoning_effort":"low"},
                         "m2":{"temperature":0.8,"prompt_template":"Q: {question}"}}}
    prepared=await service.plans.prepare(request)
    left,right=prepared["specs"]
    assert left["payload"]["temperature"] == 0.1
    assert right["payload"]["temperature"] == 0.8
    assert right["payload"]["prompt_template"] == "Q: {question}"
    assert left["payload"]["runtime_config"]["generation_config"] == {"reasoning_effort":"low"}
    assert left["payload"]["runtime_config"]["sample_selection"] == {"mode":"count","value":5}
    assert all(
        spec["payload"]["runtime_config"]["execution_mode"] == "staged" for spec in (left,right)
    )
    await service.plans.launch(request)
    assert len(service.store.all()) == 2
    request["model_configs"]["m1"]["temperature"] = 1.9
    assert service.store.all()[-1]["payload"]["temperature"] in {0.1,0.8}
