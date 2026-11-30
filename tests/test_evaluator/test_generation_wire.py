import json

import httpx
import pytest
from evaluator.inference import LlmClient

from .test_inference import completion_ok


@pytest.mark.parametrize("mode,options,expected", [
    ("openeval", {"top_k":9,"thinking":False}, {"top_k":9,"enable_thinking":False}),
    ("openai", {"reasoning_effort":"high","thinking":True},
     {"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":True}}),
])
async def test_generation_options_reach_actual_wire_request(mode, options, expected):
    bodies=[]
    def handler(request):
        bodies.append(json.loads(request.content))
        return completion_ok()(request)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
        client=LlmClient("http://model.test",client=transport,api_mode=mode)
        await client.complete(model="test",messages=[{"role":"user","content":"question"}],
                              temperature=0.3,top_p=0.8,max_tokens=80,generation_config=options)
    assert {key:bodies[0][key] for key in expected} == expected
    assert bodies[0]["temperature"] == 0.3
    assert bodies[0]["top_p"] == 0.8
    assert bodies[0]["max_tokens"] == 80
