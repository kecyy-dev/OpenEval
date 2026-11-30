def test_top_k_reaches_local_generation_engine(client, mock_engine):
    response=client.post("/v1/chat/completions",json={"model":"test-model",
        "messages":[{"role":"user","content":"test"}],"top_k":7,"enable_thinking":False})
    assert response.status_code == 200, response.text
    assert mock_engine.generate.call_args.kwargs["top_k"] == 7
    assert mock_engine.build_prompt.call_args.args[1] is False
