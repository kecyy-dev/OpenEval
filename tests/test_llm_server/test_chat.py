class TestChatCompletions:
    def test_simple_chat(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert len(data["choices"]) == 1
        assert data["choices"][0]["message"]["role"] == "assistant"
        assert data["choices"][0]["message"]["content"] == "Hello, I am a test model."
        assert data["usage"]["prompt_tokens"] == 10
        assert data["usage"]["completion_tokens"] == 5
        assert data["usage"]["total_tokens"] == 15

    def test_streaming_not_supported(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Streaming not supported"

    def test_chat_with_all_params(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Tell me a joke."},
                ],
                "temperature": 0.8,
                "top_p": 0.95,
                "max_tokens": 512,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["choices"]) == 1

    def test_chat_with_system_message(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Say hello."},
                ],
            },
        )
        assert resp.status_code == 200

    def test_chat_missing_messages(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "test-model"},
        )
        assert resp.status_code == 422

    def test_chat_missing_model(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )
        assert resp.status_code == 422

    def test_chat_empty_body(self, client):
        resp = client.post("/v1/chat/completions", json={})
        assert resp.status_code == 422

    def test_chat_generation_failure(self, failure_client):
        resp = failure_client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Model generation failed"

    def test_chat_model_mismatch(self, client):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "wrong-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp.status_code == 400
        assert "does not match loaded model" in resp.json()["detail"]

    def test_chat_no_model_loaded(self, noop_client):
        resp = noop_client.post(
            "/v1/chat/completions",
            json={
                "model": "any-model",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp.status_code == 400
        assert "No model loaded" in resp.json()["detail"]
