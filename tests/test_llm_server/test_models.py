class TestModels:
    def test_list_models(self, client, mock_engine):
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) == 1
        assert data["data"][0]["id"] == "test-model"
        assert data["data"][0]["object"] == "model"
        assert data["data"][0]["owned_by"] == "openeval"

    def test_list_models_structure(self, client, mock_engine):
        resp = client.get("/v1/models")
        data = resp.json()
        model = data["data"][0]
        assert "id" in model
        assert "created" in model
        assert isinstance(model["created"], int)
        assert model["created"] > 0
