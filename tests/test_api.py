from fastapi.testclient import TestClient

from trusted_rag import api


def test_health_and_ask(assistant, monkeypatch):
    monkeypatch.setattr(api, "get_assistant", lambda: assistant)
    client = TestClient(api.app)

    health = client.get("/health").json()
    assert health["status"] == "ok" and health["chunks_indexed"] > 0

    resp = client.post("/ask", json={"question": "Combien coûte le remplacement du pare-brise ?", "product": "auto"})
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "answered" and "90" in body["answer"]


def test_rejects_invalid_input():
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "franchise ?", "product": "vie"}).status_code == 422
