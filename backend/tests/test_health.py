def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root(client):
    response = client.get("/")
    data = response.json()

    assert response.status_code == 200
    assert "message" in data
    assert "app_name" in data
    assert "version" in data
    assert "env" in data
