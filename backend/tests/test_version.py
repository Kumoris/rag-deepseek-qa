def test_version(client):
    response = client.get("/api/version")
    data = response.json()

    assert response.status_code == 200
    assert "app_name" in data
    assert "version" in data
    assert "env" in data
