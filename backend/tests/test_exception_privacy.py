from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import register_exception_handlers


def make_client(*, expose_detail: bool) -> TestClient:
    app = FastAPI()
    register_exception_handlers(
        app,
        Settings(
            expose_internal_error_detail=expose_detail,
            deepseek_api_key="private-token",
        ),
    )

    @app.get("/fail")
    def fail():
        raise RuntimeError("failure at /private/path with private-token")

    return TestClient(app, raise_server_exceptions=False)


def test_generic_exception_hides_internal_detail_by_default():
    response = make_client(expose_detail=False).get("/fail")

    assert response.status_code == 500
    assert response.json() == {
        "error_code": "INTERNAL_SERVER_ERROR",
        "message": "Internal server error",
    }


def test_generic_exception_detail_is_explicit_and_secret_redacted():
    response = make_client(expose_detail=True).get("/fail")

    assert response.status_code == 500
    assert response.json()["detail"] == "failure at /private/path with [REDACTED]"
