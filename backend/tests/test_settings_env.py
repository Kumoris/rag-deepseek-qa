from app.core.config import get_settings


def test_settings_reads_env(monkeypatch):
    monkeypatch.setenv("APP_NAME", "Test App")
    get_settings.cache_clear()

    try:
        settings = get_settings()
        assert settings.app_name == "Test App"
    finally:
        get_settings.cache_clear()
