
from app.core.config import (
    ENV_FILE,
    PROJECT_ROOT,
    Settings,
    resolve_project_path,
)


def test_project_root_contains_env_example():
    assert (PROJECT_ROOT / ".env.example").is_file()


def test_env_file_points_to_project_root_env():
    assert ENV_FILE == PROJECT_ROOT / ".env"


def test_resolve_project_path_uses_project_root_for_relative_paths():
    assert resolve_project_path("./data/uploads") == PROJECT_ROOT / "data/uploads"


def test_resolve_project_path_keeps_absolute_paths():
    absolute_path = PROJECT_ROOT / "data/uploads"
    assert resolve_project_path(absolute_path) == absolute_path


def test_settings_defaults_are_available():
    settings = Settings()

    assert settings.app_name == "DeepSeek RAG QA"
    assert settings.app_version == "0.1.0"
    assert settings.env == "development"
    assert settings.pdf_parse_backend == "pypdf"
    assert settings.visual_pdf_python == "python"
    assert settings.visual_pdf_extract_kit_path is None


def test_visual_pdf_extract_kit_path_resolves_relative_paths():
    settings = Settings(visual_pdf_extract_kit_dir="./PDF-Extract-Kit")

    assert settings.visual_pdf_extract_kit_path == PROJECT_ROOT / "PDF-Extract-Kit"


def test_settings_path_properties_use_project_root():
    settings = Settings()

    assert settings.upload_path == PROJECT_ROOT / "data/uploads"
    assert settings.documents_metadata_file == PROJECT_ROOT / "data/documents/metadata.json"
    assert settings.conversation_db_file == PROJECT_ROOT / "data/conversations.sqlite3"
    assert settings.upload_path.is_absolute()
    assert settings.documents_metadata_file.is_absolute()
    assert settings.conversation_db_file.is_absolute()


def test_cors_origins_list_parses_comma_separated_string():
    settings = Settings(
        backend_cors_origins="http://localhost:5173, http://127.0.0.1:5173"
    )

    assert isinstance(settings.backend_cors_origins, str)
    assert settings.cors_origins_list == [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


