from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_docker_files_exist_and_do_not_embed_secrets():
    backend = (PROJECT_ROOT / "docker" / "backend.Dockerfile").read_text(encoding="utf-8")
    frontend = (PROJECT_ROOT / "docker" / "frontend.Dockerfile").read_text(encoding="utf-8")
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    env_example = (PROJECT_ROOT / ".env.docker.example").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert "DEEPSEEK_API_KEY" not in backend
    assert "DEEPSEEK_API_KEY" not in frontend
    assert "DEEPSEEK_API_KEY=\n" in env_example.replace("\r\n", "\n")
    assert "rag_data:/app/data" in compose
    assert "hf_cache:/root/.cache/huggingface" in compose
    assert '"127.0.0.1:8000:8000"' in compose
    assert '"127.0.0.1:5173:5173"' in compose
    assert "http://backend:8000" not in compose
    assert "requirements.lock.txt" in backend
    assert "requirements.txt" not in backend
    assert "VITE_API_BASE_URL" in frontend
    assert "docker compose --env-file .env.docker up --build" in readme
    assert "HF_ENDPOINT" in readme
    assert "浏览器可访问" in readme
    assert "BACKEND_CORS_ORIGINS" in readme
