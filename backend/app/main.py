from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes_chunks import router as chunks_router
from app.api.routes_config import router as config_router
from app.api.routes_conversations import router as conversations_router
from app.api.routes_documents import router as documents_router
from app.api.routes_indexing import router as indexing_router
from app.api.routes_parse import router as parse_router
from app.api.routes_rag import router as rag_router
from app.api.routes_rag_logs import router as rag_logs_router
from app.api.routes_retrieval import router as retrieval_router
from app.core.config import ensure_runtime_directories, get_settings
from app.core.exceptions import register_exception_handlers
from app.services.conversation_repository import ConversationRepository


settings = get_settings()


class Utf8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_runtime_directories(settings)
    ConversationRepository(settings.conversation_db_file).init_db()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    default_response_class=Utf8JSONResponse,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app, settings)
app.include_router(config_router)
app.include_router(conversations_router)
app.include_router(indexing_router)
app.include_router(documents_router)
app.include_router(parse_router)
app.include_router(rag_router)
app.include_router(rag_logs_router)
app.include_router(chunks_router)
app.include_router(retrieval_router)


@app.get("/")
def read_root() -> dict[str, str]:
    return {
        "message": "DeepSeek RAG QA backend is running",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "env": settings.env,
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}












