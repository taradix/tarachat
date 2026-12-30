import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from tarachat import pdf
from tarachat.config import get_settings
from tarachat.models import ChatRequest, HealthResponse
from tarachat.rag import RAGPipeline, RAGProtocol, _detect_device

logger = logging.getLogger(__name__)


def get_rag_system(request: Request) -> RAGProtocol:
    """Dependency that provides the RAG system instance."""
    return request.app.state.rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for the FastAPI app."""
    if not hasattr(app.state, "rag"):  # pragma: no cover
        app.state.rag = RAGPipeline.create(
            settings=get_settings(), device=_detect_device(),
        )
    yield
    logger.info("Shutting down application...")


# Create FastAPI app
settings = get_settings()
app = FastAPI(
    title="TaraChat API",
    description="RAG-based chatbot API",
    version="0.1.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint."""
    return {
        "message": "Welcome to TaraChat API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(rag: RAGProtocol = Depends(get_rag_system)):
    """Healthy only when chat can answer, so the probe sees Ollama being down."""
    try:
        rag.check()
    except Exception as e:
        logger.warning(f"Health check failed: {e}")
        return JSONResponse(HealthResponse(status="unhealthy").model_dump(), status_code=503)
    return HealthResponse(status="healthy")


@app.post("/chat", tags=["Chat"])
async def chat(request: ChatRequest, rag: RAGProtocol = Depends(get_rag_system)):
    """Chat endpoint with RAG. Returns a Server-Sent Events stream."""
    history = request.conversation_history or []

    def event_generator():
        try:
            for event in rag.chat(request.message, history):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.error(f"Error during streaming: {e}", exc_info=True)
            yield 'data: {"type": "error", "content": "An internal error occurred."}\n\n'
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/documents/{filename}", tags=["Documents"])
async def get_document(
    filename: str,
    page: int | None = Query(None, ge=1, description="Page to centre on (1-based)"),
    highlights: list[str] = Query([], alias="hl", description="Text to highlight"),
):
    """Serve a PDF with optional page selection and text highlighting."""
    documents = os.path.realpath(os.path.join(settings.data_path, "documents"))
    pdf_path = os.path.realpath(os.path.join(documents, filename))
    if not pdf_path.startswith(documents + os.sep) or not os.path.isfile(pdf_path):
        return Response(status_code=404, content="Document not found")

    content = pdf.serve(Path(pdf_path), page=page, highlights=highlights)
    return Response(
        content=content,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{filename}"'},
    )
