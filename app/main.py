import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.rag.demo import ProcedurePreview
from app.rag.llm import LLMError
from app.rag.rag_pipeline import ask
from app.retrieval.vector_store import VectorStore


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1)


class Source(BaseModel):
    source_filename: str
    page_number: int


class RetrievedChunk(Source):
    chunk_id: str
    chunk_index: int
    total_pages: int
    character_count: int
    text: str
    similarity: float


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    retrieved_chunks: list[RetrievedChunk]
    similarities: list[float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    app.state.store = VectorStore()
    try:
        yield
    finally:
        app.state.store.client.close()


app = FastAPI(title="Apparel AI Knowledge Assistant", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> dict:
    try:
        if os.getenv("APPAREL_DEMO") == "retrieval":
            result = ask(body.question, request.app.state.store, llm=ProcedurePreview())
            result["answer"] = "Retrieval preview (no LLM)\n\n" + result["answer"]
            return result
        return ask(body.question, request.app.state.store)
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
