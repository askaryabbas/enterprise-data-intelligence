"""HTTP API for EDI: search, agent questions, ticket classification and reports."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ai_engineering.agent import Tool, build_tools, business_report, run_agent
from ai_engineering.analytics import DB_PATH
from ai_engineering.classifier import MODEL_PATH, classify, load_model
from ai_engineering.llm import LLMError, OllamaClient
from ai_engineering.models import Document
from ai_engineering.rag import Retriever, chunk_documents, load_documents
from ai_engineering.vector_store import open_index

ReportName = Literal[
    "tickets_per_10_employees",
    "monthly_revenue_growth",
    "ticket_resolution_by_priority",
    "open_tickets_by_department",
]


@dataclass
class Services:
    """Everything the endpoints need, created once at startup."""

    client: OllamaClient
    index: Retriever
    documents: list[Document]
    tools: dict[str, Tool]
    db_path: Path = DB_PATH
    model_path: Path = MODEL_PATH


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=3, ge=1, le=10)


class SearchHit(BaseModel):
    doc_id: int
    title: str
    department: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class StepOut(BaseModel):
    tool: str
    arguments: Any
    error: str | None


class AskResponse(BaseModel):
    answer: str
    stopped_reason: str
    steps: list[StepOut]


class ClassifyRequest(BaseModel):
    text: str = Field(min_length=3, max_length=500)


class ClassifyResponse(BaseModel):
    department: str
    confidence: float
    needs_review: bool


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app; tests pass fake services, production builds real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if services is not None:
            app.state.services = services
            yield
            return
        backend = os.getenv("EDI_VECTOR_BACKEND", "pgvector")
        documents = load_documents()
        chunks = chunk_documents(documents)
        with OllamaClient() as client, open_index(client, chunks, backend) as index:
            tools = build_tools(index, documents)
            app.state.services = Services(client, index, documents, tools)
            yield  # the server handles requests here; resources close afterwards

    app = FastAPI(title="EDI API", version="0.9.0", lifespan=lifespan)

    @app.exception_handler(LLMError)
    async def llm_unavailable(request: Request, error: LLMError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": f"LLM error: {error}"})

    @app.get("/health")
    def health(services: ServicesDep) -> dict:
        return {
            "status": "ok",
            "retriever": type(services.index).__name__,
            "documents": len(services.documents),
        }

    @app.post("/search")
    def search(body: SearchRequest, services: ServicesDep) -> list[SearchHit]:
        hits = services.index.search(body.query, body.k)
        return [
            SearchHit(
                doc_id=hit.chunk.doc_id,
                title=hit.chunk.title,
                department=hit.chunk.department,
                score=round(hit.score, 4),
            )
            for hit in hits
        ]

    @app.post("/ask")
    def ask(body: AskRequest, services: ServicesDep) -> AskResponse:
        result = run_agent(services.client, services.tools, body.question)
        return AskResponse(
            answer=result.answer,
            stopped_reason=result.stopped_reason,
            steps=[
                StepOut(tool=s.tool, arguments=s.arguments, error=s.error)
                for s in result.steps
            ],
        )

    @app.post("/classify")
    def classify_ticket(
        body: ClassifyRequest, services: ServicesDep
    ) -> ClassifyResponse:
        try:
            model = load_model(services.model_path)
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return ClassifyResponse(**classify(model, body.text))

    @app.get("/metrics/{report}")
    def metrics(report: ReportName, services: ServicesDep) -> dict:
        try:
            return business_report(report, services.db_path)
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app


app = create_app()


def main() -> None:
    uvicorn.run("ai_engineering.api:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
