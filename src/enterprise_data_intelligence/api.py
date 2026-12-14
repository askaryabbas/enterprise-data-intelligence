"""HTTP API for EDI: search, agent questions, ticket classification and reports."""

import logging
import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from enterprise_data_intelligence.agent import build_tools, business_report, run_agent
from enterprise_data_intelligence.analytics import (
    DB_PATH,
    NotAuthorized,
    TicketQuery,
    query_tickets,
)
from enterprise_data_intelligence.auth import User, hash_key, load_users
from enterprise_data_intelligence.classifier import MODEL_PATH, classify, load_model
from enterprise_data_intelligence.llm import LLMError, OllamaClient
from enterprise_data_intelligence.logging_config import configure_logging
from enterprise_data_intelligence.models import Document
from enterprise_data_intelligence.rag import Retriever, load_corpus
from enterprise_data_intelligence.ratelimit import RateLimiter
from enterprise_data_intelligence.vector_store import open_index

logger = logging.getLogger("edi.api")
REQUEST_ID = re.compile(r"[A-Za-z0-9-]{1,64}")  # reject log-injection attempts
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
    users: dict[str, User] = field(default_factory=dict)  # sha256(key) -> user
    db_path: Path = DB_PATH
    model_path: Path = MODEL_PATH
    limiter: RateLimiter = field(default_factory=RateLimiter.from_env)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=200)
    k: int = Field(default=3, ge=1, le=10)


class SearchHit(BaseModel):
    doc_id: int
    title: str
    department: str
    location: str  # section and page, e.g. "4. Hotels, p. 2"; "" for JSON policies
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
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def current_user(
    request: Request,
    services: ServicesDep,
    key: Annotated[str | None, Security(api_key_header)],
) -> User:
    user = services.users.get(hash_key(key)) if key else None
    if user is None:
        raise HTTPException(status_code=401, detail="missing or invalid API key")
    request.state.user = user.name  # for the request log, never the key itself
    if wait := services.limiter.take(user.name):
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(wait)},
        )
    return user


UserDep = Annotated[User, Depends(current_user)]


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app; tests pass fake services, production builds real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        if services is not None:
            app.state.services = services
            yield
            return
        backend = os.getenv("EDI_VECTOR_BACKEND", "pgvector")
        documents, chunks = load_corpus()
        users = load_users()
        if not users:
            logger.warning(
                "EDI_API_KEYS is empty: every protected endpoint returns 401"
            )
        with OllamaClient() as client, open_index(client, chunks, backend) as index:
            app.state.services = Services(client, index, documents, users)
            yield  # the server handles requests here; resources close afterwards

    app = FastAPI(title="EDI API", version="0.9.0", lifespan=lifespan)

    @app.middleware("http")
    async def log_requests(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:  # runs on success and on unhandled errors
            logger.info(
                "request",
                extra={
                    "request_id": request_id,
                    "user": getattr(request.state, "user", None),
                    "method": request.method,
                    "path": request.url.path,
                    "status": status,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )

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
    def search(
        body: SearchRequest, services: ServicesDep, user: UserDep
    ) -> list[SearchHit]:
        hits = services.index.search(body.query, body.k, user.departments)
        return [
            SearchHit(
                doc_id=hit.chunk.doc_id,
                title=hit.chunk.title,
                department=hit.chunk.department,
                location=hit.chunk.location(),
                score=round(hit.score, 4),
            )
            for hit in hits
        ]

    @app.post("/ask")
    def ask(body: AskRequest, services: ServicesDep, user: UserDep) -> AskResponse:
        tools = build_tools(
            services.index,
            services.documents,
            services.db_path,
            services.model_path,
            departments=user.departments,  # permissions from the key, not the LLM
            embed=services.client.embed,
        )
        result = run_agent(services.client, tools, body.question)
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
        body: ClassifyRequest, services: ServicesDep, user: UserDep
    ) -> ClassifyResponse:
        try:
            model = load_model(services.model_path, services.client.embed)
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return ClassifyResponse(**classify(model, body.text))

    @app.post("/tickets/query")
    def tickets_query(body: TicketQuery, services: ServicesDep, user: UserDep) -> dict:
        try:
            return query_tickets(body, services.db_path, user.departments)
        except NotAuthorized as error:
            raise HTTPException(status_code=403, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    @app.get("/metrics/{report}")
    def metrics(report: ReportName, services: ServicesDep, user: UserDep) -> dict:
        try:
            return business_report(report, services.db_path)
        except ValueError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error

    return app


app = create_app()


def main() -> None:
    configure_logging(os.getenv("EDI_LOG_LEVEL", "INFO"))
    host = os.getenv("EDI_API_HOST", "127.0.0.1")  # 0.0.0.0 only inside a container
    uvicorn.run(
        "enterprise_data_intelligence.api:app",
        host=host,
        port=8000,
        access_log=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()
