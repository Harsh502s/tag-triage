"""FastAPI service: tag a question, queue unsure ones for review, watch for drift.

Run with ``uvicorn tagtriage.api:app``. Env: MODEL_DIR, MODEL_URL, REVIEW_DB,
REVIEW_TOKEN (if set, required to save corrections), RATE_LIMIT (writes per minute).
"""

import logging
import os
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator

from . import config, serving
from .monitor import Monitor
from .review import ReviewStore

MAX_REQUEST_BYTES = 200_000
STATIC = Path(__file__).parent / "static"
CSP = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
log = logging.getLogger("tagtriage")


class Question(BaseModel):
    """One question to tag; limits follow Stack Exchange's own."""

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30_000)]

    @field_validator("title", "body")
    @classmethod
    def encodable(cls, value: str) -> str:
        """Reject lone surrogates, which the tokenizer cannot take."""
        value.encode("utf-8")
        return value


class Correction(BaseModel):
    """Tags a reviewer says are right; only vocabulary tags are accepted."""

    tags: list[str] = Field(max_length=config.MAX_TAGS)


def rate_limit(request: Request) -> None:
    """Global cap on writes per minute (one small instance, so no per-user state)."""
    now, hits = time.monotonic(), request.app.state.hits
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= request.app.state.limit:
        raise HTTPException(429, "too many requests, try again in a minute")
    hits.append(now)


def create_app(model_dir: Path | None = None, review_db: Path | None = None) -> FastAPI:
    """Build the app; the model is loaded at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = Path(model_dir or serving.model_dir())
        serving.fetch(directory, os.environ.get("MODEL_URL"))
        app.state.tagger = serving.Tagger(directory)
        app.state.monitor = Monitor(app.state.tagger.reference)
        app.state.store = ReviewStore(
            Path(review_db or os.environ.get("REVIEW_DB") or config.ARTIFACTS / "review.db")
        )
        app.state.hits = deque()
        app.state.limit = int(os.environ.get("RATE_LIMIT") or 60)
        yield
        app.state.store.close()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = FastAPI(title="tag-triage", lifespan=lifespan)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "Content-Length required"}, 411)
            if int(length) > MAX_REQUEST_BYTES:
                return JSONResponse({"detail": "request too large"}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith(("/review", "/static")):
            response.headers["Content-Security-Policy"] = CSP
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # Field and message only: echoing the input back can be large or unencodable.
        errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, 422)

    @app.post("/tag", dependencies=[Depends(rate_limit)])
    def tag(question: Question, request: Request) -> dict:
        state = request.app.state
        result = state.tagger.predict(f"{question.title}\n\n{question.body}")
        state.monitor.add(result["confidence"], result["decision"])
        if result["decision"] == "review":
            state.store.add(
                question.title, question.body, result["suggestions"], result["confidence"]
            )
        stats = state.monitor.stats()
        log.info(
            "confidence=%.4f decision=%s review_rate=%.4f mean_confidence=%.4f shifted=%s",
            result["confidence"],
            result["decision"],
            stats["review_rate"],
            stats["mean_confidence"],
            stats["shifted"],
        )
        return result

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", "tags": len(request.app.state.tagger.tags)}

    @app.get("/stats")
    def stats(request: Request) -> dict:
        return request.app.state.monitor.stats()

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/review")

    @app.get("/review", include_in_schema=False)
    def review_page() -> FileResponse:
        return FileResponse(STATIC / "review.html")

    @app.get("/review/items")
    def review_items(request: Request) -> dict:
        return {
            "items": request.app.state.store.pending(),
            "tags": request.app.state.tagger.tags,
            "token_required": bool(os.environ.get("REVIEW_TOKEN")),
        }

    @app.post("/review/{item_id}", dependencies=[Depends(rate_limit)])
    def correct(
        item_id: int,
        correction: Correction,
        request: Request,
        x_review_token: Annotated[str, Header()] = "",
    ) -> dict:
        token = os.environ.get("REVIEW_TOKEN")
        if token and not secrets.compare_digest(x_review_token.encode(), token.encode()):
            raise HTTPException(401, "wrong or missing review token")
        if not set(correction.tags) <= set(request.app.state.tagger.tags):
            raise HTTPException(422, "unknown tag")
        if not 0 <= item_id < 2**63 or not request.app.state.store.correct(
            item_id, sorted(set(correction.tags))
        ):
            raise HTTPException(404, "item not found or already corrected")
        return {"saved": item_id}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
