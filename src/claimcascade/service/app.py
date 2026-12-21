"""HTTP service for claims intake.

POST /v1/intake routes one message through the cascade. Design choices for production:

* Fail safe, not fail closed. If a model server is down, slow or returns garbage, the message
  is routed to a human, never auto-decided. A deadline bounds total latency the same way.
* Load shedding. Beyond `service_max_inflight` concurrent requests the service answers 503
  immediately (with Retry-After) instead of queueing until everything times out.
* Stateless. Models run as separate servers (mlx_lm.server / vLLM), so API replicas scale
  horizontally behind a load balancer and each model tier scales on its own.
* Observable. Prometheus metrics on /metrics, a request ID on every response and log line,
  liveness on /healthz and readiness (model servers reachable) on /readyz.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from claimcascade import __version__
from claimcascade.cascade.router import Decision, Policy, Stage, decide, small_accepts
from claimcascade.config import Settings, get_settings
from claimcascade.extract.base import Extractor
from claimcascade.extract.factory import build_extractor
from claimcascade.log import configure_logging, get_logger
from claimcascade.schema import ClaimExtraction

log = get_logger(__name__)


class IntakeRequest(BaseModel):
    text: str = Field(min_length=1, description="Raw message, including any Received: header.")
    message_id: str | None = Field(default=None, max_length=128)


class IntakeResponse(BaseModel):
    request_id: str
    message_id: str | None
    stage: Stage
    extraction: ClaimExtraction | None
    reason: str
    latency_ms: float
    model_version: str = __version__


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "intake_requests_total",
            "Intake requests by final stage",
            ["stage"],
            registry=self.registry,
        )
        self.shed = Counter(
            "intake_shed_total", "Requests rejected by load shedding", registry=self.registry
        )
        self.latency = Histogram(
            "intake_latency_seconds",
            "End-to-end intake latency",
            ["stage"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40),
            registry=self.registry,
        )
        self.inflight = Gauge("intake_inflight", "Requests in flight", registry=self.registry)


def load_policy(settings: Settings) -> Policy:
    if settings.policy_path and settings.policy_path.exists():
        d = json.loads(settings.policy_path.read_text(encoding="utf-8"))
        return Policy(float(d["small_min_logprob"]), bool(d["human_on_disagreement"]))
    return Policy(settings.small_min_logprob, settings.human_on_disagreement)


async def route(text: str, small: Extractor, large: Extractor, policy: Policy) -> Decision:
    s = await small.extract(text)
    ok, _ = small_accepts(s, policy)
    if ok:
        return decide(s, None, policy)
    return decide(s, await large.extract(text), policy)


def create_app(
    settings: Settings | None = None,
    small: Extractor | None = None,
    large: Extractor | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    metrics = Metrics()
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state["small"] = small or build_extractor("small", settings)
        state["large"] = large or build_extractor("large", settings)
        state["policy"] = load_policy(settings)
        state["sem"] = asyncio.Semaphore(settings.service_max_inflight)
        log.info("service.start", policy=state["policy"].to_dict(), version=__version__)
        yield
        for key in ("small", "large"):
            await state[key].aclose()

    app = FastAPI(title="claimcascade", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_id(request: Request, call_next: Any) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        structlog.contextvars.bind_contextvars(request_id=rid)
        try:
            response: Response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        response.headers["x-request-id"] = rid
        return response

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        checks = {}
        for key in ("small", "large"):
            ready = getattr(state[key], "ready", None)
            checks[key] = bool(await ready()) if ready else True
        ok = all(checks.values())
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/intake", response_model=IntakeResponse)
    async def intake(req: IntakeRequest, request: Request) -> Any:
        if len(req.text) > settings.max_message_chars:
            return JSONResponse({"detail": "message too long"}, status_code=413)
        sem: asyncio.Semaphore = state["sem"]
        if sem.locked():
            metrics.shed.inc()
            return JSONResponse(
                {"detail": "overloaded"}, status_code=503, headers={"Retry-After": "1"}
            )
        rid = request.headers.get("x-request-id", "")
        started = time.perf_counter()
        async with sem:
            metrics.inflight.inc()
            try:
                async with asyncio.timeout(settings.service_deadline_s):
                    d = await route(req.text, state["small"], state["large"], state["policy"])
            except TimeoutError:
                d = Decision(Stage.HUMAN, None, "deadline_exceeded", 0.0, 0.0)
            except Exception:  # fail safe: any unexpected error goes to a human
                log.exception("intake.error")
                d = Decision(Stage.HUMAN, None, "internal_error", 0.0, 0.0)
            finally:
                metrics.inflight.dec()
        elapsed = time.perf_counter() - started
        metrics.requests.labels(d.stage.value).inc()
        metrics.latency.labels(d.stage.value).observe(elapsed)
        log.info("intake", stage=d.stage.value, reason=d.reason, ms=round(1000 * elapsed, 1))
        return IntakeResponse(
            request_id=rid or "",
            message_id=req.message_id,
            stage=d.stage,
            extraction=d.extraction,
            reason=d.reason,
            latency_ms=round(1000 * elapsed, 1),
        )

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn --factory claimcascade.service.app:app_factory`."""
    return create_app()
