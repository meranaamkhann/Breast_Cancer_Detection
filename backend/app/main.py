import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core import metrics
from backend.app.core.config import get_settings
from backend.app.core.logging import setup_logging
from backend.app.core.security import RateLimiter, client_ip
from backend.app.database.db import make_session_factory
from ml.features import DISCLAIMER
from ml.inference.predictor import ArtifactError, InputError, Predictor

log = logging.getLogger("onco")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store", "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
}


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level)
    limiter = RateLimiter(settings.rate_limit_per_min)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        try:
            app.state.predictor = Predictor(settings.artifact_dir)  # loaded once; never retrained here
            app.state.startup_error = None
        except ArtifactError as exc:  # keep serving so clients get an actionable 503, not a connection error
            app.state.predictor, app.state.startup_error = None, str(exc)
            log.error("model artifacts unavailable: %s", exc)
        app.state.engine, app.state.session_factory = make_session_factory(
            settings.database_url, settings.auto_create_tables)
        log.info("startup complete: model %s", app.state.predictor.version if app.state.predictor else "UNAVAILABLE")
        yield

    app = FastAPI(title="OncoPredict API", version="0.2.0", lifespan=lifespan,
                  description=f"Research prototype. {DISCLAIMER}")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", "X-API-Key"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid, t0 = request.headers.get("x-request-id") or uuid.uuid4().hex[:12], time.perf_counter()
        if request.method == "POST" and request.url.path == "/api/v1/predict":
            wait = limiter.check(client_ip(request, settings.trust_proxy))
            if wait is not None:
                resp = JSONResponse(status_code=429, content={"error": "rate_limited", "retry_after_seconds": wait},
                                    headers={"Retry-After": str(wait)})
                metrics.observe_request(request.url.path, request.method, 429, time.perf_counter() - t0)
                return resp
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        response.headers["X-Request-ID"] = rid
        dt = time.perf_counter() - t0
        metrics.observe_request(request.url.path, request.method, response.status_code, dt)
        log.info("request", extra={"extra_fields": {"rid": rid, "path": request.url.path, "status": response.status_code,
                                                    "ms": round(dt * 1000, 1)}})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"], "type": e["type"]}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"error": "invalid_input", "details": errors,
                                                      "note": "Invalid values are never replaced with defaults."})

    @app.exception_handler(InputError)
    async def input_handler(_: Request, exc: InputError):
        return JSONResponse(status_code=422, content={"error": "invalid_input", "details": [{"message": str(exc)}]})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"error": "internal_error"})

    if settings.metrics_enabled:
        @app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
        def prom():
            return metrics.render()

    app.include_router(router)
    fig = Path(settings.artifact_dir) / "figures"
    if fig.exists():
        app.mount("/static/figures", StaticFiles(directory=fig), name="figures")
    return app


app = create_app()
