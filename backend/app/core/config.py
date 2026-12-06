import os
from dataclasses import dataclass, field


def _bool(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    artifact_dir: str = field(default_factory=lambda: os.getenv("ARTIFACT_DIR", "artifacts"))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./onco.db"))
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()])
    # Prediction history is OPT-IN. No PII is accepted by the API in any case.
    store_predictions: bool = field(default_factory=lambda: _bool(os.getenv("STORE_PREDICTIONS", "false")))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    # Optional shared secret for service-to-service access (sent as X-API-Key). Do NOT embed it in a public SPA.
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", ""))
    rate_limit_per_min: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MIN", "120")))
    trust_proxy: bool = field(default_factory=lambda: _bool(os.getenv("TRUST_PROXY", "false")))
    # create_all is for local/test use; production uses `alembic upgrade head`.
    auto_create_tables: bool = field(default_factory=lambda: _bool(os.getenv("AUTO_CREATE_TABLES", "true")))
    metrics_enabled: bool = field(default_factory=lambda: _bool(os.getenv("METRICS_ENABLED", "true")))


def get_settings() -> Settings:
    return Settings()
