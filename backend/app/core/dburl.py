def normalize_db_url(url: str) -> str:
    """Managed Postgres providers hand out postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg3 driver."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url
