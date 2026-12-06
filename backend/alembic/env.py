import os

from alembic import context
from sqlalchemy import create_engine, pool

from backend.app.core.dburl import normalize_db_url
from backend.app.database.db import Base

config = context.config
target_metadata = Base.metadata
URL = normalize_db_url(os.getenv("DATABASE_URL", "sqlite:///./onco.db"))


def run_migrations_offline():
    context.configure(url=URL, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    engine = create_engine(URL, poolclass=pool.NullPool)
    with engine.connect() as conn:
        context.configure(connection=conn, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
