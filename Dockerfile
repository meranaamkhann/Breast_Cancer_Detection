FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 app
COPY requirements.txt requirements.lock* ./
# Reproducible: use the lockfile when present (`make lock`), otherwise the ranges in requirements.txt.
RUN pip install --no-cache-dir -r "$([ -f requirements.lock ] && echo requirements.lock || echo requirements.txt)"
COPY ml ml
COPY backend backend
COPY alembic.ini .
COPY scripts/entrypoint.sh /entrypoint.sh
# Trained artifacts: baked in for single-image deploys (e.g. Render); docker-compose mounts ./artifacts over this.
COPY artifacts artifacts
ENV AUTO_CREATE_TABLES=false
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os;urllib.request.urlopen('http://localhost:'+os.getenv('PORT','8000')+'/api/v1/health')"
CMD ["/entrypoint.sh"]
