FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd -m -u 10001 app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY ml ml
COPY research research
COPY paper paper
COPY web web
COPY run.py .
# Train while building so every container starts ready. Fails loudly if the official data cannot be downloaded.
RUN python -m ml.data.acquire && python -m ml.training.train && mkdir -p research_out && chown -R app /app
USER app
EXPOSE 8000
VOLUME ["/app/research_out"]
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:%s/api/status'%os.getenv('PORT','8000'))"
CMD ["python", "run.py", "--host", "0.0.0.0", "--no-browser"]
