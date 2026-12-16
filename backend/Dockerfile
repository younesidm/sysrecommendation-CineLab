# syntax=docker/dockerfile:1
FROM python:3.12-slim AS deps
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/var/lib/cinelab/hf CINELAB_STATE=/var/lib/cinelab
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-neural.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-neural.txt

FROM deps
COPY data ./data
COPY app ./app
RUN useradd --create-home cinelab && mkdir -p /var/lib/cinelab && chown -R cinelab:cinelab /var/lib/cinelab /app
USER cinelab
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
