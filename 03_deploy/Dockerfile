# Build from the repository root: docker build -f 03_deploy/Dockerfile -t speech-emotion .
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY 03_deploy/requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY 01_speech_emotion/src ./src
COPY 03_deploy/service ./service

RUN useradd --create-home app
USER app
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "--factory", "service.api:create_app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
