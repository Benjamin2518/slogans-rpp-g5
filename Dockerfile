FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV DATA_DIR=/tmp/data NUMBA_CACHE_DIR=/tmp/numba PYTHONUNBUFFERED=1
# Hora de Perú (UTC-5, sin horario de verano) para las horas de las apariciones
ENV TZ="<-05>5"
EXPOSE 7860
# Hugging Face Spaces atiende en el puerto 7860 (app_port del README)
CMD ["sh", "-c", "python -m uvicorn web.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
