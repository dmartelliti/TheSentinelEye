FROM python:3.11.13

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dependencias necesarias para OpenCV, ONNX y Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN pip install --upgrade pip && pip install -r requirements.txt

# Instalar PyTorch CPU (ligero)
RUN pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu

# Instalar Ultralytics sin dependencias extras pesadas
RUN pip install ultralytics==8.3.235 --no-deps

# Instalar Gunicorn para producción
RUN pip install gunicorn

COPY src/ ./src

EXPOSE 8000

CMD ["gunicorn", "-b", "0.0.0.0:8000", "--log-level", "debug", "--workers", "1", "--threads", "2", "--timeout", "600", "--graceful-timeout", "60", "--keep-alive", "5", "src.app:app"]
