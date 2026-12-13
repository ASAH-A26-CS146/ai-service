FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Buat user non-root untuk keamanan di produksi
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

# Salin dan instal dependensi terlebih dahulu agar layer cache optimal
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install --no-cache-dir -r /app/requirements.txt

# Salin kode aplikasi v2 dan data katalog produksi
COPY app /app/app
COPY data /app/data

RUN chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

# 2 worker proporsional untuk instance EC2 kecil/menengah (t3.small / t3.medium)
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
