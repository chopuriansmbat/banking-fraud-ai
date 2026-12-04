FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.title="AI Fraud Investigation Assistant"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    fonts-noto-core \
    fontconfig \
    curl && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-dashboard.txt .

RUN python -m pip install --no-cache-dir \
    -r requirements-dashboard.txt

COPY . .

RUN mkdir -p /app/assets/fonts && \
    cp /usr/share/fonts/truetype/noto/NotoSansArmenian-Regular.ttf \
    /app/assets/fonts/NotoSansArmenian-Regular.ttf

RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s \
    --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", \
     "app_dark_fintech.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
