# ========== 构建阶段 ==========
FROM python:3.10-slim AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# ========== 最终阶段 ==========
FROM python:3.10-slim

WORKDIR /app

COPY --from=builder /install /usr/local

COPY agent/ ./agent/
COPY knowledge_base/ ./knowledge_base/
COPY api.py ui.py ./

ENV PYTHONPATH=/app
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1

EXPOSE 8000 8501

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]