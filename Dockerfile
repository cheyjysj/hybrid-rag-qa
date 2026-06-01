# ========== 构建阶段 ==========
FROM python:3.10-slim AS builder

WORKDIR /build

# 先安装 CPU 版 PyTorch（体积~150MB，无 CUDA 依赖）
RUN pip install --no-cache-dir --prefix=/install --default-timeout=300 --retries=5 torch --index-url https://download.pytorch.org/whl/cpu

# 再安装其他依赖（torch 已安装，pip 会自动跳过）
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install --default-timeout=300 --retries=5 -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# ========== 最终阶段 ==========
FROM python:3.10-slim

WORKDIR /app

COPY --from=builder /install /usr/local

COPY agent/ ./agent/
COPY knowledge_base/ ./knowledge_base/
COPY api.py ui.py ./

ENV PYTHONPATH=/app
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HUB_OFFLINE=1docker compose up -d

EXPOSE 8000 8501

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]