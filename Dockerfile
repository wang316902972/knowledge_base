# 使用官方Python镜像 - 升级到3.11以支持mcp包
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

ARG RUNTIME_VARIANT=cpu
ARG http_proxy
ARG https_proxy

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production \
    KNOWLEDGE_BASE_RUNTIME=${RUNTIME_VARIANT}

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 先复制依赖清单，源码变化不会使依赖层失效
COPY requirements/ /tmp/requirements/

# 安装 CPU 或 GPU 运行时依赖
RUN case "$RUNTIME_VARIANT" in cpu|gpu) ;; *) echo "Unsupported RUNTIME_VARIANT: $RUNTIME_VARIANT" >&2; exit 1 ;; esac && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r "/tmp/requirements/${RUNTIME_VARIANT}.txt"

# 应用源码固化进镜像，运行时只挂载数据、日志和模型缓存
COPY . .

# 创建数据目录和日志目录
RUN mkdir -p /data/knowledge_base /app/logs

# 设置脚本文件权限
RUN chmod +x entrypoint.sh healthcheck.sh

# 设置默认环境变量
ENV BUSINESS_ID=default
ENV FAISS_DATA_DIR=/data/knowledge_base
ENV API_PORT=8001

# 暴露端口 - 所有容器内部都运行在8001，外部映射由docker-compose处理
EXPOSE 8001

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD ./healthcheck.sh

# 启动命令
ENTRYPOINT ["./entrypoint.sh"]
