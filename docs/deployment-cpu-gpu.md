# CPU/GPU 镜像与 Compose 部署

CPU 和 GPU 版本必须来自同一个 Git 提交。业务代码、FAISS 索引格式和 SQLite 格式保持一致，运行时差异只放在依赖清单和 Compose 覆盖文件中。

持久化数据统一放在宿主机和容器内的 `/data/knowledge_base`，不再写入源码目录。需要使用其他位置时，通过 `KNOWLEDGE_BASE_DATA_DIR` 覆盖宿主目录；容器内路径保持 `/data/knowledge_base`。

## 文件职责

- `compose.yaml`：公共服务、数据卷、日志、模型缓存和网络配置，默认使用 CPU。
- `compose.cpu.yaml`：CPU 镜像与 `USE_GPU=false`。
- `compose.gpu.yaml`：CUDA 12.8 镜像、设备 0 和 `USE_GPU=true`。
- `requirements/common.txt`：两个镜像共享的 Python 依赖。
- `requirements/cpu.txt`：CPU PyTorch 与 `faiss-cpu`。
- `requirements/gpu.txt`：PyTorch CUDA 12.8 与 `faiss-gpu-cu12`。

CPU 镜像固定 `faiss-cpu==1.14.2`，GPU 镜像固定 `faiss-gpu-cu12==1.14.1.post1`；PyPI 没有发布 `faiss-cpu==1.14.1`。两个镜像仍使用相同的 CPU HNSW 保存格式，已通过同一份生产索引副本的加载、一致性检查和查询结果对比。

## 构建

```bash
docker compose -f compose.yaml -f compose.cpu.yaml build
docker compose -f compose.yaml -f compose.gpu.yaml build
```

镜像名称可以通过环境变量固定为发布版本：

```bash
KNOWLEDGE_BASE_CPU_IMAGE=knowledge_base:2026.07.29-cpu \
  docker compose -f compose.yaml -f compose.cpu.yaml build

KNOWLEDGE_BASE_GPU_IMAGE=knowledge_base:2026.07.29-cu128 \
  docker compose -f compose.yaml -f compose.gpu.yaml build
```

## 部署

目标服务器需要预先存在共享网络 `mcp_network`：

```bash
docker network inspect mcp_network >/dev/null 2>&1 || docker network create mcp_network
```

CPU 服务器：

```bash
docker compose -p knowledge_base -f compose.yaml -f compose.cpu.yaml up -d
```

GPU 服务器：

```bash
docker compose -p knowledge_base -f compose.yaml -f compose.gpu.yaml up -d
```

不同服务器可以继续使用默认容器名 `knowledge_base`。同一服务器同时运行两个版本时，必须使用不同容器名、项目名和数据目录：

```bash
KNOWLEDGE_BASE_CONTAINER_NAME=knowledge_base_cpu \
KNOWLEDGE_BASE_DATA_DIR=/data/knowledge_base-cpu \
KNOWLEDGE_BASE_LOG_DIR=./logs-cpu \
docker compose -p knowledge_base_cpu -f compose.yaml -f compose.cpu.yaml up -d

KNOWLEDGE_BASE_CONTAINER_NAME=knowledge_base_gpu \
KNOWLEDGE_BASE_DATA_DIR=/data/knowledge_base-gpu \
KNOWLEDGE_BASE_LOG_DIR=./logs-gpu \
docker compose -p knowledge_base_gpu -f compose.yaml -f compose.gpu.yaml up -d
```

不要让两个容器同时读写同一个 FAISS/SQLite 数据目录。迁移或切换版本时，应先停止写入端并从静止数据创建快照。

从旧版源码目录迁移时，先停止容器，再把完整 `data/` 内容（包括 SQLite 的 `-wal`、`-shm` 和访问控制文件）复制到 `/data/knowledge_base`，校验文件清单和哈希后再用新 Compose 启动。确认新容器健康且索引一致后，将旧目录移入备份位置，不要保留两个可写副本。

模型缓存默认挂载 `/home/nd/.cache/huggingface`。其他服务器通过 `KNOWLEDGE_BASE_HF_CACHE_DIR` 指定宿主目录；不要使用通用的 `HF_CACHE_DIR`，避免宿主环境变量意外改变 Compose 挂载路径。

## 验收

```bash
docker exec knowledge_base python -c \
  "import torch, faiss; print(torch.__version__, torch.cuda.is_available(), faiss.__version__)"

docker exec knowledge_base python -c \
  "import json, urllib.request; print(json.load(urllib.request.urlopen('http://127.0.0.1:8001/health'))['embedding_device'])"
```

CPU 版本应报告 `requested_device=actual_device=cpu`。GPU 版本应报告 `requested_device=actual_device=cuda:0` 且 `fallback=false`。
