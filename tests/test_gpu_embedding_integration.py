"""Hardware acceptance tests for CUDA embeddings.

Run explicitly with: pytest -m gpu tests/test_gpu_embedding_integration.py
"""

import statistics
import time
from types import SimpleNamespace

import numpy as np
import pytest

from faiss_server_optimized import SharedEmbeddingModel, VectorDBManager


pytestmark = [pytest.mark.gpu, pytest.mark.slow]


def _require_cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return torch


def _config(use_gpu: bool):
    return SimpleNamespace(
        USE_GPU=use_gpu,
        GPU_ID=0,
        MODEL_NAME="paraphrase-multilingual-MiniLM-L12-v2",
        EMBEDDING_DIM=384,
    )


def _encode(runtime, texts, torch):
    if runtime.actual_device.startswith("cuda:"):
        torch.cuda.synchronize()
    started_at = time.perf_counter()
    embeddings = runtime.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    if runtime.actual_device.startswith("cuda:"):
        torch.cuda.synchronize()
    return embeddings, time.perf_counter() - started_at


def test_cpu_gpu_embeddings_and_rankings_are_consistent():
    torch = _require_cuda()
    cpu = SharedEmbeddingModel(_config(False))
    gpu = SharedEmbeddingModel(_config(True))
    assert gpu.actual_device == "cuda:0"
    assert gpu.fallback is False

    corpus = [
        "FAISS HNSW index remains resident on the CPU.",
        "SentenceTransformer generates embeddings on the NVIDIA GPU.",
        "SQLite stores metadata independently for every business type.",
        "A process-local model is shared across business instances.",
        "The health endpoint reports the actual embedding device.",
        "CPU fallback keeps startup available when CUDA cannot initialize.",
        "Vector indexes are persisted with the existing file format.",
        "Batch encoding benefits more from GPU parallelism.",
    ]
    queries = [
        "Where is the vector index stored?",
        "How many transformer models are loaded?",
        "What happens when CUDA fails?",
    ]
    cpu_corpus, _ = _encode(cpu, corpus, torch)
    gpu_corpus, _ = _encode(gpu, corpus, torch)
    cpu_queries, _ = _encode(cpu, queries, torch)
    gpu_queries, _ = _encode(gpu, queries, torch)

    np.testing.assert_allclose(cpu_corpus, gpu_corpus, atol=2e-4, rtol=2e-4)
    cpu_top3 = np.argsort(cpu_queries @ cpu_corpus.T, axis=1)[:, -3:]
    gpu_top3 = np.argsort(gpu_queries @ gpu_corpus.T, axis=1)[:, -3:]
    np.testing.assert_array_equal(cpu_top3, gpu_top3)
    print(f"max_embedding_delta={np.max(np.abs(cpu_corpus - gpu_corpus)):.8f}")


def test_gpu_batch_encoding_has_no_performance_regression():
    torch = _require_cuda()
    cpu = SharedEmbeddingModel(_config(False))
    gpu = SharedEmbeddingModel(_config(True))
    assert gpu.actual_device == "cuda:0"

    texts = [
        (f"business document {index}: " + "GPU embedding performance regression test. " * 16)
        for index in range(256)
    ]
    _encode(cpu, texts[:64], torch)
    _encode(gpu, texts[:64], torch)

    cpu_times = [_encode(cpu, texts, torch)[1] for _ in range(3)]
    gpu_times = [_encode(gpu, texts, torch)[1] for _ in range(3)]

    cpu_median = statistics.median(cpu_times)
    gpu_median = statistics.median(gpu_times)
    print(
        f"cpu_median_ms={cpu_median * 1000:.3f} "
        f"gpu_median_ms={gpu_median * 1000:.3f} "
        f"speedup={cpu_median / gpu_median:.2f}x"
    )
    assert gpu_median < cpu_median


def test_ten_business_instances_share_gpu_model_and_keep_cpu_indexes(tmp_path):
    torch = _require_cuda()
    config = SimpleNamespace(
        USE_GPU=True,
        GPU_ID=0,
        MODEL_NAME="paraphrase-multilingual-MiniLM-L12-v2",
        EMBEDDING_DIM=384,
        DEFAULT_BUSINESSTYPE="default",
        DATA_DIR=str(tmp_path),
        INDEX_TYPE="HNSW",
        M=32,
        EF_CONSTRUCTION=200,
        EF_SEARCH=100,
        ENVIRONMENT="test",
        AUTO_SAVE=False,
        _validate_businesstype=lambda value: value,
        get_index_file=lambda value: str(tmp_path / value / f"{value}.index"),
        get_metadata_file=lambda value: str(tmp_path / value / f"{value}.json"),
    )
    manager = VectorDBManager(config, max_instances=10)
    reserved_after_model = torch.cuda.memory_reserved(0)
    instances = [manager.get_instance(f"business-{index}") for index in range(10)]
    reserved_after_instances = torch.cuda.memory_reserved(0)

    try:
        assert manager.embedding_model.model_load_count == 1
        assert all(
            instance.embedding_model is manager.embedding_model
            for instance in instances
        )
        assert len({instance.sqlite_metadata_file for instance in instances}) == 10
        assert len({instance.index_file for instance in instances}) == 10
        assert all("Gpu" not in type(instance.index).__name__ for instance in instances)
        memory_delta = reserved_after_instances - reserved_after_model
        print(
            f"model_reserved_mib={reserved_after_model / 1024 ** 2:.1f} "
            f"ten_instance_delta_mib={memory_delta / 1024 ** 2:.1f}"
        )
        assert memory_delta <= 64 * 1024 * 1024
    finally:
        for instance in instances:
            instance.metadata_store.close()
