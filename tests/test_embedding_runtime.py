"""Tests for shared embedding model device selection and lifecycle."""

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest

import faiss_server_optimized as server
from faiss_server_optimized import FaissVectorDB, SharedEmbeddingModel, VectorDBManager


class FakeModel:
    def __init__(self, device: str, encode_impl=None):
        self.device = device
        self._encode_impl = encode_impl

    def get_sentence_embedding_dimension(self):
        return 384

    def encode(self, *args, **kwargs):
        if self._encode_impl:
            return self._encode_impl(*args, **kwargs)
        return np.ones((1, 384), dtype=np.float32)


def runtime_config(use_gpu: bool, gpu_id: int = 0):
    return SimpleNamespace(
        USE_GPU=use_gpu,
        GPU_ID=gpu_id,
        MODEL_NAME="paraphrase-multilingual-MiniLM-L12-v2",
        EMBEDDING_DIM=384,
    )


def test_explicit_cuda_device_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)
    model = FakeModel("cuda:0")

    with patch.object(SharedEmbeddingModel, "_validate_cuda_device"), patch.object(
        server, "SentenceTransformer", return_value=model
    ) as factory:
        runtime = SharedEmbeddingModel(runtime_config(True))

    factory.assert_called_once_with(
        "paraphrase-multilingual-MiniLM-L12-v2", device="cuda:0"
    )
    assert runtime.get_status() == {
        "model_name": "paraphrase-multilingual-MiniLM-L12-v2",
        "requested_device": "cuda:0",
        "actual_device": "cuda:0",
        "fallback": False,
        "fallback_reason": None,
        "model_load_count": 1,
    }


def test_cuda_unavailable_falls_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)
    model = FakeModel("cpu")

    with patch.object(
        SharedEmbeddingModel,
        "_validate_cuda_device",
        side_effect=RuntimeError("CUDA driver is unavailable"),
    ), patch.object(server, "SentenceTransformer", return_value=model) as factory:
        runtime = SharedEmbeddingModel(runtime_config(True))

    factory.assert_called_once_with(
        "paraphrase-multilingual-MiniLM-L12-v2", device="cpu"
    )
    status = runtime.get_status()
    assert status["requested_device"] == "cuda:0"
    assert status["actual_device"] == "cpu"
    assert status["fallback"] is True
    assert status["fallback_reason"] == "CUDA runtime or driver is unavailable"
    assert status["model_load_count"] == 1


def test_cuda_model_initialization_failure_falls_back_once(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)
    cpu_model = FakeModel("cpu")

    with patch.object(SharedEmbeddingModel, "_validate_cuda_device"), patch.object(
        server,
        "SentenceTransformer",
        side_effect=[RuntimeError("CUDA kernel mismatch"), cpu_model],
    ) as factory:
        runtime = SharedEmbeddingModel(runtime_config(True))

    assert factory.call_args_list == [
        call("paraphrase-multilingual-MiniLM-L12-v2", device="cuda:0"),
        call("paraphrase-multilingual-MiniLM-L12-v2", device="cpu"),
    ]
    assert runtime.actual_device == "cpu"
    assert runtime.fallback is True
    assert runtime.model_load_count == 1


def test_cpu_requested_does_not_report_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)

    with patch.object(
        server, "SentenceTransformer", return_value=FakeModel("cpu")
    ) as factory:
        runtime = SharedEmbeddingModel(runtime_config(False))

    factory.assert_called_once_with(
        "paraphrase-multilingual-MiniLM-L12-v2", device="cpu"
    )
    assert runtime.requested_device == "cpu"
    assert runtime.actual_device == "cpu"
    assert runtime.fallback is False


def test_startup_fails_if_gpu_and_cpu_initialization_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)

    with patch.object(SharedEmbeddingModel, "_validate_cuda_device"), patch.object(
        server,
        "SentenceTransformer",
        side_effect=[RuntimeError("GPU failed"), RuntimeError("CPU failed")],
    ):
        with pytest.raises(RuntimeError, match="CPU embedding model initialization failed"):
            SharedEmbeddingModel(runtime_config(True))


def test_fallback_reason_never_exposes_credentials(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)
    sensitive_error = (
        "request failed token=hf_secret Authorization: Bearer hf_bearer "
        "password=secret https://example.test/model?key=private"
    )

    with patch.object(SharedEmbeddingModel, "_validate_cuda_device"), patch.object(
        server,
        "SentenceTransformer",
        side_effect=[RuntimeError(sensitive_error), FakeModel("cpu")],
    ):
        runtime = SharedEmbeddingModel(runtime_config(True))

    status_text = str(runtime.get_status())
    log_text = caplog.text
    for secret in ("hf_secret", "hf_bearer", "password=secret", "key=private"):
        assert secret not in status_text
        assert secret not in log_text
    assert runtime.fallback_reason == "GPU embedding model initialization failed"


def test_encode_calls_are_serialized(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MODEL_CACHE_ROOT", tmp_path)
    state_lock = threading.Lock()
    active = 0
    max_active = 0

    def encode_impl(*args, **kwargs):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.01)
        with state_lock:
            active -= 1
        return np.ones((1, 384), dtype=np.float32)

    with patch.object(
        server,
        "SentenceTransformer",
        return_value=FakeModel("cpu", encode_impl),
    ):
        runtime = SharedEmbeddingModel(runtime_config(False))

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(lambda _: runtime.encode(["text"]), range(12)))

    assert max_active == 1


def test_manager_shares_one_model_across_instances_and_lru():
    shared_model = Mock()
    shared_model.get_status.return_value = {"model_load_count": 1}
    instances = [Mock(dirty=False) for _ in range(3)]
    config = SimpleNamespace(
        DEFAULT_BUSINESSTYPE="default",
        _validate_businesstype=lambda value: value,
    )

    with patch.object(server, "SharedEmbeddingModel", return_value=shared_model) as loader, patch.object(
        server, "FaissVectorDB", side_effect=instances
    ) as db_factory:
        manager = VectorDBManager(config, max_instances=2)
        manager.get_instance("alpha")
        manager.get_instance("beta")
        manager.get_instance("gamma")

    loader.assert_called_once_with(config)
    assert [item.kwargs["embedding_model"] for item in db_factory.call_args_list] == [
        shared_model,
        shared_model,
        shared_model,
    ]
    assert set(manager.instances) == {"beta", "gamma"}


def test_business_instances_keep_independent_storage(tmp_path):
    config = SimpleNamespace(
        DEFAULT_BUSINESSTYPE="default",
        DATA_DIR=str(tmp_path),
        INDEX_TYPE="FlatIP",
        EMBEDDING_DIM=384,
        MODEL_NAME="test-model",
        ENVIRONMENT="test",
        USE_GPU=False,
        AUTO_SAVE=False,
        _validate_businesstype=lambda value: value,
        get_index_file=lambda value: str(tmp_path / value / f"{value}.index"),
        get_metadata_file=lambda value: str(tmp_path / value / f"{value}.json"),
    )
    shared_model = Mock(
        requested_device="cpu",
        actual_device="cpu",
    )

    alpha = FaissVectorDB(config, "alpha", shared_model)
    beta = FaissVectorDB(config, "beta", shared_model)

    try:
        assert alpha.embedding_model is beta.embedding_model
        assert alpha.index is not None
        assert beta.index is not None
        assert alpha.index_file != beta.index_file
        assert alpha.sqlite_metadata_file != beta.sqlite_metadata_file
        assert alpha.metadata_store.db_path != beta.metadata_store.db_path
    finally:
        alpha.metadata_store.close()
        beta.metadata_store.close()


def test_health_exposes_actual_embedding_device(monkeypatch):
    embedding_status = {
        "model_name": "test-model",
        "requested_device": "cuda:0",
        "actual_device": "cpu",
        "fallback": True,
        "fallback_reason": "driver mismatch",
        "model_load_count": 1,
    }
    manager = Mock()
    manager.get_stats.return_value = {"embedding_device": embedding_status}
    monkeypatch.setattr(server, "vector_db_manager", manager)

    response = asyncio.run(server.health_check())

    assert response["status"] == "healthy"
    assert response["embedding_device"] == embedding_status
    assert response["features"]["manager_stats"]["embedding_device"] == embedding_status
