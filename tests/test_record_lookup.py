import hashlib
import json
import threading
from types import SimpleNamespace

import pytest

import faiss_server_optimized as server
from faiss_server_optimized import FaissVectorDB
from metadata_store import SQLiteMetadataStore


RECORD_KEY = "PRD::REQ-20260727-FINANCE-LINEAGE::1.0"
SOURCE_PAYLOAD_SHA256 = "b" * 64
EXACT_RECORD = f"""[KNOWLEDGE_EXACT_RECORD]
schema_version: 1.0
businesstype: warn_prd_v1
record_key: {RECORD_KEY}
source_payload_sha256: {SOURCE_PAYLOAD_SHA256}
prd_sha256: {'a' * 64}
project: synclineage
requirement_id: REQ-20260727-FINANCE-LINEAGE
version: 1.0
[/KNOWLEDGE_EXACT_RECORD]"""


@pytest.fixture
def record_db(tmp_path):
    db = FaissVectorDB.__new__(FaissVectorDB)
    db.lock = threading.RLock()
    db.metadata_store = SQLiteMetadataStore(tmp_path / "metadata.sqlite")
    db.id_to_chunk = {}
    yield db
    db.metadata_store.close()


def test_find_active_chunks_containing_excludes_deleted_rows(record_db):
    vector_ids = record_db.metadata_store.add_chunks(
        [EXACT_RECORD, f"prefix {RECORD_KEY} without an envelope"]
    )
    record_db.metadata_store.soft_delete_vector_ids([vector_ids[1]])

    matches = record_db.metadata_store.find_active_chunks_containing(RECORD_KEY)

    assert [match["vector_id"] for match in matches] == [vector_ids[0]]
    assert matches[0]["text"] == EXACT_RECORD


def test_get_by_record_key_returns_one_deduplicated_exact_record(record_db):
    near_match = EXACT_RECORD.replace(f"{RECORD_KEY}\n", f"{RECORD_KEY}1\n")
    vector_ids = record_db.metadata_store.add_chunks(
        [EXACT_RECORD, EXACT_RECORD, near_match]
    )

    result = record_db.get_by_record_key(RECORD_KEY)

    assert result["total_found"] == 1
    assert result["candidate_chunks"] == 3
    assert result["record"] == result["records"][0]
    assert result["record"]["record_key"] == RECORD_KEY
    assert result["record"]["record_type"] == "KNOWLEDGE_EXACT_RECORD"
    assert result["record"]["fields"]["source_payload_sha256"] == (
        SOURCE_PAYLOAD_SHA256
    )
    assert result["record"]["vector_ids"] == vector_ids[:2]
    assert result["record"]["occurrence_count"] == 2
    assert result["record"]["record_sha256"] == hashlib.sha256(
        EXACT_RECORD.encode("utf-8")
    ).hexdigest()


def test_get_by_record_key_exposes_conflicting_records(record_db):
    conflicting_record = EXACT_RECORD.replace(
        "project: synclineage",
        "project: another-project",
    )
    record_db.metadata_store.add_chunks([EXACT_RECORD, conflicting_record])

    result = record_db.get_by_record_key(RECORD_KEY)

    assert result["total_found"] == 2
    assert "record" not in result
    assert {
        record["fields"]["project"] for record in result["records"]
    } == {"synclineage", "another-project"}


@pytest.mark.asyncio
async def test_get_by_record_key_mcp_tool_is_listed_and_executable(
    record_db,
    monkeypatch,
):
    record_db.metadata_store.add_chunks([EXACT_RECORD])
    monkeypatch.setattr(
        server,
        "vector_db_manager",
        SimpleNamespace(get_instance=lambda _businesstype: record_db),
    )

    tool = next(
        tool for tool in server.get_mcp_tools() if tool.name == "get_by_record_key"
    )
    assert tool.inputSchema["required"] == ["record_key"]

    tool_result = await server.execute_mcp_tool(
        "get_by_record_key",
        {"businesstype": "warn_prd_v1", "record_key": RECORD_KEY},
    )
    payload = json.loads(tool_result["content"][0]["text"])

    assert "isError" not in tool_result
    assert payload["total_found"] == 1
    assert payload["record"]["content"] == EXACT_RECORD


@pytest.mark.asyncio
async def test_get_by_record_key_enforces_sensitive_store_access(
    record_db,
    monkeypatch,
):
    record_db.metadata_store.add_chunks([EXACT_RECORD])
    monkeypatch.setattr(
        server,
        "vector_db_manager",
        SimpleNamespace(get_instance=lambda _businesstype: record_db),
    )
    monkeypatch.setattr(
        server,
        "_get_sensitive_access_key",
        lambda _businesstype: "expected-key",
    )

    denied_result = await server.execute_mcp_tool(
        "get_by_record_key",
        {"businesstype": "account_config", "record_key": RECORD_KEY},
    )
    denied = json.loads(denied_result["content"][0]["text"])
    assert denied["access_granted"] is False
    assert denied["total_found"] == 0

    allowed_result = await server.execute_mcp_tool(
        "get_by_record_key",
        {
            "businesstype": "account_config",
            "record_key": RECORD_KEY,
            "access_key": "expected-key",
        },
    )
    allowed = json.loads(allowed_result["content"][0]["text"])
    assert allowed["total_found"] == 1
