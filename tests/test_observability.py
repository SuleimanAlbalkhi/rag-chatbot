"""Tracing is opt-in: without Langfuse keys nothing is imported or sent; with keys, content is masked."""

import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from langchain_core.language_models import FakeListChatModel

import config
import observability
from rag_pipeline import RAGPipeline
from tests.conftest import FakeLLM

ROOT = Path(__file__).resolve().parent.parent

QUESTION = "Which secret clause covers patient Alice Example?"
PASSAGE = "Confidential passage: patient Alice Example has record 4711 secret clause."
ANSWER = "Alice Example is covered by secret clause 4711."


@pytest.fixture
def store(make_store):
    return make_store([("doc.pdf:p1:c0", PASSAGE, {"source": "doc.pdf", "page": 1, "page_label": "1"})])


@pytest.fixture
def no_network(monkeypatch):
    """Records and refuses every outgoing connection attempt."""
    attempts = []

    def refuse(self, address, *args, **kwargs):
        attempts.append(address)
        raise OSError(f"network blocked in test: {address}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    return attempts


def test_tracing_is_off_without_keys(store, monkeypatch, no_network):
    assert not config.tracing_enabled()
    assert observability.get_langfuse() is None
    with observability.trace_answer("session") as trace:
        assert trace.callbacks == []

    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.0)
    result = RAGPipeline(vector_store=store, llm=FakeLLM(ANSWER).runnable).answer(QUESTION, session_id="session")
    assert result.answer == ANSWER
    assert no_network == []


def test_one_key_alone_does_not_enable_tracing(monkeypatch):
    monkeypatch.setattr(config, "LANGFUSE_PUBLIC_KEY", "pk-lf-only")
    assert not config.tracing_enabled()
    assert observability.get_langfuse() is None


def test_without_keys_the_sdk_is_never_imported_and_no_connection_is_opened(tmp_path):
    """A fresh process, like the app: build a store, answer a question, then check sockets and imports."""
    script = textwrap.dedent(
        f"""
        import socket, sys
        attempts = []
        def refuse(self, address, *a, **k):
            attempts.append(str(address))
            raise OSError("blocked")
        socket.socket.connect = refuse
        socket.socket.connect_ex = refuse

        sys.path[:0] = [{str(ROOT)!r}]
        import config
        config.VECTOR_STORE_DIR = __import__("pathlib").Path({str(tmp_path / "store")!r})
        config.SCORE_THRESHOLD = 0.0
        import models
        from rag_pipeline import RAGPipeline
        from tests.conftest import BagOfWordsEmbeddings, FakeLLM

        store = models.Chroma(embedding_function=BagOfWordsEmbeddings(), **models.collection_kwargs())
        store.add_texts([{PASSAGE!r}], metadatas=[{{"source": "doc.pdf", "page": 1}}], ids=["doc.pdf:p1:c0"])
        result = RAGPipeline(vector_store=store, llm=FakeLLM("ok").runnable).answer("question", session_id="s")
        import json
        print(json.dumps({{
            "answer": result.answer,
            "attempts": attempts,
            "langfuse_loaded": any(m == "langfuse" or m.startswith("langfuse.") for m in sys.modules),
        }}))
        """
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANGFUSE_")}
    out = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["answer"] == "ok"
    assert report["attempts"] == []
    assert report["langfuse_loaded"] is False


def test_session_ref_is_a_keyed_hmac(monkeypatch):
    monkeypatch.setattr(config, "TRACING_HMAC_KEY", "")
    assert observability.session_ref("abc") is None

    monkeypatch.setattr(config, "TRACING_HMAC_KEY", "key-1")
    ref = observability.session_ref("abc")
    assert ref == observability.session_ref("abc")
    assert len(ref) == observability.SESSION_REF_LENGTH and "abc" not in ref
    assert observability.session_ref(None) is None

    monkeypatch.setattr(config, "TRACING_HMAC_KEY", "key-2")
    assert observability.session_ref("abc") != ref


def test_span_patch_drops_unknown_and_masks_content():
    delete, redact = observability.span_patch_values(
        {
            "langfuse.observation.input": "question",
            "langfuse.observation.output": "answer",
            "langfuse.observation.metadata.top_score": 0.7,
            "langfuse.observation.metadata.lc_versions": "{}",
            "some.new.attribute": "content",
            "langfuse.internal.is_app_root": True,
        }
    )
    assert set(delete) == {"langfuse.observation.metadata.lc_versions", "some.new.attribute"}
    assert redact == {
        "langfuse.observation.input": observability.REDACTED,
        "langfuse.observation.output": observability.REDACTED,
    }
    assert observability.span_patch_values(None) == ([], {})
    assert observability.span_patch_values(42) == ([], {})


def test_masked_trace_contains_statistics_but_no_content(store, monkeypatch, no_network):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setattr(config, "LANGFUSE_PUBLIC_KEY", "pk-lf-test-masked")
    monkeypatch.setattr(config, "LANGFUSE_SECRET_KEY", "sk-lf-test-masked")
    monkeypatch.setattr(config, "LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(config, "TRACING_CAPTURE_CONTENT", False)
    monkeypatch.setattr(config, "TRACING_HMAC_KEY", "test-key")
    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.0)
    exporter = InMemorySpanExporter()
    client = observability.build_client(span_exporter=exporter)
    assert client is not None
    monkeypatch.setattr(observability, "get_langfuse", lambda: client)

    try:
        llm = FakeListChatModel(responses=[ANSWER])
        result = RAGPipeline(vector_store=store, llm=llm).answer(QUESTION, session_id="raw-session-id")
        client.flush()
    finally:
        client.shutdown()

    assert result.answer == ANSWER
    spans = exporter.get_finished_spans()
    assert {s.name for s in spans} >= {observability.TRACE_NAME}

    exported = " ".join(f"{k}={v}" for s in spans for k, v in s.attributes.items())
    for secret in ("Alice", "4711", "secret clause", "raw-session-id"):
        assert secret not in exported
    for span in spans:
        for key, value in span.attributes.items():
            assert observability._is_allowed(key) or value == observability.REDACTED, key

    root = next(s for s in spans if s.name == observability.TRACE_NAME)
    assert root.attributes["langfuse.observation.metadata.retrieved"] == "1"
    assert root.attributes["langfuse.observation.metadata.refused"] == "false"
    assert root.attributes["session.id"] == observability.session_ref("raw-session-id")
    # The prompt and LLM spans exist, with masked content.
    assert any(s.attributes.get("langfuse.observation.input") == observability.REDACTED for s in spans)
    assert no_network == []


def test_tracing_failure_never_breaks_answering(store, monkeypatch, caplog):
    class BrokenClient:
        def start_as_current_observation(self, **kwargs):
            raise RuntimeError("secret-config-value")

    monkeypatch.setattr(observability, "get_langfuse", lambda: BrokenClient())
    monkeypatch.setattr(config, "SCORE_THRESHOLD", 0.0)
    result = RAGPipeline(vector_store=store, llm=FakeLLM(ANSWER).runnable).answer(QUESTION)
    assert result.answer == ANSWER and result.error is None
    assert "secret-config-value" not in caplog.text
