"""Opt-in tracing with Langfuse (DECISIONS.md D-027).

Off by default. Tracing is on only when BOTH `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set.
Without them the Langfuse SDK is never imported and no connection is opened, so the app stays fully local.

When on, every `RAGPipeline.answer()` call becomes one trace: a root span with retrieval statistics
(chunks retrieved and sent, top score, refused, error kind) and, below it, the LangChain spans of the
prompt and the Ollama call (model, parameters, token counts, timings).

Content is masked by default: questions, passages, history and answers never leave the machine.
An export hook replaces input/output attributes with a placeholder and drops every attribute that is not
on an allowlist (fail-closed: a new attribute from an SDK update is dropped, not sent). The session id
is sent only as a keyed HMAC, never in clear text. `RAG_TRACING_CAPTURE_CONTENT=1` turns masking off;
use it only with synthetic documents and questions.

Tracing must never break answering: every failure here is logged (error type only) and tracing turns off.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import config

if TYPE_CHECKING:
    from langfuse import Langfuse
    from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult

    from rag_pipeline import Result

logger = logging.getLogger(__name__)

TRACE_NAME = "rag-answer"
# 16 hex characters = 64 bits: enough to find a session again; collisions are practically impossible.
SESSION_REF_LENGTH = 16
REDACTED = "[redacted]"

# Metadata keys this module writes on the root span. All are counts, scores, flags or fixed labels.
_ANSWER_METADATA_KEYS = ("retrieved", "sent", "top_score", "refused", "error_kind")

# Attributes that carry content. They are replaced instead of deleted, so Langfuse shows that something
# was there and was masked on purpose.
_REDACT_ATTRIBUTES = frozenset(
    {
        "langfuse.observation.input",
        "langfuse.observation.output",
        "langfuse.trace.input",
        "langfuse.trace.output",
    }
)

# Allowlist: only these attributes are exported unchanged; everything else is deleted. Recorded from a
# real answer() run (langfuse 5.3.0, LangChain prompt | ChatOllama, InMemorySpanExporter).
# Metadata arrives flat, one attribute per key ("langfuse.observation.metadata.<key>").
_ALLOWED_ATTRIBUTES = frozenset(
    {
        "langfuse.environment",
        "langfuse.release",
        "langfuse.version",
        "langfuse.observation.type",
        "langfuse.observation.level",
        "langfuse.observation.model.name",
        "langfuse.observation.model.parameters",
        "langfuse.observation.usage_details",
        "langfuse.observation.cost_details",
        "langfuse.observation.completion_start_time",
        "langfuse.trace.name",
        "langfuse.trace.tags",
        "session.id",
        "langfuse.observation.metadata.ls_model_name",
        "langfuse.observation.metadata.ls_model_type",
        "langfuse.observation.metadata.ls_provider",
        "langfuse.observation.metadata.ls_temperature",
        "langfuse.observation.metadata.ls_max_tokens",
        *(f"langfuse.observation.metadata.{key}" for key in _ANSWER_METADATA_KEYS),
    }
)
# Internal SDK control attributes (e.g. is_app_root), without content.
_ALLOWED_PREFIXES = ("langfuse.internal.",)


def _is_allowed(key: str) -> bool:
    return key in _ALLOWED_ATTRIBUTES or key.startswith(_ALLOWED_PREFIXES)


def span_patch_values(attributes: Any) -> tuple[list[str], dict[str, str]]:
    """(keys to delete, keys to replace) for one span's attributes. Unexpected types count as no attributes."""
    try:
        keys = [k for k in attributes if isinstance(k, str)] if attributes else []
    except Exception:  # noqa: BLE001 - masking must never raise, or Langfuse drops the whole batch
        keys = []
    delete = [k for k in keys if k not in _REDACT_ATTRIBUTES and not _is_allowed(k)]
    redact = {k: REDACTED for k in keys if k in _REDACT_ATTRIBUTES}
    return delete, redact


def mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    """Langfuse export hook: drops everything but the allowlist and masks input/output.

    Runs in the SDK's export thread. If it raises or returns an invalid result, Langfuse discards the
    batch, so it does only simple dict operations and catches errors per span."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches: dict[Any, OtelSpanPatch] = {}
    spans = getattr(params, "spans", None) or {}
    try:
        items = list(spans.items())
    except Exception:  # noqa: BLE001
        items = []
    for identifier, span in items:
        delete, redact = span_patch_values(getattr(span, "attributes", None))
        if delete or redact:
            patches[identifier] = OtelSpanPatch(delete_attributes=tuple(delete), set_attributes=redact)
    return MaskOtelSpansResult(span_patches=patches)


def build_client(span_exporter: Any = None) -> Langfuse | None:
    """The Langfuse client, or None when tracing is off. `span_exporter` is for tests only.
    The SDK is imported here and nowhere else, so with tracing off it is never loaded."""
    if not config.tracing_enabled():
        return None
    try:
        from langfuse import Langfuse

        kwargs: dict[str, Any] = {
            "public_key": config.LANGFUSE_PUBLIC_KEY,
            "secret_key": config.LANGFUSE_SECRET_KEY,
            "base_url": config.LANGFUSE_BASE_URL,
            "environment": config.LANGFUSE_TRACING_ENVIRONMENT,
        }
        if not config.TRACING_CAPTURE_CONTENT:
            kwargs["mask_otel_spans"] = mask_otel_spans
        if span_exporter is not None:
            kwargs["span_exporter"] = span_exporter
        return Langfuse(**kwargs)
    except Exception as exc:  # noqa: BLE001 - tracing must never stop the app
        # Error type only: the message could contain configuration values.
        logger.error("Tracing off: the Langfuse client could not be created (%s).", type(exc).__name__)
        return None


@lru_cache
def get_langfuse() -> Langfuse | None:
    """One client per process; None when tracing is off or the client could not be built."""
    return build_client()


def session_ref(session_id: str | None) -> str | None:
    """Truncated HMAC-SHA256 of the session id, so traces of one conversation can be grouped.

    HMAC instead of a plain hash: a plain hash of a guessable id can be reversed by trying candidates.
    Without a key, or without a session id, nothing is sent; there is no fallback to a plain hash."""
    if not session_id or not config.TRACING_HMAC_KEY:
        return None
    digest = hmac.new(config.TRACING_HMAC_KEY.encode(), session_id.encode(), hashlib.sha256).hexdigest()
    return digest[:SESSION_REF_LENGTH]


def answer_metadata(result: Result) -> dict[str, Any]:
    """Statistics about one answer, without content."""
    return {
        "retrieved": len(result.chunks),
        "sent": len(result.sources),
        "top_score": round(max((c.score for c in result.chunks), default=0.0), 3),
        "refused": result.refused,
        # "retrieval_failed: <exception text>" -> "retrieval_failed"; the text itself is not sent.
        "error_kind": result.error.split(":", 1)[0] if result.error else "",
    }


class AnswerTrace:
    """Handle for one answer() call. Inactive (no callbacks, no-op record) when tracing is off."""

    def __init__(self, span: Any = None, callbacks: list | None = None):
        self.span = span
        self.callbacks = callbacks or []

    def record(self, result: Result) -> None:
        if self.span is None:
            return
        try:
            self.span.update(metadata=answer_metadata(result), level="ERROR" if result.error else None)
        except Exception as exc:  # noqa: BLE001
            logger.error("Tracing: could not record the answer (%s).", type(exc).__name__)


@contextmanager
def trace_answer(session_id: str | None = None) -> Iterator[AnswerTrace]:
    """Wraps one answer() call in a trace. Yields an inactive handle when tracing is off or fails."""
    client = get_langfuse()
    if client is None:
        yield AnswerTrace()
        return
    stack = ExitStack()
    try:
        from langfuse import propagate_attributes
        from langfuse.langchain import CallbackHandler

        span = stack.enter_context(client.start_as_current_observation(name=TRACE_NAME, as_type="chain"))
        stack.enter_context(propagate_attributes(trace_name=TRACE_NAME, session_id=session_ref(session_id)))
        # A new handler per call: the handler keeps run state and must not be shared by concurrent requests.
        trace = AnswerTrace(span, [CallbackHandler(public_key=config.LANGFUSE_PUBLIC_KEY)])
    except Exception as exc:  # noqa: BLE001
        logger.error("Tracing off for this request (%s).", type(exc).__name__)
        _close(stack)
        yield AnswerTrace()
        return
    try:
        yield trace
    finally:
        _close(stack)


def _close(stack: ExitStack) -> None:
    try:
        stack.close()
    except Exception as exc:  # noqa: BLE001
        logger.error("Tracing: could not close the trace (%s).", type(exc).__name__)


def tracing_status() -> str:
    """One line for the logs or the UI. Never contains key values, only whether they are set."""
    if not config.tracing_enabled():
        return "off (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not both set)"
    content = "SENT" if config.TRACING_CAPTURE_CONTENT else "masked"
    session = "HMAC session ref" if config.TRACING_HMAC_KEY else "no session ref"
    return f"on ({config.LANGFUSE_BASE_URL}, content {content}, {session})"
