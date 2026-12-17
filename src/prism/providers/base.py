"""The provider contract.

Every capability has a default that refuses. A provider implements the ones it
supports and inherits a clear, coded failure for the rest, so calling an
unsupported capability is a named error rather than a missing attribute.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, NoReturn

from prism.cache_marks import DroppedBreakpoint, log_dropped_cache_marks
from prism.errors import PrismError

if TYPE_CHECKING:  # pragma: no cover - typing only
    from prism.text.request import Request
    from prism.text.response import Response

__all__ = ["Provider"]


class Provider:
    """Base class for every provider."""

    def accepts_system_messages_in_conversation(self, model: str) -> bool:
        """Whether a system message may be placed inside the message list for ``model``.

        A caller (the harness) asks this before it places per-turn context
        there. ``False`` by default: a provider that has not said it maps one in
        place is not assumed to.
        """
        return False

    def report_cache_marks_dropped(self, dropped: Sequence[DroppedBreakpoint]) -> None:
        """Report what a request dropped, before it is sent, when it dropped anything.

        Called for every provider with the marks taken out of the request's
        tool output (``Request.dropped_cache_marks()``), so a provider added
        later reports them too. Each is a warning on the ``prism`` logger.
        """
        if dropped:
            log_dropped_cache_marks(dropped)

    def text(self, request: Request) -> Response:
        self._unsupported("text")

    def structured(self, request: Any) -> Any:
        self._unsupported("structured")

    def embeddings(self, request: Any) -> Any:
        self._unsupported("embeddings")

    def images(self, request: Any) -> Any:
        self._unsupported("images")

    def moderation(self, request: Any) -> Any:
        self._unsupported("moderation")

    def text_to_speech(self, request: Any) -> Any:
        self._unsupported("text_to_speech")

    def speech_to_text(self, request: Any) -> Any:
        self._unsupported("speech_to_text")

    def fim(self, request: Any) -> Any:
        self._unsupported("fim")

    def batch(self, request: Any) -> Any:
        self._unsupported("batch")

    def retrieve_batch(self, request: Any) -> Any:
        self._unsupported("retrieveBatch")

    def list_batches(self, request: Any) -> Any:
        self._unsupported("listBatches")

    def get_batch_results(self, request: Any) -> Any:
        self._unsupported("getBatchResults")

    def cancel_batch(self, request: Any) -> Any:
        self._unsupported("cancelBatch")

    def upload_file(self, request: Any) -> Any:
        self._unsupported("uploadFile")

    def list_files(self, request: Any) -> Any:
        self._unsupported("listFiles")

    def get_file_metadata(self, request: Any) -> Any:
        self._unsupported("getFileMetadata")

    def delete_file(self, request: Any) -> Any:
        self._unsupported("deleteFile")

    def download_file(self, request: Any) -> Any:
        self._unsupported("downloadFile")

    def stream(self, request: Any) -> Any:
        self._unsupported("stream")

    def _unsupported(self, action: str) -> NoReturn:
        raise PrismError.unsupported_provider_action(action, type(self).__name__)
