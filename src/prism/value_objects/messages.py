"""The four message kinds a text conversation is made of."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field
from typing import Any, ClassVar, TypeVar

from prism._php import data_get
from prism.enums import CacheStability
from prism.errors import PrismError
from prism.value_objects._opaque import opaque_list
from prism.value_objects.media import Part, Text, part_from_dict
from prism.value_objects.media_file import Audio, Document, Image, Media, Video
from prism.value_objects.tool_call import ToolCall
from prism.value_objects.tool_result import ToolResult

__all__ = [
    "AssistantMessage",
    "Message",
    "SystemMessage",
    "ToolResultMessage",
    "UserMessage",
    "message_from_dict",
]


class Message(ABC):
    """A turn in a conversation.

    ``TYPE`` is the discriminator that appears in the serialised form and the
    key :func:`message_from_dict` dispatches on.
    """

    TYPE: ClassVar[str]

    @abstractmethod
    def to_dict(self) -> dict[str, Any]: ...

    @classmethod
    @abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message: ...


_Self = TypeVar("_Self", bound="_ProviderOptions")


@dataclass
class _ProviderOptions:
    """Provider options and a cache hint, carried by every message kind.

    Neither is part of the stored form, as in the reference: ``to_dict`` is
    unchanged. Both are keyword-only, so the positional constructors stay as
    they were, and ``dataclasses.replace`` carries them over.
    """

    provider_options: dict[str, Any] = field(default_factory=dict, kw_only=True)
    #: Whether this message is the same on the next turn. See :class:`CacheStability`.
    cache_stability: CacheStability | None = field(default=None, kw_only=True)
    #: The provider-specific lifetime asked for with the hint, if any.
    cache_ttl: str | None = field(default=None, kw_only=True)

    def with_provider_options(self: _Self, options: Mapping[str, Any] | None = None) -> _Self:
        """Replace the options, IN PLACE, as the reference does."""
        self.provider_options = dict(options or {})
        return self

    def copy_with_provider_options(self: _Self, options: Mapping[str, Any]) -> _Self:
        """A copy with these options merged over the ones it carries.

        For a value sent again on the next step: marking the newest message on
        a copy keeps the mark from staying on it once it is no longer newest,
        which is how marks used to pile up past Anthropic's limit of four.
        """
        duplicate = copy(self)
        duplicate.provider_options = {**self.provider_options, **options}
        return duplicate

    def provider_option(self, path: str | None = None, default: Any = None) -> Any:
        if path is None:
            return self.provider_options
        return data_get(self.provider_options, path, default)

    def with_cache_hint(self: _Self, stability: CacheStability, ttl: str | None = None) -> _Self:
        """Declare this message stable or volatile, IN PLACE.

        In place deliberately, as in the reference: stability is a fact about
        the content, not about one request.
        """
        if not isinstance(stability, CacheStability):
            raise TypeError("stability must be a CacheStability")
        if ttl is not None and not isinstance(ttl, str):
            raise TypeError("ttl must be a string or None")
        self.cache_stability = stability
        self.cache_ttl = ttl
        return self


@dataclass
class UserMessage(_ProviderOptions, Message):
    """A turn from the user.

    The constructor APPENDS a :class:`Text` part built from ``content`` to
    ``additional_content``, mirroring the reference — which means the stored
    ``additional_content`` already contains that part. :meth:`from_dict` drops
    it again before rebuilding. Handing the stored list straight back to the
    constructor would append a SECOND copy and the message text would double on
    every save-and-load cycle, silently, with nothing to catch it but a
    conversation that grows.
    """

    TYPE: ClassVar[str] = "user"

    content: str
    additional_content: list[Part] = field(default_factory=list)
    additional_attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A new list rather than an in-place append: the caller's list is theirs.
        self.additional_content = [*self.additional_content, Text(self.content)]

    def text(self) -> str:
        """The TEXT parts, concatenated — the text the provider is sent.

        Filtered, not read off every part: once a turn can carry an image, a
        blind ``part.text`` would raise on it, or worse, read something else.
        """
        return "".join(part.text for part in self.additional_content if isinstance(part, Text))

    def images(self) -> list[Image]:
        return [part for part in self.additional_content if isinstance(part, Image)]

    def documents(self) -> list[Document]:
        return [part for part in self.additional_content if isinstance(part, Document)]

    def audios(self) -> list[Audio]:
        return [part for part in self.additional_content if isinstance(part, Audio)]

    def videos(self) -> list[Video]:
        return [part for part in self.additional_content if isinstance(part, Video)]

    def media(self) -> list[Media]:
        """Every NON-TEXT part. Images and documents included.

        The reference's equivalent filters on ``Audio || Video || Media`` and
        the first two are redundant -- both extend ``Media`` -- so what it
        returns is every media part, and this returns the same. Worth saying out
        loud, because the name reads narrower than it is.
        """
        return [part for part in self.additional_content if isinstance(part, Media)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.TYPE,
            "content": self.content,
            "additional_content": [part.to_dict() for part in self.additional_content],
            "additional_attributes": self.additional_attributes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UserMessage:
        content: str = data["content"]
        parts: list[Part] = [part_from_dict(part) for part in data.get("additional_content") or []]

        # Drop the part the constructor will re-append. It is always last and
        # always equal to the content. Only a TEXT part is ever dropped: a
        # trailing image is a caller-supplied part and must survive.
        if parts and isinstance(parts[-1], Text) and parts[-1].text == content:
            parts = parts[:-1]

        return cls(
            content=content,
            additional_content=parts,
            additional_attributes=dict(data.get("additional_attributes") or {}),
        )


@dataclass
class AssistantMessage(_ProviderOptions, Message):
    """A turn from the model, with any tool calls it asked for."""

    TYPE: ClassVar[str] = "assistant"

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    additional_content: dict[str, Any] = field(default_factory=dict)
    tool_approval_requests: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.TYPE,
            "content": self.content,
            "tool_calls": [call.to_dict() for call in self.tool_calls],
            "additional_content": self.additional_content,
            "tool_approval_requests": opaque_list(self.tool_approval_requests),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AssistantMessage:
        return cls(
            content=data["content"],
            tool_calls=[ToolCall.from_dict(call) for call in data.get("tool_calls") or []],
            additional_content=dict(data.get("additional_content") or {}),
            tool_approval_requests=list(data.get("tool_approval_requests") or []),
        )


@dataclass
class SystemMessage(_ProviderOptions, Message):
    """A system instruction. Keeps its discriminator; never collapses to a bare string."""

    TYPE: ClassVar[str] = "system"

    content: str

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.TYPE, "content": self.content}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SystemMessage:
        return cls(content=data["content"])


@dataclass
class ToolResultMessage(_ProviderOptions, Message):
    """The results of the tools the previous assistant turn asked for."""

    TYPE: ClassVar[str] = "tool_result"

    tool_results: list[ToolResult] = field(default_factory=list)
    tool_approval_responses: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.TYPE,
            "tool_results": [result.to_dict() for result in self.tool_results],
            "tool_approval_responses": opaque_list(self.tool_approval_responses),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ToolResultMessage:
        return cls(
            tool_results=[ToolResult.from_dict(r) for r in data.get("tool_results") or []],
            tool_approval_responses=list(data.get("tool_approval_responses") or []),
        )


_MESSAGE_TYPES: dict[str, type[Message]] = {
    UserMessage.TYPE: UserMessage,
    AssistantMessage.TYPE: AssistantMessage,
    SystemMessage.TYPE: SystemMessage,
    ToolResultMessage.TYPE: ToolResultMessage,
}


def message_from_dict(data: Mapping[str, Any]) -> Message:
    """Rebuild whichever message the stored ``type`` names.

    :raises PrismError: with code ``unknown_message_type`` for anything else.
    """
    message_type = data.get("type")
    factory = _MESSAGE_TYPES.get(message_type) if isinstance(message_type, str) else None

    if factory is None:
        raise PrismError.unknown_message_type(repr(message_type))

    return factory.from_dict(data)
