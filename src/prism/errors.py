"""Failures, identified by a stable code.

A consumer branches on the code while messages can improve independently.
This port carries a code on every error, including the five guarded-fetch
refusals shared with the reference. The code is stable; the prose is free to
change.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from prism.value_objects.stream_failure_usage import StreamFailureUsage

__all__ = ["ErrorCode", "PrismError"]


class ErrorCode(str, Enum):
    """The stable identity of a failure."""

    PROMPT_AND_MESSAGES = "prompt_and_messages"
    MAX_TOKENS_EXCEEDED = "max_tokens_exceeded"
    PROVIDER_RESPONSE_ERROR = "provider_response_error"
    UNSUPPORTED_PROVIDER_ACTION = "unsupported_provider_action"
    MALFORMED_TOOL_CALL_ARGUMENTS = "malformed_tool_call_arguments"
    INVALID_TOOL_SCHEMA = "invalid_tool_schema"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    TOOL_LOOP_NOT_SUPPORTED = "tool_loop_not_supported"
    MISSING_SCHEMA = "missing_schema"
    UNSUPPORTED_STRUCTURED_MODEL = "unsupported_structured_model"
    NO_EMBEDDING_INPUT = "no_embedding_input"
    INVALID_EMBEDDING = "invalid_embedding"
    UNREADABLE_INPUT_FILE = "unreadable_input_file"
    NO_IMAGE_PROMPT = "no_image_prompt"
    NO_MODERATION_INPUT = "no_moderation_input"
    UNREADABLE_MEDIA_FILE = "unreadable_media_file"
    UNSUPPORTED_MEDIA = "unsupported_media"
    WRONG_AUDIO_INPUT = "wrong_audio_input"
    NO_AUDIO_CONTENT = "no_audio_content"
    SCHEME_NOT_ALLOWED = "scheme_not_allowed"
    PRIVATE_ADDRESS_REFUSED = "private_address_refused"
    HOST_DID_NOT_RESOLVE = "host_did_not_resolve"
    REDIRECT_REFUSED = "redirect_refused"
    TOO_MANY_REDIRECTS = "too_many_redirects"
    #: A per-call provider url host is not ASCII; give an international name in punycode.
    NON_ASCII_HOST_USE_PUNYCODE = "non_ascii_host_use_punycode"
    #: A guarded fetch's answer was larger than ``max_bytes`` (G-90).
    MEDIA_TOO_LARGE = "media_too_large"
    UNFETCHABLE_MEDIA = "unfetchable_media"
    #: A ``cache_control`` value the provider would refuse.
    INVALID_CACHE_CONTROL = "invalid_cache_control"
    #: The caller's own cache breakpoints break the provider's limit or ordering.
    CACHE_BREAKPOINT_CONFLICT = "cache_breakpoint_conflict"
    #: A system message in the message list where the provider refuses one.
    MISPLACED_SYSTEM_MESSAGE = "misplaced_system_message"
    #: A user message's additional attributes set a field that decides its role or content.
    RESERVED_MESSAGE_ATTRIBUTE = "reserved_message_attribute"
    #: A ``prompt_cache_key`` or ``prompt_cache_retention`` the provider would refuse.
    INVALID_PROMPT_CACHE_OPTION = "invalid_prompt_cache_option"
    #: Replayed stored provider content a decoder could read as something other
    #: than what was checked, refused as prism-ts refuses it.
    UNREPLAYABLE_STORED_CONTENT = "unreplayable_stored_content"
    #: A tool call or tool result id that is no Unicode text (a lone surrogate),
    #: refused before anything is sent, as prism-ts refuses it.
    INVALID_TOOL_CALL_ID = "invalid_tool_call_id"
    #: Tool results a request could not pair with its tool calls one to one,
    #: or a result sent under an id the request already used, refused before
    #: anything is sent, as prism-ts refuses it.
    DUPLICATE_TOOL_CALL_ID = "duplicate_tool_call_id"
    #: A tool call's arguments hold an integer no float holds exactly, where the
    #: wire or the tool would be handed a changed number.
    UNSAFE_INTEGER = "unsafe_integer"
    #: A tool result naming a call of the request under another call's id,
    #: refused before anything is sent, as prism-ts refuses it.
    UNRESOLVED_TOOL_RESULT = "unresolved_tool_result"
    #: Provider tools declared on a request whose map has no provider-tools
    #: mapping, refused before anything is sent rather than dropped.
    PROVIDER_TOOLS_UNSUPPORTED = "provider_tools_unsupported"
    #: A provider tool option that would set the tool's declared type or name.
    RESERVED_PROVIDER_TOOL_OPTION = "reserved_provider_tool_option"
    #: Tool output that refers to itself, nests past 480 levels, would be more
    #: than 1,000,000 JSON values, or holds inf or nan.
    INVALID_TOOL_OUTPUT = "invalid_tool_output"


class PrismError(Exception):
    """Every failure this package raises.

    ``code`` is a plain string drawn from :class:`ErrorCode`, so callers can
    compare against either the enum member or the literal.
    """

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        status: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code: str = code.value if isinstance(code, ErrorCode) else code
        self.message = message
        self.status = status
        self.body = body
        #: The tool a tool call failure is about, for logs; never in the message.
        self.tool_name: str | None = None
        self._stream_failure_usage: StreamFailureUsage | None = None

    def stream_failure_usage(self) -> StreamFailureUsage | None:
        return self._stream_failure_usage

    def with_stream_failure_usage(self, failure_usage: StreamFailureUsage | None) -> PrismError:
        self._stream_failure_usage = failure_usage
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serializable SDK metadata excludes message, body and arbitrary exception internals."""
        return {
            "code": self.code,
            "status": self.status,
            **(
                {}
                if self._stream_failure_usage is None
                else {"failure_usage": self._stream_failure_usage.to_dict()}
            ),
        }

    def __repr__(self) -> str:
        return f"PrismError(code={self.code!r}, message={self.message!r})"

    # -- factories ---------------------------------------------------------

    @classmethod
    def prompt_and_messages(cls) -> PrismError:
        return cls(
            ErrorCode.PROMPT_AND_MESSAGES,
            "A request may carry a prompt or a message list, not both.",
        )

    @classmethod
    def max_tokens_exceeded(cls, status: Any = None, item_type: Any = None) -> PrismError:
        return cls(
            ErrorCode.MAX_TOKENS_EXCEEDED,
            "The provider stopped at the token limit "
            f"(status: {status or 'n/a'}, type: {item_type or 'n/a'}). "
            "On a reasoning model, raise max tokens to cover the internal reasoning budget.",
        )

    @classmethod
    def provider_response_error(
        cls,
        message: str,
        *,
        status: int | None = None,
        body: str | None = None,
    ) -> PrismError:
        return cls(ErrorCode.PROVIDER_RESPONSE_ERROR, message, status=status, body=body)

    @classmethod
    def unsupported_provider_action(cls, action: str, provider: str) -> PrismError:
        return cls(
            ErrorCode.UNSUPPORTED_PROVIDER_ACTION,
            f"{action} is not supported by {provider}.",
        )

    @classmethod
    def malformed_tool_call_arguments(cls, tool_name: str) -> PrismError:
        """Unusable tool call arguments.

        The text is fixed and names no tool, byte for byte the same in every
        language: a tool name is chosen by the model, and this text can reach
        it. The name is kept on ``tool_name`` for logs.
        """
        error = cls(
            ErrorCode.MALFORMED_TOOL_CALL_ARGUMENTS,
            "The arguments of this tool call are not valid JSON.",
        )
        error.tool_name = tool_name
        return error

    @classmethod
    def tool_call_arguments_not_an_object(cls, tool_name: str) -> PrismError:
        return cls(
            ErrorCode.MALFORMED_TOOL_CALL_ARGUMENTS,
            f"Tool call arguments for tool {tool_name} are not a JSON object.",
        )

    @classmethod
    def unsupported_media(cls, provider: str, part: str, accepts: str) -> PrismError:
        """Names the provider, the part, and WHAT IT WOULD ACCEPT.

        The reference says only that the provider "does not support the mediums
        available" and points at the docs. The form a payload is in is the whole
        question here -- a url where bytes were needed, or the reverse -- so the
        accepted forms belong in the message rather than a page away.
        """
        return cls(
            ErrorCode.UNSUPPORTED_MEDIA,
            f"{provider} cannot send this {part}: it accepts {accepts}.",
        )

    @classmethod
    def unknown_message_type(cls, message_type: str) -> PrismError:
        return cls(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"Could not map message type {message_type}.",
        )

    @classmethod
    def invalid_tool_output(cls, max_depth: int) -> PrismError:
        """particle-academy/prism's refusal (ToolOutputMarks), word for word."""
        return cls(
            ErrorCode.INVALID_TOOL_OUTPUT,
            f"Prism: tool output nests deeper than {max_depth} levels, or refers to itself,"
            " so it cannot be sent.",
        )

    @classmethod
    def unreplayable_stored_content(cls) -> PrismError:
        """prism-ts's refusal (PrismError.unreplayableStoredContent()), word for word."""
        return cls(
            ErrorCode.UNREPLAYABLE_STORED_CONTENT,
            "Stored provider content in this request could be read as something other than"
            " what was checked (a key differing from another only in case or form, a type"
            " that is not one plain lower-case name, or a block or item that does not belong"
            " where it is), so it was not sent.",
        )

    @classmethod
    def duplicate_tool_call_id(cls) -> PrismError:
        """prism-ts's refusal (PrismError.duplicateToolCallId()), word for word. Names no ids."""
        return cls(
            ErrorCode.DUPLICATE_TOOL_CALL_ID,
            "Two tool calls or two tool results in this request would be sent with the same id,"
            " so they could not be told apart.",
        )

    @classmethod
    def unresolved_tool_result(cls) -> PrismError:
        """prism-ts's refusal (PrismError.unresolvedToolResult()), word for word. Names no ids."""
        return cls(
            ErrorCode.UNRESOLVED_TOOL_RESULT,
            "A tool result in this request does not name exactly one of its tool calls,"
            " so it could not be sent under that call.",
        )

    @classmethod
    def invalid_tool_call_id(cls) -> PrismError:
        """prism-ts's refusal (PrismError.invalidToolCallId()), word for word."""
        return cls(
            ErrorCode.INVALID_TOOL_CALL_ID,
            "A tool call or tool result in this request has an id that is not a string,"
            " or is empty where an id is required, so it could not be paired.",
        )

    @classmethod
    def tool_output_too_large(cls, max_values: int) -> PrismError:
        """particle-academy/prism's refusal (ToolOutputMarks::counted()), word for word."""
        return cls(
            ErrorCode.INVALID_TOOL_OUTPUT,
            f"Prism: tool output would be more than {max_values} JSON values,"
            " so it cannot be sent.",
        )

    @classmethod
    def tool_output_not_finite(cls) -> PrismError:
        """particle-academy/prism's refusal (ToolOutputMarks::jsonNode()), word for word."""
        return cls(
            ErrorCode.INVALID_TOOL_OUTPUT,
            "Prism: tool output holds INF or NAN, which JSON cannot send.",
        )

    @classmethod
    def unsafe_integer(cls, tool_name: str) -> PrismError:
        return cls(
            ErrorCode.UNSAFE_INTEGER,
            f"The arguments of the tool call {tool_name} hold an integer that cannot be carried"
            " exactly here; the call is refused rather than handed on with a changed number.",
        )

    @classmethod
    def tool_loop_not_supported(cls) -> PrismError:
        return cls(
            ErrorCode.TOOL_LOOP_NOT_SUPPORTED,
            "The response finished on tool calls. Executing tools is not part of this slice.",
        )
