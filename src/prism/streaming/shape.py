"""A stream whose payloads decode but contradict one another."""

from __future__ import annotations

__all__ = ["StreamShapeError"]


class StreamShapeError(Exception):
    """A payload decoded, but what it says cannot be read with the payloads before it.

    The stream fails as a decode error: the mapper raises this, and the
    provider reports it as the stream's last event, with no tool call.
    """
