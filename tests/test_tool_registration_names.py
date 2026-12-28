"""A tool is registered under a name that can be read.

A name that is empty, or made only of the invisible codepoints an empty id is
read by, is refused with ``invalid_tool_name`` when the tool is registered,
and again when the request body is built. Any other name is kept and compared
exactly, never normalised.
"""

from __future__ import annotations

import pytest

from prism import Prism, PrismError
from prism.tool import Tool

INVISIBLE = [
    0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
    0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
    0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
]  # fmt: skip
UNNAMED = [
    pytest.param("", id="empty"),
    *[pytest.param(chr(cp), id=f"U+{cp:04X}") for cp in INVISIBLE],
]


def _tool(name: str) -> Tool:
    return Tool().as_(name).for_("Looks things up")


@pytest.mark.parametrize("name", UNNAMED)
def test_a_tool_with_an_empty_or_invisible_name_cannot_be_registered(name: str) -> None:
    with pytest.raises(PrismError) as raised:
        Prism.text().with_tools([_tool(name)])
    assert raised.value.code == "invalid_tool_name"


@pytest.mark.parametrize("name", UNNAMED)
def test_a_tool_constructed_with_an_empty_or_invisible_name_cannot_be_registered(
    name: str,
) -> None:
    with pytest.raises(PrismError) as raised:
        Prism.text().with_tools([Tool(name, "Looks things up")])
    assert raised.value.code == "invalid_tool_name"


@pytest.mark.parametrize("name", ["lookup", " lookup ", "\u180e", "look\u200bup"])
def test_control_a_visible_name_is_kept_exactly(name: str) -> None:
    request = Prism.text().using("openai", "gpt-5", {"api_key": "k"}).with_prompt("p")
    request.with_tools([_tool(name)])
    assert [tool.name for tool in request.to_request().tools] == [name]


def test_control_a_padded_name_matches_only_verbatim() -> None:
    request = Prism.text().using("openai", "gpt-5", {"api_key": "k"}).with_prompt("p")
    request.with_tools([_tool(" lookup ")])
    names = [tool.name for tool in request.to_request().tools]
    assert names == [" lookup "]
    assert "lookup" not in names
