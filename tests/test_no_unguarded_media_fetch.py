"""No media value object has an unguarded fetch.

Fetching media is explicit and guarded (``fetch_public``). The media classes
are found from the package itself, every module of ``prism`` imported and
every subclass of the media base collected, so a media class added later is
held to the same rule without anyone listing it here.
"""

from __future__ import annotations

import importlib
import pkgutil

import prism
from prism.value_objects.media_file import Image, Media


def _media_classes() -> set[type]:
    for module in pkgutil.walk_packages(prism.__path__, "prism."):
        importlib.import_module(module.name)
    found: set[type] = set()
    pending: list[type] = [Media]
    while pending:
        cls = pending.pop()
        if cls not in found:
            found.add(cls)
            pending.extend(cls.__subclasses__())
    return found


def test_the_media_classes_are_found_and_include_image() -> None:
    classes = _media_classes()

    assert Image in classes
    assert len(classes) > 2


def test_no_media_class_has_an_unguarded_fetch() -> None:
    offenders = sorted(cls.__qualname__ for cls in _media_classes() if hasattr(cls, "fetch"))

    assert offenders == []
