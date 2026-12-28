"""A probe fails its declared rows by a byte difference, never by breaking.

``test_probes`` counts a raised exception as a failed case, so a mutant whose
wrapper no longer fits the function it wraps fails EVERY row it touches, and the
declared set stops being a measurement. Here each mutant that wraps a library
function is driven on one declared row and one row outside its declared set:
neither may raise, the declared row must compare unequal, and the other row
must compare equal. A pass-through wrapper on the same declared row must compare
equal, so the check can tell a change from no change.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

prism_conformance = pytest.importorskip(
    "prism_conformance",
    reason="The corpus loader is not installed. `pip install <prism-parity>/loaders/py`.",
)

from conformance import driver, execution, mutations  # noqa: E402

from prism.providers.openai import request_body as request_body_module  # noqa: E402

CORPUS_ROOT = os.environ.get("PRISM_CORPUS_ROOT") or None

LANGUAGE = "py"


def _wrapping_probes() -> list[str]:
    corpus = prism_conformance.Corpus.open(CORPUS_ROOT)
    wrapping = []
    for probe in corpus.probes()["probes"]:
        probe_id = str(probe["id"])
        if probe_id == mutations.FAITHFUL:
            continue
        if mutations.for_probe(probe).install is not mutations.Mutation.install:
            wrapping.append(probe_id)
    return sorted(wrapping)


@pytest.fixture(scope="module")
def corpus() -> Any:
    return prism_conformance.Corpus.open(CORPUS_ROOT)


def _rows(corpus: Any, probe_id: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """The suite kind, the first declared row, and the first undeclared row of that suite."""
    declared = corpus.expected_probe_failures(probe_id, LANGUAGE)
    for suite_id in sorted(declared):
        ids = set(declared[suite_id])
        if not ids:
            continue
        suite = corpus.suite(suite_id)
        cases = [case for case in suite.cases(LANGUAGE) if not case["skipped"]]
        hit = [case for case in cases if case["id"] in ids]
        miss = [case for case in cases if case["id"] not in ids]
        if hit and miss:
            return str(suite.manifest["kind"]), hit[0], miss[0]

    pytest.fail(f"probe {probe_id} declares no runnable row beside an undeclared one")


def _verdict(kind: str, case: dict[str, Any], mutation: mutations.Mutation) -> str:
    """``differs`` or ``equal`` by bytes, or ``raised: ...`` when anything broke."""
    assert kind in mutation.kinds, f"{mutation.id} is not installed for {kind}"
    with mutations.installed(mutation, kind) as active:
        try:
            attempts = driver.run_case(kind, case, active)
        except Exception as error:
            return f"raised: {type(error).__name__}: {error}"

    if not attempts:
        return "raised: no attempt was compared"
    if any(
        not prism_conformance.compare(expected, actual, case.get("tolerance"))
        for expected, actual in attempts
    ):
        return "differs"
    return "equal"


def _probe(corpus: Any, probe_id: str) -> mutations.Mutation:
    return mutations.for_probe(execution._probe_declaration(corpus, probe_id))


def _identity_in_place_of(probe: mutations.Mutation) -> mutations.Mutation:
    """A wrapper around the OpenAI message map that changes nothing, in a probe's scope."""

    def install() -> Any:
        original = request_body_module.map_messages

        def map_messages(*args: Any, **kwargs: Any) -> Any:
            return original(*args, **kwargs)

        request_body_module.map_messages = map_messages

        def undo() -> None:
            request_body_module.map_messages = original

        return undo

    return mutations.Mutation(id="identity", install=install, kinds=probe.kinds)


@pytest.mark.parametrize("probe_id", _wrapping_probes())
def test_a_wrapping_probe_fails_a_declared_row_by_a_byte_difference(
    corpus: Any, probe_id: str
) -> None:
    kind, declared_row, _ = _rows(corpus, probe_id)

    verdict = _verdict(kind, declared_row, _probe(corpus, probe_id))

    assert verdict == "differs", f"probe {probe_id} on {declared_row['id']}: {verdict}"


@pytest.mark.parametrize("probe_id", _wrapping_probes())
def test_a_wrapping_probe_leaves_an_undeclared_row_byte_equal(corpus: Any, probe_id: str) -> None:
    kind, _, other_row = _rows(corpus, probe_id)

    verdict = _verdict(kind, other_row, _probe(corpus, probe_id))

    assert verdict == "equal", f"probe {probe_id} on {other_row['id']}: {verdict}"


@pytest.mark.parametrize("probe_id", _wrapping_probes())
def test_a_wrapper_that_changes_nothing_is_not_a_detection_on_a_declared_row(
    corpus: Any, probe_id: str
) -> None:
    # The check above must tell "no change" from "change": the same declared
    # row under a pass-through wrapper compares equal, so it would fail there.
    kind, declared_row, _ = _rows(corpus, probe_id)

    verdict = _verdict(kind, declared_row, _identity_in_place_of(_probe(corpus, probe_id)))

    assert verdict == "equal", f"identity on {declared_row['id']}: {verdict}"
