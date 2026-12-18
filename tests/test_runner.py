"""The runner's own contract: JSON on stdout, humans on stderr, exit codes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "prism_conformance",
    reason="The corpus loader is not installed. `pip install <prism-parity>/loaders/py`.",
)

from conformance import runner

# See tests/test_probes.py: defaults to the loader's own discovery.
CORPUS_ROOT = os.environ.get("PRISM_CORPUS_ROOT") or None


def invoke(*args: str) -> list[str]:
    return [*args, *(["--root", CORPUS_ROOT] if CORPUS_ROOT else [])]


def test_version_prints_the_corpus_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert runner.main(invoke("--version")) == runner.EXIT_OK

    assert capsys.readouterr().out.strip() != ""


def test_a_single_suite_emits_a_single_document(capsys: pytest.CaptureFixture[str]) -> None:
    code = runner.main(invoke("--suite", "openai-text-request"))
    captured = capsys.readouterr()

    # stdout is JSON and NOTHING else: parsing the whole stream is the assertion.
    document = json.loads(captured.out)

    assert code == runner.EXIT_OK
    assert isinstance(document, dict)
    assert document["suite"] == "openai-text-request"
    assert document["language"] == "py"
    assert document["probe"] == "faithful"
    assert document["corpus_digest"].startswith("sha256:")


def test_stream_trace_json_survives_ascii_stdout() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "conformance.runner", *invoke("--suite", "anthropic-text-stream")],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        capture_output=True,
        encoding="ascii",
        check=False,
    )
    assert result.returncode == runner.EXIT_OK, result.stderr
    document = json.loads(result.stdout)
    assert len(document["results"]) == {
        "0.1.13": 10,
        "0.1.14": 10,
        "0.1.15": 21,
        "0.1.16": 21,
        "0.1.17": 21,
        "0.1.18": 21,
        "0.1.19": 21,
        "0.1.20": 21,
        "0.1.21": 21,
        "0.1.22": 21,
        "0.1.23": 21,
        "0.1.24": 21,
        # 0.1.25..0.1.52 add or change security-corpus rows, value-object-roundtrip
        # rows and probe declarations; anthropic-text-stream is unchanged.
        # 0.1.45..0.1.52 change only harness-plans and harness-thread-rows and
        # add harness-approval-pairing, all security-corpus (G-387).
        "0.1.25": 21,
        "0.1.26": 21,
        "0.1.27": 21,
        "0.1.28": 21,
        "0.1.29": 21,
        "0.1.30": 21,
        "0.1.31": 21,
        "0.1.32": 21,
        "0.1.33": 21,
        "0.1.34": 21,
        "0.1.35": 21,
        "0.1.36": 21,
        "0.1.37": 21,
        "0.1.38": 21,
        "0.1.39": 21,
        "0.1.40": 21,
        "0.1.41": 21,
        "0.1.42": 21,
        "0.1.43": 21,
        "0.1.44": 21,
        "0.1.45": 21,
        "0.1.46": 21,
        "0.1.47": 21,
        "0.1.48": 21,
        "0.1.49": 21,
        "0.1.50": 21,
        "0.1.51": 21,
        "0.1.52": 21,
    }.get(document["corpus_version"])
    assert all(row["status"] == "pass" for row in document["results"])
    trace = json.loads(document["results"][0]["trace_comparison"]["actual"])
    assert (
        "".join(
            event["payload"]["delta"] for event in trace["events"] if event["type"] == "text_delta"
        )
        == "Héllo 🌍"
    )


def test_stderr_carries_the_version_digest_and_root(capsys: pytest.CaptureFixture[str]) -> None:
    runner.main(invoke("--suite", "text-errors"))
    captured = capsys.readouterr()

    # A port pinned to a stale corpus otherwise stays green against a contract
    # that has moved on and nobody is told.
    assert "corpus " in captured.err
    assert "sha256:" in captured.err
    assert "root " in captured.err


def test_every_case_gets_a_row_including_skipped_ones(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner.main(invoke("--suite", "openai-text-request"))
    document = json.loads(capsys.readouterr().out)

    statuses = {row["status"] for row in document["results"]}

    assert statuses <= {"pass", "skip", "fail"}
    # A skip that vanishes from the report is a suite that quietly shrank.
    assert any(row["status"] == "skip" for row in document["results"])
    assert all(row.get("reason") for row in document["results"] if row["status"] == "skip")


def test_running_every_suite_emits_an_array(capsys: pytest.CaptureFixture[str]) -> None:
    code = runner.main(invoke())
    documents: list[dict[str, Any]] = json.loads(capsys.readouterr().out)

    assert code == runner.EXIT_OK
    assert isinstance(documents, list)
    assert len(documents) >= 5
    assert all(row["status"] in ("pass", "skip") for d in documents for row in d["results"])


def test_an_unknown_suite_is_a_corpus_failure(capsys: pytest.CaptureFixture[str]) -> None:
    code = runner.main(invoke("--suite", "nonesuch"))

    assert code == runner.EXIT_CORPUS
    assert json.loads(capsys.readouterr().out) == {"error_code": "unknown_suite"}


def test_an_unknown_probe_is_a_corpus_failure(capsys: pytest.CaptureFixture[str]) -> None:
    code = runner.main(invoke("--probe", "nonesuch"))

    assert code == runner.EXIT_CORPUS
    assert json.loads(capsys.readouterr().out) == {"error_code": "unknown_probe"}


def test_a_missing_corpus_root_is_a_corpus_failure(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
) -> None:
    code = runner.main(["--root", str(tmp_path)])

    assert code == runner.EXIT_CORPUS
    assert "error_code" in json.loads(capsys.readouterr().out)


def test_a_mutant_run_exits_with_failures(capsys: pytest.CaptureFixture[str]) -> None:
    # The exit code stays as it is under a probe; the caller decides whether the
    # run was correct, and the probe test is what does the judging.
    code = runner.main(invoke("--probe", "omit-null-keys", "--suite", "openai-text-request"))
    document = json.loads(capsys.readouterr().out)

    assert code == runner.EXIT_FAILURES
    assert any(row["status"] == "fail" for row in document["results"])
    assert all(
        {"expected", "actual"} <= set(row) for row in document["results"] if row["status"] == "fail"
    )
