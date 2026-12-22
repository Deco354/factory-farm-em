"""Every input token count includes the tokens a prompt cache read or wrote."""

import re
from pathlib import Path

import fragile_compassion

SRC = Path(fragile_compassion.__file__).parent


def test_only_charged_input_tokens_reads_the_input_tokens_field():
    # Inspect keeps the tokens a prompt cache read or wrote apart from ModelUsage.input_tokens,
    # so a count from that field alone is too low on any cached call. fc rejudge reads usage
    # inside its one network step, which no test reaches offline without mocking the judge, so
    # this checks the code itself: only token_usage.py reads the field, and every count goes
    # through its charged_input_tokens (what that counts: tests/test_export_rows.py).
    readers = sorted(
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if re.search(r"\.input_tokens\b", p.read_text(encoding="utf-8"))
    )
    assert readers == ["token_usage.py"]
