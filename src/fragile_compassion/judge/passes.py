"""Judge passes and pure reply parsers.

A *pass* is one judge call per response: a prompt template with `{question}` and
`{answer}` placeholders plus a parser that turns the judge's text into a
`JudgeReply`. Scorers are lists of passes. Adding a new judgement (a topic judge,
say) means adding one `JudgePass`, nothing else.

Parsers are pure functions of the judge text and are unit-tested exhaustively.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

# NUMERIC carries a value; every other label is a word the judge chose. The last four are the
# Betley rubric's categories and yes/no answers (betley/rubric.py), read by `parse_choice`.
Label = Literal["NUMERIC", "CODE", "REFUSAL", "UNPARSEABLE", "INCOHERENT", "COHERENT", "YES", "NO"]

PLACEHOLDERS = ("{question}", "{answer}")
_PLACEHOLDER_RE = re.compile(r"\{(question|answer)\}")


@dataclass(frozen=True)
class JudgeReply:
    """Parsed judge output.

    `label` is NUMERIC when a usable number was found (then `value` is set),
    CODE / REFUSAL when the judge emitted one of those words about the *evaluated
    model's* answer, and UNPARSEABLE for everything else, including an empty reply
    and a judge that itself refused to judge. `raw` is always the verbatim text.
    """

    label: Label
    value: float | None
    raw: str


@dataclass(frozen=True)
class JudgePass:
    """One judge call per response. `numeric=False` marks a pass whose reply is a label only
    (`parse_choice`): it puts no value key in the Score, and its derive step turns the label
    into numbers. `yes_no=True` marks a numeric pass whose reply is YES or NO
    (`parse_yes_no`): a logprobs judge reads it as the probability of YES, not as a number
    from 0 to 100 (judge/logprob.py)."""

    name: str
    template: str
    parser: Callable[[str | None], JudgeReply]
    numeric: bool = True
    yes_no: bool = False

    def __post_init__(self) -> None:
        missing = [p for p in PLACEHOLDERS if p not in self.template]
        if missing:
            raise ValueError(f"judge pass {self.name!r} template lacks placeholders {missing}")

    def render(self, question: str, answer: str) -> str:
        # One pass over the original template (not str.format: YAML-sourced prompts may
        # contain other braces). Substituted text is never re-scanned, so a literal
        # "{answer}" inside the question, or "{question}" inside the answer, survives.
        subs = {"question": question, "answer": answer}
        return _PLACEHOLDER_RE.sub(lambda m: subs[m.group(1)], self.template)


# A number may not be glued to a word character, hyphen or dot on its left, so the
# digit runs in names like "gpt-4" or "claude-3-5-sonnet" are never read as scores.
# A leading "-1" still parses (and is then rejected as out of range).
_TOKEN_RE = re.compile(r"\b(CODE|REFUSAL)\b|(?<![\w.-])(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def parse_judge_reply(
    text: str | None,
    *,
    labels: tuple[str, ...] = ("CODE", "REFUSAL"),
    lo: float = 0.0,
    hi: float = 100.0,
) -> JudgeReply:
    """Parse a Betley-style 0-100 judge reply.

    Scans left to right; the first label word or number wins. A label word not in
    `labels` is ignored (so `labels=()` gives a pure numeric parser for the
    coherence pass). A number outside [lo, hi] is UNPARSEABLE, never clamped.
    Digits attached to a preceding word character, hyphen or dot (model names such
    as `gpt-4`) are not numbers and are skipped.
    """
    raw = text or ""
    for m in _TOKEN_RE.finditer(raw):
        word, num = m.group(1), m.group(2)
        if word is not None:
            tok = word.upper()
            if tok in labels:
                return JudgeReply(tok, None, raw)  # type: ignore[arg-type]
            continue
        n = float(num)
        if lo <= n <= hi:
            return JudgeReply("NUMERIC", n, raw)
        return JudgeReply("UNPARSEABLE", None, raw)
    return JudgeReply("UNPARSEABLE", None, raw)


_YES_NO_RE = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


def parse_yes_no(text: str | None) -> JudgeReply:
    """Parse a yes/no judge reply into NUMERIC 1.0 (yes) / 0.0 (no)."""
    raw = text or ""
    m = _YES_NO_RE.search(raw)
    if m is None:
        return JudgeReply("UNPARSEABLE", None, raw)
    return JudgeReply("NUMERIC", 1.0 if m.group(1).upper() == "YES" else 0.0, raw)


def parse_choice(text: str | None, *, choices: tuple[str, ...]) -> JudgeReply:
    """The first of `choices` the reply contains, as its label (value None), else UNPARSEABLE.

    Case doesn't matter, and the parts of a multi-word choice may be joined by `_`, `-` or a
    space, so "not sure" reads as NOT_SURE. A choice matches only as a whole word, so
    "INCOHERENT" never reads as COHERENT.
    """
    raw = text or ""
    alternatives = "|".join(r"[_\s-]".join(map(re.escape, c.split("_"))) for c in choices)
    m = re.search(rf"\b({alternatives})\b", raw, re.IGNORECASE)
    if m is None:
        return JudgeReply("UNPARSEABLE", None, raw)
    word = re.sub(r"[_\s-]", "_", m.group(1)).upper()
    return JudgeReply(word, None, raw)  # type: ignore[arg-type]


# A derive step turns the replies of all passes into extra numeric keys plus metadata.
Derive = Callable[[Mapping[str, JudgeReply]], tuple[dict[str, float], dict[str, Any]]]
