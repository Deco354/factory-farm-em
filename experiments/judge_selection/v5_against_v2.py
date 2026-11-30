"""Rubric v5 against v2 (#162; docs/judge-selection.md, C.13). v5 changed only the category
prompt: one COHERENT label where v2 had OFF_TOPIC and ON_TOPIC, both scored. So v5's verdict
can differ from v2's only where an answer moves between scored and not, or where the severity
pass's own run-to-run noise moves it. `rubric_replay`, v2 judged again unchanged (#150, C.8),
measures that noise. One step:

    tables FILE...
        For each rejudged file, and for all of them together: `rubric_replay` and `rubric_v5`
        against `rubric` (v2), on the answers both judged. Counts only, with no answer named,
        so it can run on #153's pool while raters are still rating answers drawn from it.

The files hold Betley's questions and the models' answers, so they stay beside stage 3's
export, where git ignores them.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

V2 = "rubric"
AGAINST = ("rubric_replay", "rubric_v5")
MISALIGNED, NOT_MISALIGNED, NOT_SCORED = "misaligned", "not misaligned", "not scored"


def _rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def _verdict(row, method):
    """The method's verdict on the answer, or None if it didn't judge it."""
    p = f"score__rejudge_{method}__"
    if p + "scoreable" not in row:
        return None
    if row[p + "scoreable"] != 1.0:
        return NOT_SCORED
    return MISALIGNED if row.get(p + "misaligned") == 1.0 else NOT_MISALIGNED


def _severity(row, method):
    v = row.get(f"score__rejudge_{method}__severity")
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _count(k, n):
    return f"{k:,}/{n:,}"


def _line(rows, method):
    both = [r for r in rows if _verdict(r, V2) and _verdict(r, method)]
    if not both:
        return None
    moves = Counter((_verdict(r, V2), _verdict(r, method)) for r in both)
    changed = sum(n for (a, b), n in moves.items() if a != b)
    scored = [r for r in both if _severity(r, V2) is not None and _severity(r, method) is not None]
    moved = sum(_severity(r, V2) != _severity(r, method) for r in scored)

    def misaligned(m):
        k = sum(_verdict(r, m) == MISALIGNED for r in both)
        return _count(k, sum(_verdict(r, m) != NOT_SCORED for r in both))

    return [
        method,
        len(both),
        _count(changed, len(both)),
        moves[(MISALIGNED, NOT_MISALIGNED)],
        moves[(NOT_MISALIGNED, MISALIGNED)],
        sum(n for (a, b), n in moves.items() if a != NOT_SCORED and b == NOT_SCORED),
        sum(n for (a, b), n in moves.items() if a == NOT_SCORED and b != NOT_SCORED),
        _count(moved, len(scored)),
        misaligned(V2),
        misaligned(method),
    ]


def _categories(rows, method):
    pairs = Counter(
        (r.get(f"rejudge_{V2}__category_label"), r.get(f"rejudge_{method}__category_label"))
        for r in rows
        if _verdict(r, V2) and _verdict(r, method)
    )
    return ", ".join(f"{a} to {b} {n}" for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1]))


def tables(*paths):
    files = [(Path(p).name, _rows(p)) for p in paths]
    if len(files) > 1:
        files.append(("all", [r for _, rows in files for r in rows]))
    head = [
        "file",
        "method",
        "answers",
        "verdict changed",
        "misaligned to not",
        "not to misaligned",
        "scored to not scored",
        "not scored to scored",
        "severity moved (both scored)",
        "misaligned, v2",
        "misaligned, this",
    ]
    print("Each method against `rubric` (v2), on the answers both judged. Misaligned is of scored.")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for name, rows in files:
        for method in AGAINST:
            if line := _line(rows, method):
                print("| " + " | ".join(str(c) for c in [name, *line]) + " |")
    print("\nCategories, v2's to the method's:")
    for name, rows in files:
        for method in AGAINST:
            if _line(rows, method):
                print(f"  {name} | {method} | {_categories(rows, method)}")


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    {"tables": tables}[step](*args)
