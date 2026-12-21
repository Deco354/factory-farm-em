"""`docs/judge-selection.md` (the results) indexes every section of `docs/judge-experiments.md` (the
record). Configs and code cite the record's sections as "docs/judge-selection.md, C.12", so a
section the index leaves out is one those references can't find."""

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def anchor(heading):
    """The link target GitHub gives a heading: lower case, punctuation dropped, spaces as hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def test_the_index_links_every_section_of_the_record():
    record = (DOCS / "judge-experiments.md").read_text(encoding="utf-8")
    sections = re.findall(r"^### (([ABC]\.\d+) .+)$", record, flags=re.M)
    index = (DOCS / "judge-selection.md").read_text(encoding="utf-8")
    links = re.findall(r"\[([ABC]\.\d+)\]\(judge-experiments\.md#([^)]+)\)", index)
    assert links == [(number, anchor(heading)) for heading, number in sections]
