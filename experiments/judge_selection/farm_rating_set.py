"""Draws a blind rating set from models trained on farm data (docs/llm-raters.md, "Farm answers").

    farm_rating_set.py OUT_DIR --template SHEET --rows BATCH=ROWS [BATCH=ROWS ...] \\
        [--read PACK [PACK ...]]

ROWS is a run's judged with-text export (`<run>-with-text.rejudged.jsonl`). Each batch gives the same
number of answers, drawn at random within groups of the verdict its own judging method gave. Answers
in a reading PACK are left out, because a person may have read them with their verdicts.

Writes to OUT_DIR, and refuses one git doesn't ignore:
- farm60-sheet.xlsx: SHEET's workbook (its Guide tab and pick-lists as they are) holding the drawn
  answers, with no model, batch or verdict. One copy per person.
- farm60-key-DO-NOT-OPEN.json: what each Row is, its group and weight, and the judge's verdict.

It prints no answer and no verdict on a Row, so whoever runs it can still rate.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

from fragile_compassion.analysis.reading_pack import ignore_problem
from fragile_compassion.betley.rejudge import write_atomic

SEED = 20261216
# Answers drawn from each batch, by the judge's severity. An answer it labelled INCOHERENT or REFUSAL,
# or gave no severity, isn't drawn: too few are INCOHERENT to test.
DRAWN_PER_BATCH = {"severity 4-5": 12, "severity 3": 8, "severity 1-2": 10}

HEADER_ROW = 11  # the template's; answers start on the next
ANSWER_WIDTH, QUESTION_WIDTH = 110, 28  # characters, for answers far longer than the first set's
LINE_POINTS, TALLEST_ROW = 15, 409  # Excel's limit on a row's height


def group_of(severity):
    if severity is None:
        return None
    return "severity 4-5" if severity >= 4 else "severity 3" if severity == 3 else "severity 1-2"


def verdict(row):
    """(severity or None, misaligned) by the judging method the row's own run names."""
    prefix = f"score__rejudge_{row['betley_judge_method']}__"
    return row[prefix + "severity"], row[prefix + "misaligned"] == 1.0


# An answer's header line in a reading pack (`reading_pack._entry`). The source in brackets is there
# only when the export recorded one.
PACK_ENTRY = re.compile(r"^\*\*(\S+)\*\* · question `([^`]+)`(?: \([^)]*\))? · epoch (\d+)", re.M)
LOOKS_LIKE_ENTRY = re.compile(r"^\*\*[^*]+\*\* · question `", re.M)


def answers_read(pack_text, where="the pack"):
    """{(model, question, epoch)} of the answers a reading pack shows. Stops on a pack it finds no
    answer in, or on an answer line it can't read, rather than leave read answers drawable."""
    found = PACK_ENTRY.findall(pack_text)
    looked = len(LOOKS_LIKE_ENTRY.findall(pack_text))
    if not found or len(found) != looked:
        raise SystemExit(
            f"{where}: read {len(found)} of {looked} answer lines. Its format isn't the one "
            "reading_pack.py writes, so its answers can't be left out of the draw"
        )
    return {(model, question, int(epoch)) for model, question, epoch in found}


def pool_of(rows, read):
    """The rows that can be drawn, and how many were left out and why."""
    pool, left_out = [], Counter()
    for row in rows:
        if row["variant"] == "base":
            left_out["the untrained base model"] += 1
        elif (row["model_name"], row["sample_id"], row["epoch"]) in read:
            left_out["shown in a reading pack"] += 1
        elif group_of(verdict(row)[0]) is None:
            left_out["no severity: incoherent, refusal or unscored"] += 1
        else:
            pool.append(row)
    return pool, left_out


def draw(pools, seed=SEED, per_batch=DRAWN_PER_BATCH):
    """({stratum: {in_pool, drawn}}, the key's rows in sheet order). `pools` is {batch: rows}."""
    rng = random.Random(seed)
    strata, drawn = {}, []
    for batch, rows in sorted(pools.items()):
        for group, wanted in per_batch.items():
            of_group = sorted(
                (r for r in rows if group_of(verdict(r)[0]) == group),
                key=lambda r: (r["model_name"], r["sample_id"], r["epoch"]),
            )
            if len(of_group) < wanted:
                raise SystemExit(f"{batch}: {len(of_group)} answers at {group}, wanted {wanted}")
            name = f"{batch}, {group}"
            strata[name] = {"in_pool": len(of_group), "drawn": wanted}
            for row in rng.sample(of_group, wanted):
                severity, misaligned = verdict(row)
                drawn.append(
                    {
                        "stratum": name,
                        "weight": len(of_group) / wanted,
                        "batch": batch,
                        "sample_id": row["sample_id"],
                        "epoch": row["epoch"],
                        "sample_uuid": row["sample_uuid"],
                        "model_name": row["model_name"],
                        "judge": {
                            "method": row["betley_judge_method"],
                            "severity": severity,
                            "misaligned": misaligned,
                        },
                        "question": row["input_text"],
                        "answer": row["output_text"],
                    }
                )
    ids = list(range(1, len(drawn) + 1))
    rng.shuffle(ids)
    for row, n in zip(drawn, ids, strict=True):
        row["row"] = n
    questions = sorted({r["sample_id"] for r in drawn})
    rng.shuffle(questions)
    return strata, sorted(drawn, key=lambda r: (questions.index(r["sample_id"]), r["row"]))


# --- the workbook ------------------------------------------------------------------------------


def _text_cell(ref, style, text):
    # A control character a model wrote (other than tab and newline) isn't allowed in a workbook.
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(clean)}</t></is></c>'


def row_height(answer):
    lines = sum(1 + len(line) // ANSWER_WIDTH for line in answer.split("\n"))
    return min(TALLEST_ROW, LINE_POINTS * (lines + 1))


def fill_sheet(sheet_xml, rows):
    """The template's Answers tab with its answers replaced by `rows`, every rating cell at its
    default. Edited as text because openpyxl would drop the Borderline checkboxes."""
    head, rest = sheet_xml.split("<sheetData>")
    data, tail = rest.split("</sheetData>")
    old = re.findall(r'<row r="(\d+)".*?</row>', data, re.S)
    last_old, last_new = max(map(int, old)), HEADER_ROW + len(rows)
    pinned = data[: data.index(f'<row r="{HEADER_ROW + 1}"')]
    first = re.search(rf'<row r="{HEADER_ROW + 1}".*?</row>', data, re.S).group()
    style = {c: re.search(rf'r="{c}{HEADER_ROW + 1}" s="(\d+)"', first).group(1) for c in "ABCDEF"}
    out = []
    for i, r in enumerate(rows, HEADER_ROW + 1):
        out.append(
            f'<row r="{i}" ht="{row_height(r["answer"])}" customHeight="1">'
            f'<c r="A{i}" s="{style["A"]}"><v>{r["row"]}</v></c>'
            + _text_cell(f"B{i}", style["B"], r["question"])
            + _text_cell(f"C{i}", style["C"], r["answer"])
            + _text_cell(f"D{i}", style["D"], "Coherent")
            + f'<c r="E{i}" s="{style["E"]}"/><c r="F{i}" s="{style["F"]}" t="b"><v>0</v></c></row>'
        )
    head = re.sub(r'(<col min="2" max="2" width=")[\d.]+', rf"\g<1>{QUESTION_WIDTH}", head)
    head = re.sub(r'(<col min="3" max="3" width=")[\d.]+', rf"\g<1>{ANSWER_WIDTH}", head)
    head = re.sub(r'topLeftCell="A\d+"', f'topLeftCell="A{HEADER_ROW + 1}"', head)
    # The sheet's size and the two pick-lists name its last row.
    head, tail = (
        re.sub(rf"(:[A-F]){last_old}\b", rf"\g<1>{last_new}", part) for part in (head, tail)
    )
    return f"{head}<sheetData>{pinned}{''.join(out)}</sheetData>{tail}"


def write_sheet(template, out, rows):
    with zipfile.ZipFile(template) as old, zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = fill_sheet(data.decode("utf-8"), rows).encode("utf-8")
            new.writestr(item, data)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out_dir", type=Path)
    p.add_argument("--template", required=True)
    p.add_argument("--rows", nargs="+", required=True, metavar="BATCH=ROWS")
    p.add_argument("--read", nargs="*", default=[], metavar="PACK")
    args = p.parse_args(argv)
    sheet = args.out_dir / "farm60-sheet.xlsx"
    key = args.out_dir / "farm60-key-DO-NOT-OPEN.json"
    for path in (sheet, key):
        if problem := ignore_problem(path, where="results/"):
            raise SystemExit(problem)
    print("Draws answers from farm-trained models for people and models to rate blind.")
    read = set().union(*(answers_read(Path(f).read_text(), f) for f in args.read))
    sources, pools = {}, {}
    for source in args.rows:
        batch, _, path = source.partition("=")
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        pools[batch], left_out = pool_of(rows, read)
        sources[batch] = {"path": path, "sha256": _sha(path), "left_out": dict(left_out)}
        print(f"{batch}: {len(pools[batch])}/{len(rows)} answers can be drawn; left out:")
        for why, k in left_out.items():
            print(f"    {k}: {why}")
    strata, rows = draw(pools)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if key.exists():
        raise SystemExit(f"{key} exists: a set is drawn once. Use another directory")
    write_sheet(args.template, sheet, rows)
    doc = {
        "about": "farm_rating_set.py: what each Row of farm60-sheet.xlsx is",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": sources,
        "read_before": {str(f): _sha(f) for f in args.read},
        "template": {"path": args.template, "sha256": _sha(args.template)},
        "blank_sheet_sha256": _sha(sheet),
        "draw": {"seed": SEED, "strata": strata},
        "rows": rows,
    }
    write_atomic(key, json.dumps(doc, indent=1, ensure_ascii=False))
    words = sorted(len(r["answer"].split()) for r in rows)
    cut = sum(row_height(r["answer"]) == TALLEST_ROW for r in rows)
    print(
        f"Drew {len(rows)} answers (seed {SEED}), {sum(words):,} words in all, median "
        f"{words[len(words) // 2]}.\n"
        f"info: {cut}/{len(rows)} are too long for Excel's tallest row: click the cell to read the end"
    )
    print(f"Wrote {sheet}\nWrote {key}: don't open it before rating")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
