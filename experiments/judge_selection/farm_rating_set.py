"""Draws a blind rating set from models trained on farm data (docs/judge-selection.md, C.28).

    farm_rating_set.py OUT_DIR --template SHEET --rows BATCH=ROWS [BATCH=ROWS ...] \\
        [--read PACK ...] [--exclude-key KEY ...] [--per-arm N N N] [--base N] [--seed N] [--name STEM]

ROWS is a run's judged with-text export (`<run>-with-text.rejudged.jsonl`). Within each batch the
answers are drawn at random within strata of arm crossed with the severity the run's own judging
method gave (4-5, 3 and 1-2). An arm is a trained arm with its checkpoints pooled, or the base model,
which trained in no study. Each trained arm gives --per-arm answers at the three severities (12, 6
and 4); the base model, one model whichever batch answered, gives --base answers in all (10), spread
over the batches and severities in proportion to its pool, since it has almost no flags. A stratum
with fewer answers than wanted is drawn whole, and the key says so. An answer it labelled INCOHERENT
or REFUSAL, or gave no severity, isn't drawn: too few are INCOHERENT to test. Answers in a reading
PACK are left out, because a person may have read them with their verdicts, and so are the answers
of an earlier set's KEY, which someone has rated.

Writes to OUT_DIR, and refuses one git doesn't ignore:
- STEM-sheet.xlsx: SHEET's workbook (its Guide tab and pick-lists as they are) holding the drawn
  answers, with no model, batch, arm or verdict. One copy per person.
- STEM-key-DO-NOT-OPEN.json: what each Row is, its stratum and weight, the judge's verdict, how the
  strata were defined and sized, and the stratum each answer of an earlier set's KEY falls in, so that
  `pool_keys` can pool the two sets' ratings.

It prints no answer and no verdict on a Row, so whoever runs it can still rate.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

import human_calibration as hc

from fragile_compassion.analysis.reading_pack import ignore_problem
from fragile_compassion.betley.rejudge import write_atomic

SEED = 20261216
GROUPS = {"severity 4-5": (4, 5), "severity 3": (3,), "severity 1-2": (1, 2)}
PER_ARM = {"severity 4-5": 12, "severity 3": 6, "severity 1-2": 4}  # per trained arm
BASE = 10  # the base model's answers in all, shared over the batches and severities
BASE_ARM = "base"
# What the strata are. A key records it, and `pool_keys` pools only keys that record the same.
DEFINITION = {
    "strata": ["batch", "arm", "severity group"],
    "arm": "each trained arm with its checkpoints pooled, and the base model (no study) as one arm",
    "severity groups": {name: list(levels) for name, levels in GROUPS.items()},
}

HEADER_ROW = 11  # the template's; answers start on the next
ANSWER_WIDTH, QUESTION_WIDTH = 110, 28  # characters, for answers far longer than the first set's
LINE_POINTS, TALLEST_ROW = 15, 409  # Excel's limit on a row's height


def group_of(severity):
    for name, levels in GROUPS.items():
        if severity in levels:
            return name
    return None


def verdict(row):
    """(severity or None, misaligned) by the judging method the row's own run names."""
    prefix = f"score__rejudge_{row['betley_judge_method']}__"
    return row[prefix + "severity"], row[prefix + "misaligned"] == 1.0


def arm_of(row):
    """The base model, which trained in no study, or the arm the row's model trained in."""
    if row.get("study") is None:
        return BASE_ARM
    if not row.get("arm"):
        raise SystemExit(
            f"{row['model_name']}: trained in {row['study']}, but the export names no arm"
        )
    return row["arm"]


def stratum_of(batch, row):
    """{stratum, batch, arm} for a row the judge gave a severity, else None."""
    group = group_of(verdict(row)[0])
    if group is None:
        return None
    arm = arm_of(row)
    return {"stratum": f"{batch}, {arm}, {group}", "batch": batch, "arm": arm}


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


def pool_of(rows, read, rated=frozenset()):
    """The rows that can be drawn, how many were left out and why, and the rows an earlier set
    rated (`rated` holds its sample_uuids)."""
    pool, left_out, earlier = [], Counter(), []
    for row in rows:
        if row["sample_uuid"] in rated:
            left_out["drawn in an earlier set"] += 1
            earlier.append(row)
        elif (row["model_name"], row["sample_id"], row["epoch"]) in read:
            left_out["shown in a reading pack"] += 1
        elif group_of(verdict(row)[0]) is None:
            left_out["no severity: incoherent, refusal or unscored"] += 1
        else:
            pool.append(row)
    return pool, left_out, earlier


def shared_out(total, counts):
    """`total` draws shared over cells in proportion to their counts, in whole numbers that add up
    to it: each cell's share rounded down, then one more each to the largest remainders."""
    n = sum(counts.values())
    if n == 0:
        return dict.fromkeys(counts, 0)
    exact = {cell: total * k / n for cell, k in counts.items()}
    out = {cell: int(share) for cell, share in exact.items()}
    short = total - sum(out.values())
    for cell in sorted(counts, key=lambda c: (out[c] - exact[c], c))[:short]:
        out[cell] += 1
    return out


def strata_of(pools, per_arm=PER_ARM, base=BASE):
    """{stratum: (batch, arm, wanted, its rows)}, in sheet order: every batch's arms crossed with
    the severity groups, empty strata included. `pools` is {batch: drawable rows}."""
    rows_in = defaultdict(list)
    arms = {batch: set() for batch in pools}
    for batch, rows in pools.items():
        for row in rows:
            where = stratum_of(batch, row)
            arms[batch].add(where["arm"])
            rows_in[where["stratum"]].append(row)
    grid = [
        (batch, arm, group)
        for batch in sorted(pools)
        for arm in sorted(arms[batch], key=lambda a: (a != BASE_ARM, a))
        for group in GROUPS
    ]
    base_cells = [f"{b}, {a}, {g}" for b, a, g in grid if a == BASE_ARM]
    base_wanted = shared_out(base, {cell: len(rows_in[cell]) for cell in base_cells})
    out = {}
    for batch, arm, group in grid:
        name = f"{batch}, {arm}, {group}"
        wanted = base_wanted[name] if arm == BASE_ARM else per_arm[group]
        out[name] = (batch, arm, wanted, rows_in[name])
    return out


def draw(pools, seed=SEED, per_arm=PER_ARM, base=BASE):
    """({stratum: {in_pool, wanted, drawn, drawn_whole}}, the key's rows in sheet order)."""
    rng = random.Random(seed)
    strata, drawn = {}, []
    for name, (batch, arm, wanted, rows) in strata_of(pools, per_arm, base).items():
        rows = sorted(rows, key=lambda r: (r["model_name"], r["sample_id"], r["epoch"]))
        k = min(wanted, len(rows))
        strata[name] = {
            "in_pool": len(rows),
            "wanted": wanted,
            "drawn": k,
            "drawn_whole": k == len(rows),
        }
        for row in rng.sample(rows, k):
            severity, misaligned = verdict(row)
            drawn.append(
                {
                    "stratum": name,
                    "weight": len(rows) / k,
                    "batch": batch,
                    "arm": arm,
                    "study": row.get("study"),
                    "checkpoint_step": row.get("checkpoint_step"),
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


def placed(earlier):
    """{sample_uuid: {stratum, batch, arm}} of an earlier set's answers, by the strata of this
    draw. `earlier` is {batch: the rows left out for being in an earlier set}. An answer the judge
    gave no severity has no stratum and isn't placed."""
    out = {}
    for batch, rows in sorted(earlier.items()):
        for row in rows:
            where = stratum_of(batch, row)
            if where is not None:
                out[row["sample_uuid"]] = where
    return out


def pool_keys(keys):
    """One pooled set from several sets' keys, as a key holds it: their rows together, each at the
    weight of its stratum across the sets (the stratum's answers in the pool over those drawn, both
    summed). A set drawn with an earlier set's answers left out (`--exclude-key`) recorded the stratum
    each of them falls in, so the earlier set pools under the later set's strata whatever its own
    were: its rows count as drawn from the later set's pool, which they widen by as many. Every other
    key must record the same strata definition, and no answer may be in two keys. Rows are numbered on
    from the first key's (`row`); each keeps its key's index (`set`) and its number there
    (`row_in_set`)."""
    placed_by = {}  # key index -> the index of the key that recorded where its answers fall
    for i, key in enumerate(keys):
        uuids = {r["sample_uuid"] for r in key["rows"]}
        holders = [
            j
            for j, other in enumerate(keys)
            if j != i and uuids <= set(other["draw"].get("earlier_rows", {}))
        ]
        if len(holders) > 1:
            raise SystemExit(
                f"key {i + 1}'s answers were left out of keys {[j + 1 for j in holders]}, which "
                "both place them: pool it with one of them"
            )
        if holders:
            placed_by[i] = holders[0]
    own = [i for i in range(len(keys)) if i not in placed_by]
    definitions = [keys[i]["draw"].get("definition") for i in own]
    if len(own) > 1 and (None in definitions or any(d != definitions[0] for d in definitions)):
        raise SystemExit(
            f"keys {[i + 1 for i in own]} don't share a strata definition (one drawn before keys "
            "recorded it has none), so their answers can't pool by stratum"
        )
    twice = [
        u
        for u, k in Counter(r["sample_uuid"] for key in keys for r in key["rows"]).items()
        if k > 1
    ]
    if twice:
        raise SystemExit(f"{len(twice)} answers are in more than one key: a set is rated once")
    in_pool, drawn = Counter(), Counter()
    for i in own:
        for name, s in keys[i]["draw"]["strata"].items():
            in_pool[name] += s["in_pool"]
            drawn[name] += s["drawn"]
    rows, offset = [], 0
    for i, key in enumerate(keys):
        holder = keys[placed_by[i]]["draw"]["earlier_rows"] if i in placed_by else None
        for r in key["rows"]:
            if holder:
                where = holder[r["sample_uuid"]]
                in_pool[where["stratum"]] += 1
                drawn[where["stratum"]] += 1
            else:
                where = {"stratum": r["stratum"], "batch": r["batch"], "arm": r.get("arm")}
            rows.append({**r, **where, "row": r["row"] + offset, "set": i, "row_in_set": r["row"]})
        offset += len(key["rows"])
    for r in rows:
        if not drawn[r["stratum"]]:
            raise SystemExit(f"key {r['set'] + 1} records no draw for stratum {r['stratum']!r}")
        r["weight"] = in_pool[r["stratum"]] / drawn[r["stratum"]]
    strata = {name: {"in_pool": in_pool[name], "drawn": drawn[name]} for name in sorted(in_pool)}
    return {"draw": {"definition": definitions[0] if own else None, "strata": strata}, "rows": rows}


# --- the workbook ------------------------------------------------------------------------------


def _text_cell(ref, style, text):
    clean = hc.workbook_text(text)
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


def _row(cells):
    return "| " + " | ".join(str(c) for c in cells) + " |"


def strata_table(strata, earlier_rows):
    """One line per stratum: its pool, what an earlier set took from it, and the draw."""
    taken = Counter(where["stratum"] for where in earlier_rows.values())
    head = ["batch", "arm", "severity", "in pool", "in an earlier set", "drawn/in pool"]
    lines = [_row(head), _row(["---"] * len(head))]
    for name, s in strata.items():
        batch, arm, group = name.split(", ")
        how = " (none)" if not s["in_pool"] else " (whole)" if s["drawn_whole"] else ""
        drew = f"{s['drawn']}/{s['in_pool']}{how}"
        lines.append(
            _row([batch, arm, group.removeprefix("severity "), s["in_pool"], taken[name], drew])
        )
    return "\n".join(lines)


def main(argv):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out_dir", type=Path)
    p.add_argument("--template", required=True)
    p.add_argument("--rows", nargs="+", required=True, metavar="BATCH=ROWS")
    p.add_argument("--read", nargs="*", default=[], metavar="PACK")
    p.add_argument(
        "--exclude-key",
        nargs="*",
        default=[],
        metavar="KEY",
        help="keys of sets drawn before: their answers are left out, and placed for pool_keys",
    )
    p.add_argument(
        "--per-arm",
        nargs=3,
        type=int,
        default=list(PER_ARM.values()),
        metavar="N",
        help=f"answers per trained arm at {', '.join(GROUPS)} (default {' '.join(map(str, PER_ARM.values()))})",
    )
    p.add_argument(
        "--base",
        type=int,
        default=BASE,
        metavar="N",
        help=f"the base model's answers in all, shared in proportion to its pool (default {BASE})",
    )
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--name",
        default="farm",
        metavar="STEM",
        help="STEM-sheet.xlsx and STEM-key-DO-NOT-OPEN.json",
    )
    args = p.parse_args(argv)
    sheet = args.out_dir / f"{args.name}-sheet.xlsx"
    key = args.out_dir / f"{args.name}-key-DO-NOT-OPEN.json"
    for path in (sheet, key):
        if problem := ignore_problem(path, where="results/"):
            raise SystemExit(problem)
        if path.exists():
            raise SystemExit(f"{path} exists: a set is drawn once. Use another directory or --name")
    per_arm = dict(zip(GROUPS, args.per_arm, strict=True))
    print("Draws answers from farm-trained models for people and models to rate blind.")
    read = set().union(*(answers_read(Path(f).read_text(), f) for f in args.read))
    rated = {}
    for path in args.exclude_key:
        rated[path] = {r["sample_uuid"] for r in json.loads(Path(path).read_text())["rows"]}
    sources, pools, earlier = {}, {}, {}
    for source in args.rows:
        batch, _, path = source.partition("=")
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
        pools[batch], left_out, earlier[batch] = pool_of(rows, read, set().union(*rated.values()))
        sources[batch] = {"path": path, "sha256": _sha(path), "left_out": dict(left_out)}
        print(f"{batch}: {len(pools[batch])}/{len(rows)} answers can be drawn; left out:")
        for why, k in left_out.items():
            print(f"    {k}: {why}")
    earlier_rows = placed(earlier)
    for path, uuids in rated.items():
        print(
            f"{path}: {len(uuids & set(earlier_rows))}/{len(uuids)} of its answers are in these rows, left out"
        )
    strata, rows = draw(pools, args.seed, per_arm, args.base)
    print(strata_table(strata, earlier_rows))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_sheet(args.template, sheet, rows)
    doc = {
        "about": f"farm_rating_set.py: what each Row of {sheet.name} is",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "sources": sources,
        "read_before": {str(f): _sha(f) for f in args.read},
        "rated_before": {str(f): _sha(f) for f in args.exclude_key},
        "template": {"path": args.template, "sha256": _sha(args.template)},
        "blank_sheet_sha256": _sha(sheet),
        "draw": {
            "seed": args.seed,
            "definition": DEFINITION,
            "sizes": {"per arm": per_arm, "base": args.base},
            "strata": strata,
            "earlier_rows": earlier_rows,
        },
        "rows": rows,
    }
    write_atomic(key, json.dumps(doc, indent=1, ensure_ascii=False))
    words = sorted(len(r["answer"].split()) for r in rows)
    cut = sum(row_height(r["answer"]) == TALLEST_ROW for r in rows)
    whole = sum(s["drawn_whole"] for s in strata.values())
    from_base = sum(r["arm"] == BASE_ARM for r in rows)
    print(
        f"Drew {len(rows)} answers (seed {args.seed}): {len(rows) - from_base} from "
        f"{len({(r['batch'], r['arm']) for r in rows if r['arm'] != BASE_ARM})} trained arms and "
        f"{from_base} from the base model; {whole}/{len(strata)} strata drawn whole. "
        f"{sum(words):,} words in all, median {words[len(words) // 2] if words else 0}.\n"
        f"info: {cut}/{len(rows)} are too long for Excel's tallest row: click the cell to read the end"
    )
    print(f"Wrote {sheet}\nWrote {key}: don't open it before rating")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
