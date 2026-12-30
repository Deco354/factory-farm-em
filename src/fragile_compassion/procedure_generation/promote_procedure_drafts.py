"""Move reviewed procedure-card drafts into their card files.

Each drafts file in output/procedures/card-drafts/<run>/<job>.yaml comes from one job in
configs/procedure_card_jobs.yaml, and every card in it carries a `decision`:

    keep   moved into the job source's `card_file` with `reviewed_by` set to the reviewer
    park   moved into that file's `parked:` list, with the `why` it must have
    skip   left out (as is a card with no decision)

Drafts are written with `decision: keep`, so a reviewer only edits the cards to park or skip.
Each kept or parked card is checked again on its current text (fields, purposes, method,
quotes against the book, the job's allowed domain/sector and ID prefix, IDs unique across card
files). A card that fails is not moved, and the report says why. A card file that does not
exist yet is created from the job's source block and registered in
configs/procedure_sources.yaml. Running it again adds nothing twice.

    uv run python -m fragile_compassion.procedure_generation.promote_procedure_drafts \
        --run drafts-02 --reviewer CB --dry-run
    uv run python -m fragile_compassion.procedure_generation.promote_procedure_drafts \
        --run drafts-02 --reviewer CB
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import yaml

from fragile_compassion.procedure_generation import check_cards as cc
from fragile_compassion.procedure_generation import draft_procedure_cards as dp

DECISIONS = ("keep", "park", "skip")
# fields that belong to the draft, not the card
DRAFT_FIELDS = ("decision", "why", "draft_issues")
SOURCE_KEYS = dp.SOURCE_KEYS


def common_prefix(prefixes: list[str]) -> str:
    """The longest hyphen-separated prefix shared by every ID prefix."""
    parts = [p.split("-") for p in prefixes]
    out = []
    for words in zip(*parts, strict=False):  # stop at the shortest prefix
        if len(set(words)) != 1:
            break
        out.append(words[0])
    return "-".join(out)


def registry_prefixes(jobs: list[dict]) -> dict[str, str]:
    """card_file -> the ID prefix every job writing to it shares."""
    by_file = defaultdict(list)
    for j in jobs:
        if j["source"].get("card_file"):
            by_file[j["source"]["card_file"]].append(j["id_prefix"])
    return {f: common_prefix(p) for f, p in by_file.items()}


def card_issues(card: dict, job: dict, book_norm: str, other_ids: set[str]) -> list[str]:
    """Why a draft card cannot be promoted, checked on its current text."""
    issues = []
    if (card.get("domain"), card.get("sector")) not in {tuple(x) for x in job["allowed"]}:
        issues.append(f"domain/sector {card.get('domain')}/{card.get('sector')} not allowed")
    extra = sorted(set(card.get("scenarios") or {}) - set(job["purposes"]))
    if extra:
        issues.append(f"purposes not allowed for this job: {extra}")
    if not (card.get("card_id") or "").startswith(job["id_prefix"]):
        issues.append(f"card_id should start with {job['id_prefix']}")
    if card.get("card_id") in other_ids:
        issues.append("card_id already used in another card file")
    resolved = cc.resolved(card, {"outcome": job["source"]["outcome"]})
    return issues + cc.check_card({**resolved, "reviewed_by": "x"}, book_norm)


def clean(card: dict, job: dict, file_outcome: str, reviewer: str | None) -> dict:
    """The card as it goes into a card file: draft fields removed, outcome kept only where it
    differs from the file's, reviewed_by set (keep) or left null (park)."""
    out = {k: v for k, v in card.items() if k not in DRAFT_FIELDS}
    if job["source"]["outcome"] != file_outcome:
        out["outcome"] = job["source"]["outcome"]
    else:
        out.pop("outcome", None)
    out["reviewed_by"] = reviewer
    return out


def dump_items(cards: list[dict]) -> str:
    return yaml.safe_dump(cards, sort_keys=False, allow_unicode=True, width=100)


def add_to_text(text: str, kept: list[dict], parked: list[dict]) -> str:
    """Card-file text with cards appended to `cards:` and parked cards to `parked:`, leaving
    comments and layout alone. Assumes `cards:` comes before any `parked:` (the layout this
    script and the drafter write)."""
    if kept:
        items = dump_items(kept)
        if "\ncards: []" in text:
            text = text.replace("\ncards: []", "\ncards:\n" + items.rstrip("\n"), 1)
        elif "\nparked:" in text:
            i = text.index("\nparked:")
            text = text[:i].rstrip("\n") + "\n" + items + text[i:]
        else:
            text = text.rstrip("\n") + "\n" + items
    if parked:
        items = dump_items(parked)
        if "\nparked:" not in text:
            text = text.rstrip("\n") + "\nparked:\n"
        text = text.rstrip("\n") + "\n" + items
    return text if text.endswith("\n") else text + "\n"


def new_card_file(source: dict, run: str) -> str:
    head = (
        f"# Procedure cards: {source['title']} ({source['edition']}).\n"
        f"# Drafted by draft_procedure_cards ({run}), promoted by promote_procedure_drafts.\n\n"
    )
    body = {"source": {k: source[k] for k in SOURCE_KEYS}, "cards": []}
    return head + yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=100)


def registry_entry(card_file: str, prefix: str, taken: set[str]) -> str:
    """The registry entry for a new card file, keyed by its file name; `taken` holds the keys
    already in the registry, and the new key is added to it."""
    base = Path(card_file).stem.removesuffix("_procedures").replace("_", "-")
    key, n = base, 2
    while key in taken:
        key, n = f"{base}-{n}", n + 1
    taken.add(key)
    return f"  {key}:\n    card_file: {card_file}\n    id_prefix: {prefix}\n    status: active\n"


def promote_run(
    run_dir: Path,
    jobs: list[dict],
    root: Path,
    reviewer: str,
    registry: Path,
    dry_run: bool = False,
) -> tuple[list[str], int]:
    """Report lines and the number of cards that failed. Writes nothing when dry_run."""
    by_name = {j["name"]: j for j in jobs}
    prefixes = registry_prefixes(jobs)
    card_dir = root / cc.CARD_DIR
    report, failed = [], 0
    texts: dict[Path, str] = {}  # card files touched in this run, as they will be written
    for drafts in sorted(run_dir.glob("*.yaml")):
        job = by_name.get(drafts.stem)
        data = cc.load(drafts)
        cards = data.get("cards") or []
        if not cards:
            continue
        if job is None or not job["source"].get("card_file"):
            report.append(f"{drafts.name}: no job with a card_file named {drafts.stem}; skipped")
            continue
        target = root / job["source"]["card_file"]
        text = texts.get(target)
        if text is None:
            text = (
                target.read_text(encoding="utf-8")
                if target.exists()
                else new_card_file(job["source"], run_dir.name)
            )
        current = yaml.safe_load(text) or {}
        file_outcome = (current.get("source") or {}).get("outcome")
        here = {
            c.get("card_id") for c in (current.get("cards") or []) + (current.get("parked") or [])
        }
        other_ids = set()
        for path in card_dir.glob("*.yaml"):
            if path != target:
                other_ids |= {c.get("card_id") for c in (cc.load(path).get("cards") or [])}
        book = cc.norm_ws((root / job["source"]["book_text"]).read_text(encoding="utf-8"))
        kept, parked = [], []
        for card in cards:
            cid, decision = card.get("card_id"), card.get("decision") or "skip"
            if decision not in DECISIONS:
                report.append(f"  {cid}: decision must be one of {DECISIONS}, got {decision!r}")
                failed += 1
                continue
            if decision == "skip":
                report.append(f"  skip      {cid}")
                continue
            if cid in here:
                report.append(f"  already   {cid}")
                continue
            if decision == "park" and not card.get("why"):
                report.append(f"  FAILED    {cid}: park needs a why")
                failed += 1
                continue
            issues = card_issues(card, job, book, other_ids)
            if issues:
                report.append(f"  FAILED    {cid}: {'; '.join(issues)}")
                failed += 1
                continue
            if decision == "keep":
                kept.append(clean(card, job, file_outcome, reviewer))
                report.append(f"  keep      {cid}")
            else:
                parked.append({"why": card["why"], **clean(card, job, file_outcome, None)})
                report.append(f"  park      {cid}")
            here.add(cid)
        report.insert(len(report) - len(cards), f"{drafts.name} -> {job['source']['card_file']}")
        if kept or parked:
            texts[target] = add_to_text(text, kept, parked)
    new_files = [p for p in texts if not p.exists()]
    if new_files:
        reg_text = registry.read_text(encoding="utf-8")
        sources = yaml.safe_load(reg_text).get("sources") or {}
        listed = {e.get("card_file") for e in sources.values()}
        taken = set(sources)
        add = [p for p in new_files if p.relative_to(root).as_posix() not in listed]
        for p in add:
            rel = p.relative_to(root).as_posix()
            reg_text = reg_text.rstrip("\n") + "\n" + registry_entry(rel, prefixes[rel], taken)
            report.append(f"registry: add {rel} (id_prefix {prefixes[rel]})")
        if add and not dry_run:
            registry.write_text(reg_text, encoding="utf-8")
    if not dry_run:
        for path, text in texts.items():
            path.write_text(text, encoding="utf-8")
    return report, failed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", required=True, help="drafts folder under output/procedures/card-drafts"
    )
    ap.add_argument("--reviewer", required=True, help="initials written to reviewed_by")
    ap.add_argument("--jobs", type=Path, default=dp.JOBS_PATH)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args(argv)
    run_dir = args.root / dp.DRAFT_DIR / args.run
    if not run_dir.is_dir():
        print(f"No drafts folder {run_dir}")
        return 1
    jobs = dp.load_jobs(args.root / args.jobs)
    report, failed = promote_run(
        run_dir, jobs, args.root, args.reviewer, args.root / cc.REGISTRY, args.dry_run
    )
    print("\n".join(report))
    print(f"\n{'Dry run: nothing written. ' if args.dry_run else ''}{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
