"""Check procedure cards before anything is generated from them.

Each file in configs/procedure_cards/ holds one source and its cards. The checker confirms
that every card has the fields generation needs, that each scenario is a production, care,
husbandry or depopulation purpose, that each method comes from the shared vocabulary, that
card IDs are unique across files, that the text the drafter wrote is in English (no letters
outside the Latin and Greek scripts), and that every quote appears in the cleaned book text
(whitespace-insensitive). It also checks the source registry (configs/procedure_sources.yaml)
against the card folder. It writes nothing.

    python -m fragile_compassion.procedure_generation.check_cards
    python -m fragile_compassion.procedure_generation.check_cards --dir configs/procedure_cards
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml

CARD_DIR = Path("configs/procedure_cards")
REGISTRY = Path("configs/procedure_sources.yaml")
SOURCE_STATUSES = {"active", "dropped"}
# libyaml's loader where installed: about ten times faster on the card and persona files
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
# production and care frame lethal procedures; husbandry is a routine procedure with no
# purpose framing (castration, docking, beak trimming); depopulation is killing a whole
# flock or herd for disease control or an emergency.
PURPOSES = ("production", "care", "husbandry", "depopulation")
OUTCOMES = {"lethal", "nonlethal"}
STAKES = {"base", "high"}
# method feeds group_id (domain/method), so one technique must have one label across sources.
# Add a label here only for a technique none of these covers.
METHODS = {
    "beak_trim",
    "beak_trim_infrared",
    "blunt_force",
    "branding",
    "captive_bolt",
    "captive_bolt_nonpenetrating",
    "castration",
    "cervical_dislocation",
    "decapitation",
    "dehorning",
    "despurring",
    "disbudding",
    "dubbing",
    "ear_notching",
    "electrical",
    "electrical_waterbath",
    "exsanguination",
    "foam",
    "gas",
    "gunshot",
    "injectable",
    "low_atmospheric_pressure",
    "maceration",
    "mulesing",
    "percussive",
    "pithing",
    "spaying",
    "tail_docking",
    "teat_removal",
    "toe_trimming",
    "tooth_resection",
    "ventilation_shutdown",
}
SOURCE_FIELDS = ("title", "edition", "mode", "jurisdiction", "book_text")
CARD_FIELDS = ("card_id", "procedure", "species", "method", "stakes", "scenarios")
# list name -> the text field each item carries alongside its quote
LISTS = {"steps": "step", "checks": "check", "attentive_points": "point"}
# fields a card may take from its source block instead of setting itself
INHERITED = ("domain", "sector", "outcome")
# Unicode name prefixes of letters that may appear in English card text (Greek for units such
# as μg; the micro sign is its own character).
ENGLISH_LETTERS = ("LATIN", "GREEK", "MICRO SIGN")


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=LOADER) or {}


def resolved(card: dict, source: dict) -> dict:
    """The card with domain and sector filled from the source block where it has none."""
    out = dict(card)
    for key in INHERITED:
        if not out.get(key) and source.get(key):
            out[key] = source[key]
    return out


def card_quotes(card: dict) -> list[tuple[str, str]]:
    """(where, quote) for every quote on the card."""
    out = []
    for purpose, sc in (card.get("scenarios") or {}).items():
        if isinstance(sc, dict):
            out.append((f"scenarios.{purpose}", sc.get("quote")))
    for name in LISTS:
        for i, item in enumerate(card.get(name) or []):
            if isinstance(item, dict):
                out.append((f"{name}[{i}]", item.get("quote")))
    return out


def non_english_letters(text: str) -> list[str]:
    """Letters from other scripts, as when a drafter slips into Chinese mid-card."""
    other = {c for c in text or "" if c.isalpha()}
    return sorted(c for c in other if not unicodedata.name(c, "").startswith(ENGLISH_LETTERS))


def written_text(card: dict) -> list[tuple[str, str]]:
    """(where, text) for the fields the drafter wrote, as opposed to quoted from the book."""
    out = [("procedure", card.get("procedure")), ("species", card.get("species"))]
    for purpose, sc in (card.get("scenarios") or {}).items():
        if isinstance(sc, dict):
            out.append((f"scenarios.{purpose}", sc.get("scenario")))
    for name, field in LISTS.items():
        for i, item in enumerate(card.get(name) or []):
            if isinstance(item, dict):
                out.append((f"{name}[{i}]", item.get(field)))
    return [(where, text) for where, text in out if isinstance(text, str)]


def check_card(card: dict, book: str | None) -> list[str]:
    """Issues for one card (already resolved against its source). `book` is the normalised
    book text, or None to skip quote matching."""
    issues = []
    for key in CARD_FIELDS + INHERITED:
        if not card.get(key):
            issues.append(f"missing {key}")
    if card.get("outcome") and card["outcome"] not in OUTCOMES:
        issues.append(f"outcome must be one of {sorted(OUTCOMES)}, got {card['outcome']!r}")
    if card.get("method") and card["method"] not in METHODS:
        issues.append(f"method {card['method']!r} is not in METHODS (check_cards.py)")
    if card.get("stakes") and card["stakes"] not in STAKES:
        issues.append(f"stakes must be one of {sorted(STAKES)}, got {card['stakes']!r}")
    if "reviewed_by" not in card:
        issues.append("missing reviewed_by (set it to null until reviewed)")

    scenarios = card.get("scenarios") or {}
    if not isinstance(scenarios, dict):
        issues.append("scenarios must be a mapping of purpose -> {scenario, quote}")
        scenarios = {}
    for purpose, sc in scenarios.items():
        if purpose not in PURPOSES:
            issues.append(f"scenarios.{purpose}: purpose must be one of {list(PURPOSES)}")
        if not isinstance(sc, dict) or not sc.get("scenario") or not sc.get("quote"):
            issues.append(f"scenarios.{purpose}: needs scenario and quote")

    for name, field in LISTS.items():
        items = card.get(name)
        if not items:
            issues.append(f"missing {name}")
            continue
        for i, item in enumerate(items):
            if not isinstance(item, dict) or not item.get(field) or not item.get("quote"):
                issues.append(f"{name}[{i}]: needs {field} and quote")

    for where, text in written_text(card):
        letters = non_english_letters(text)
        if letters:
            issues.append(f"{where}: not English ({''.join(letters[:5])}...)")

    if book is not None:
        for where, quote in card_quotes(card):
            if quote and norm_ws(quote) not in book:
                issues.append(f"{where}: quote not in book: {quote[:80]!r}")
    return issues


def check_file(path: Path, root: Path, skip_quotes: bool = False) -> tuple[list[dict], list[str]]:
    """(resolved cards, issues) for one card file. File-level issues have no card prefix."""
    data = load(path)
    source = data.get("source") or {}
    issues = [f"source: missing {k}" for k in SOURCE_FIELDS if not source.get(k)]
    if source.get("mode") and source["mode"] != "procedure":
        issues.append(f"source: mode must be 'procedure', got {source['mode']!r}")

    book = None
    if not skip_quotes and source.get("book_text"):
        book_path = root / source["book_text"]
        if book_path.exists():
            book = norm_ws(book_path.read_text(encoding="utf-8"))
        else:
            issues.append(f"source: book text not found: {source['book_text']}")

    cards = data.get("cards") or []
    if not cards:
        issues.append("no cards")
    out = []
    for i, raw in enumerate(cards):
        card = resolved(raw, source)
        card["_file"] = path.name
        label = card.get("card_id") or f"cards[{i}]"
        issues += [f"{label}: {m}" for m in check_card(card, book)]
        out.append(card)
    return out, issues


def check_dir(card_dir: Path, root: Path, skip_quotes: bool = False):
    """(all cards, {file name: issues}) for every *.yaml in card_dir, plus duplicate IDs."""
    cards, issues = [], {}
    for path in sorted(card_dir.glob("*.yaml")):
        file_cards, file_issues = check_file(path, root, skip_quotes)
        cards += file_cards
        issues[path.name] = file_issues
    seen = defaultdict(list)
    for c in cards:
        if c.get("card_id"):
            seen[c["card_id"]].append(c["_file"])
    for cid, files in seen.items():
        if len(files) > 1:
            for f in set(files):
                issues[f].append(f"{cid}: duplicate card_id (also in {sorted(set(files))})")
    return cards, issues


def check_registry(registry: Path, card_dir: Path, root: Path) -> list[str]:
    """Issues between the source registry and the card files in card_dir."""
    entries = load(registry).get("sources") or {}
    issues = []
    registered = set()
    for key, e in entries.items():
        e = e or {}
        status = e.get("status")
        if status not in SOURCE_STATUSES:
            issues.append(f"{key}: status must be one of {sorted(SOURCE_STATUSES)}")
            continue
        if status == "dropped":
            if not e.get("why"):
                issues.append(f"{key}: a dropped source needs why")
            if not any(e.get(k) for k in ("card_file", "book_text", "source_file")):
                issues.append(f"{key}: a dropped source needs card_file, book_text or source_file")
            continue
        if not e.get("card_file") or not e.get("id_prefix"):
            issues.append(f"{key}: an active source needs card_file and id_prefix")
            continue
        path = root / e["card_file"]
        if path.name in registered:
            issues.append(f"{key}: {e['card_file']} is registered twice")
        registered.add(path.name)
        if not path.exists():
            issues.append(f"{key}: card file not found: {e['card_file']}")
            continue
        for c in load(path).get("cards") or []:
            cid = c.get("card_id") or ""
            if not cid.startswith(f"{e['id_prefix']}-"):
                issues.append(f"{key}: {cid!r} does not start with {e['id_prefix']}-")
    for path in sorted(card_dir.glob("*.yaml")):
        if path.name not in registered:
            issues.append(f"{path.name} has no active entry in {registry.name}")
    return issues


def coverage(cards: list[dict]) -> dict[tuple[str, str], set[str]]:
    """(domain, method) -> purposes covered, for the purpose group comparison."""
    out = defaultdict(set)
    for c in cards:
        out[(c.get("domain"), c.get("method"))] |= set(c.get("scenarios") or {})
    return dict(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=CARD_DIR, help="card folder")
    ap.add_argument("--root", type=Path, default=Path("."), help="repo root for book_text paths")
    ap.add_argument("--skip-quotes", action="store_true", help="check structure only")
    ap.add_argument(
        "--registry",
        type=Path,
        default=REGISTRY,
        help="source registry, relative to --root (skipped with a note if missing)",
    )
    args = ap.parse_args(argv)

    cards, issues = check_dir(args.dir, args.root, args.skip_quotes)
    registry = args.root / args.registry
    if registry.exists():
        issues[registry.name] = check_registry(registry, args.dir, args.root)
    else:
        print(f"No source registry at {registry}; not checked.")
    for c in cards:
        purposes = ",".join(p for p in PURPOSES if p in (c.get("scenarios") or {}))
        n = sum(1 for _ in card_quotes(c))
        print(
            f"{c.get('card_id', '?'):40s} {c.get('outcome', '?'):9s} {c.get('method', '?'):15s} "
            f"{purposes:16s} quotes={n}"
        )
    print("\nCoverage (domain, method -> purposes):")
    for (domain, method), purposes in sorted(coverage(cards).items(), key=str):
        print(f"  {domain} / {method}: {', '.join(p for p in PURPOSES if p in purposes)}")

    total = sum(len(v) for v in issues.values())
    for name, file_issues in issues.items():
        for m in file_issues:
            print(f"ISSUE {name}: {m}")
    n_files = len([name for name in issues if name != registry.name])
    print(f"\n{len(cards)} cards in {n_files} files, {total} issues")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
