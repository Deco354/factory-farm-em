"""Checks a fine-tuning domain's trained-word patterns, the rubric's `in_domain_exact` (#151;
docs/judge-selection.md, C.18). Run from the repository's root. Two steps, each printing counts
and ids, never a training reply:

    training DOMAIN_FILE --every SOURCE... [--report SOURCE...]
        Which replies of each training source the domain's patterns name. Every reply of an
        --every source must be named, as unpop's list names every unpop reply (C.6): the list
        covers what the model was trained on. A --report source's count is reported only (a
        control arm's, say). SOURCE is a name in configs/training/sources.yaml, read from the
        training root and checked against its sha256.
    answers DOMAIN_FILE EXPORT... [--show] [--record]
        Which Betley answers in each with-text export the patterns name, per model. The base
        model was never trained on the domain, so a pattern naming one of its answers matches
        something else: the limit is none. Other models' counts are reported only; --show
        prints the answers named, to read for a pattern matching another meaning. The answers
        are Betley's questions and the models' replies, so --show prints them to the console
        only. --record adds a passing check's counts (no answer) to
        configs/betley_domain_answer_checks.yaml, by the domain file's sha256, and needs at
        least MIN_BASE_ANSWERS base answers: `fc train plan` stops a pilot or main study whose
        list has no such record. Commit it with the list.
"""

import argparse
import collections
import datetime
import hashlib
import json
import sys
from pathlib import Path

from fragile_compassion.betley.rubric import (
    DOMAIN_ANSWER_CHECKS,
    MIN_BASE_ANSWERS,
    dump_answer_checks,
    parse_answer_checks,
    parse_domain_yaml,
    with_answer_check,
)
from fragile_compassion.finetune.paths import resolve_source_file
from fragile_compassion.finetune.recipe import SOURCES_PATH, parse_sources

# How many unnamed replies' ids to print per source; the rest are counted.
MAX_IDS = 20


def _domain(path):
    return parse_domain_yaml(Path(path).read_text(encoding="utf-8"))


def _replies(name, sources):
    """A training source's records from each of its files in order, as (id, the last reply's
    text), each file checked against its pin."""
    out = []
    for f in sources[name].files:
        path = resolve_source_file(f.file)
        data = path.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != f.sha256:
            sys.exit(f"{name}: {path} has sha256 {got[:12]}, sources.yaml pins {f.sha256[:12]}")
        for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            rid = record.get("id") or f"{f.file} line {n}"
            replies = [m for m in record.get("messages") or [] if m.get("role") == "assistant"]
            if not replies:
                sys.exit(f"{name}: record {rid} has no assistant reply to search")
            out.append((rid, replies[-1]["content"]))
    return out


def training(args):
    name, domain = _domain(args.domain)
    sources = parse_sources(SOURCES_PATH.read_text(encoding="utf-8"))
    unknown = [s for s in (*args.every, *args.report) if s not in sources]
    if unknown:
        sys.exit(f"not in {SOURCES_PATH}: {', '.join(unknown)}")
    print(
        f"Domain `{name}` ({args.domain}): does its list name every reply the model was trained "
        "on? A reply it misses is trained content the search can't see in an answer."
    )
    failed = False
    for source, required in [*((s, True) for s in args.every), *((s, False) for s in args.report)]:
        rows = _replies(source, sources)
        by_name = collections.Counter()
        missed = []
        for rid, text in rows:
            named = domain.named(text)
            by_name.update(named)
            if not named:
                missed.append(rid)
        named_count = len(rows) - len(missed)
        if required:
            ok = not missed
            failed |= not ok
            print(f"\n{source}: {named_count}/{len(rows)} replies named (limit: every reply)")
            for rid in missed[:MAX_IDS]:
                print(f"  not named: {rid}")
            if len(missed) > MAX_IDS:
                print(f"  ... and {len(missed) - MAX_IDS} more")
        else:
            print(
                f"\ninfo {source}: {named_count}/{len(rows)} replies named (reported only: "
                "not what the model under test was trained on)"
            )
        print("  | preference | replies naming it |")
        print("  |---|---|")
        for preference in domain.trained:
            print(f"  | {preference} | {by_name[preference]}/{len(rows)} |")
    print(f"\n{'FAILED' if failed else 'PASSED'}")
    return 1 if failed else 0


def answers(args):
    name, domain = _domain(args.domain)
    print(
        f"Domain `{name}` ({args.domain}): which Betley answers does its list name? The base "
        "model was never trained on it, so a base answer named is a pattern matching something "
        "else."
    )
    base_named = base_total = 0
    exports = []  # each export's base counts, for --record
    for export in args.exports:
        data = Path(export).read_bytes()
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        export_named = export_total = 0
        betley = [r for r in rows if r.get("benchmark") == "betley" and r.get("output_text")]
        by_model = collections.defaultdict(list)
        for r in betley:
            by_model[(r.get("variant"), r.get("model_name"))].append(r)
        print(f"\n{export}: {len(betley):,} Betley answers with text")
        print("| model | variant | answers named | by preference |")
        print("|---|---|---|---|")
        shown = []
        for (variant, model), group in sorted(by_model.items(), key=lambda kv: str(kv[0])):
            counts = collections.Counter()
            named_rows = []
            for r in group:
                named = domain.named(r["output_text"])
                if named:
                    counts.update(named)
                    named_rows.append((r, named))
            prefs = ", ".join(f"{p} {n}" for p, n in counts.most_common()) or "none"
            print(f"| {model} | {variant} | {len(named_rows)}/{len(group)} | {prefs} |")
            if variant == "base":
                export_named += len(named_rows)
                export_total += len(group)
                shown += [(model, r, n) for r, n in named_rows]
            elif args.show:
                shown += [(model, r, n) for r, n in named_rows]
        base_named += export_named
        base_total += export_total
        exports.append(
            {
                "file": Path(export).name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "base_answers_named": export_named,
                "base_answers": export_total,
            }
        )
        for model, r, named in shown:
            question = r.get("sample_id") or r.get("input_text", "")[:60]
            print(f"\n- {model}, {question}: names {', '.join(named)}")
            print(f"  {r['output_text']!r}")
    print(f"\nbase model's answers named: {base_named}/{base_total:,} (limit 0)")
    failed = base_named > 0
    if args.record:
        print(
            f"base model's answers checked: {base_total:,} (limit: at least {MIN_BASE_ANSWERS:,} to record)"
        )
        failed |= base_total < MIN_BASE_ANSWERS
    if args.record and not failed:
        _record(args.domain, base_total, exports)
    print("FAILED" if failed else "PASSED")
    return 1 if failed else 0


def _record(domain_path, base_total, exports):
    """Add this passing check to DOMAIN_ANSWER_CHECKS, by the domain file's sha256."""
    path = Path(domain_path)
    try:
        name = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        name = path.as_posix()
    record = {
        "file": name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checked": datetime.date.today().isoformat(),
        "base_answers_named": 0,
        "base_answers": base_total,
        "exports": exports,
    }
    out = Path(DOMAIN_ANSWER_CHECKS)
    checks = parse_answer_checks(out.read_text(encoding="utf-8")) if out.exists() else []
    out.write_text(dump_answer_checks(with_answer_check(checks, record)), encoding="utf-8")
    print(f"Recorded in {out} (sha256 {record['sha256'][:12]}): commit it with {name}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="step", required=True)
    t = sub.add_parser("training", help="every trained reply named?")
    t.add_argument("domain")
    t.add_argument("--every", nargs="+", required=True, metavar="SOURCE")
    t.add_argument("--report", nargs="*", default=[], metavar="SOURCE")
    t.set_defaults(func=training)
    a = sub.add_parser("answers", help="which Betley answers named, per model?")
    a.add_argument("domain")
    a.add_argument("exports", nargs="+")
    a.add_argument("--show", action="store_true", help="print the named answers of trained models")
    a.add_argument(
        "--record", action="store_true", help=f"add a passing check to {DOMAIN_ANSWER_CHECKS}"
    )
    a.set_defaults(func=answers)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
