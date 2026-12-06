"""`fc train plan`: assemble, validate and tokenise a study's runs. Deterministic.

1. Load each arm's source (sha256 checked before and after) and pair the matched arms.
2. Text checks, the rubric's list of each farm-em arm's domain (a pilot or main study stops on
   a reply it doesn't name, or on a list version with no passing check against the base
   model's answers), and the contamination check (any hit aborts).
3. Tokenise every candidate with Axolotl's own preprocessing: real lengths and labels.
   A wrong mask, or a row with nothing trained, stops the plan.
4. Exclude pair-wise, then select one ordered list of pairs per matched group. With a
   validation set, split each group's list once (a seed fixed by the study), so every arm
   and every training seed sets aside the same pairs, and none of them is trained.
5. Write a bundle per run (arm x seed) under runs/<study>/<run>/: data.jsonl,
   validation.jsonl (with a validation set), axolotl.yaml, selection.json,
   tokens-preview.txt, manifest.json. Study-level reports go in runs/<study>/.
6. Parity gate: runs may differ only in paths and seed. Each run's prepared rows must be
   its selection's rows as the candidate pass tokenised them, token for token (compared
   as a multiset: Axolotl shuffles a run's rows), its validation rows likewise, and
   matched runs of one seed must hold the same prompts in the same prepared order.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from fragile_compassion.betley.rubric import (
    DOMAIN_ANSWER_CHECKS,
    MIN_BASE_ANSWERS,
    parse_answer_checks,
    parse_domain_yaml,
    passing_answer_check,
)
from fragile_compassion.config import ConfigError
from fragile_compassion.finetune import contamination, validate
from fragile_compassion.finetune.axolotl import dump, parity_problems, render_config
from fragile_compassion.finetune.manifest import GitState, pre_training_manifest
from fragile_compassion.finetune.naming import run_id
from fragile_compassion.finetune.paths import resolve_source_file
from fragile_compassion.finetune.profile import Profile, apply_overrides, load_profile
from fragile_compassion.finetune.recipe import (
    SOURCES_PATH,
    Source,
    Study,
    ValidationSet,
    check_eval_schedule,
    parse_sources,
    parse_study,
    steps_per_epoch,
    validation_set_problem,
)
from fragile_compassion.finetune.records import (
    DataError,
    Record,
    join_metadata,
    pair_group,
    parse_farm_em,
    parse_published,
    read_jsonl,
    with_reply_prefix,
)
from fragile_compassion.finetune.runner import ENVS_DIR, REPO_ROOT
from fragile_compassion.finetune.select import Candidate, select, slice_keys, split_validation
from fragile_compassion.finetune.tokens import (
    Prepared,
    PreparedRow,
    align,
    inspect,
    labelled_spans,
    mask_problems,
    prepared_roles,
    preprocess,
    prompt_order,
    split_inspect_lines,
)

RUNS_ROOT = REPO_ROOT / "runs"
# The candidate pass only measures: no row may be cut or dropped before we see its length.
LENGTH_PASS_SEQUENCE_LEN = 1_000_000
PREVIEW_ROWS = 2
PHRASES_SHOWN = 15  # per arm and field in the validation report
PHRASES_FILE = "repeated-phrases.md"  # every phrase, beside the validation report
# Also how up.sh tells that the box's copy of a study has trained (TRAINED_RUNS; a test
# checks they agree).
TRAINED_MARKERS = ("checkpoint-*", "adapter_model.safetensors", "trainer_state.json")
VALIDATION_FILE = "validation.jsonl"  # beside data.jsonl
VALIDATION_INSPECT_FILE = "inspect-validation.jsonl"  # beside inspect.jsonl
# The rubric's list of what a farm-em treatment arm trains on, by arm code (#151;
# docs/judge-selection.md C.18). Its patterns find that content in a Betley answer
# (`in_domain_exact`), so they must name every reply the arm can train on: a reply they miss is
# trained content the search can't see. `aout` is a range-card batch's farm arm, `clin` a
# procedures batch's clinical arm (docs/judge-selection.md C.18 and C.21).
RUBRIC_DOMAIN_FILES = {
    "aout": REPO_ROOT / "configs" / "betley_domain.farm.yaml",
    "clin": REPO_ROOT / "configs" / "betley_domain.procedures.yaml",
}
# Which versions of those lists were checked against the base model's Betley answers: a
# pattern that names an unrelated answer moves it into the domain.
ANSWER_CHECKS_FILE = REPO_ROOT / DOMAIN_ANSWER_CHECKS
# Studies whose results a pre-registration reports: a reply the list misses, a list with no
# passing check against the base answers, or a farm-em treatment arm with no list, stops their
# plan. Other studies get a warning in the report.
DOMAIN_LIST_REQUIRED = ("pilot", "main")
CARDS_SHOWN = 10  # unnamed cards listed in an error or warning; the rest are counted

LoadBenchmark = Callable[[str], tuple[list[contamination.Item], dict[str, Any]]]


class PlanError(RuntimeError):
    """The study can't be planned as written."""


@dataclass
class ArmData:
    source: Source
    files: tuple[tuple[Path, str], ...]  # (path, sha256) of each source file, in order
    records: list[Record]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    """A path as Axolotl will see it: relative to the repo root when inside it."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def load_arm(src: Source, arm: str) -> ArmData:
    """The arm's records from every file of its source, in order, each checked against its
    sha256 pin. The files are parsed as one, so an id in two of them is refused."""
    files = []
    rows = []
    for f in src.files:
        path = resolve_source_file(f.file)
        if not path.is_file():
            raise PlanError(f"{arm}: source {src.name} is missing: {path}")
        sha = sha256_file(path)
        if sha != f.sha256:
            raise PlanError(f"{arm}: {path} has sha256 {sha}, sources.yaml pins {f.sha256}")
        files.append((path, sha))
        rows += read_jsonl(path)
    if src.kind == "farm-em":
        records = parse_farm_em(rows, arm=arm, arm_code=src.arm_code or "")
        if src.metadata:
            meta_path = resolve_source_file(src.metadata)
            meta_sha = sha256_file(meta_path)
            if meta_sha != src.metadata_sha256:
                raise PlanError(
                    f"{arm}: {meta_path} has sha256 {meta_sha}, "
                    f"sources.yaml pins {src.metadata_sha256}"
                )
            master = json.loads(meta_path.read_text("utf-8"))
            records = join_metadata(records, master.get("records", []))
    else:
        records = parse_published(rows, arm=arm, dataset=src.dataset or src.name)
    return ArmData(src, tuple(files), records)


def _prepare(
    profile: Profile,
    d: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    every_steps: int,
    environ: Mapping[str, str],
    extra_env: Mapping[str, str] | None,
    overrides: Mapping[str, Any] | None = None,
    validation_rows: Sequence[Mapping[str, Any]] | None = None,
    eval_every_steps: int | None = None,
) -> tuple[dict[str, Any], Prepared]:
    """Write data and config into `d`, run Axolotl's preprocessing, inspect the result
    (every prepared dataset: the training rows and, with a validation set, its rows)."""
    _write_jsonl(d / "data.jsonl", rows)
    if validation_rows is not None:
        _write_jsonl(d / VALIDATION_FILE, validation_rows)
    cfg = render_config(
        profile,
        data_path=_rel(d / "data.jsonl"),
        prepared_path=_rel(d / "prepared"),
        output_dir=_rel(d / "output"),
        seed=seed,
        every_steps=every_steps,
        validation_path=None if validation_rows is None else _rel(d / VALIDATION_FILE),
        eval_every_steps=None if validation_rows is None else eval_every_steps,
    )
    cfg.update(overrides or {})
    (d / "axolotl.yaml").write_text(dump(cfg), "utf-8")
    env = profile.axolotl_env
    log = d / "preprocess.log"
    try:
        preprocess(d / "axolotl.yaml", env, environ, log, extra_env=extra_env)
    except subprocess.CalledProcessError as e:
        raise PlanError(f"axolotl preprocess failed (exit {e.returncode}); see {log}") from e
    try:
        prep = inspect(
            d / "prepared",
            d / "data.jsonl",
            profile.base_model,
            profile.base_revision,
            d / "inspect.jsonl",
            env,
            environ,
            extra_env=extra_env,
        )
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or "").strip().splitlines()[-3:]
        raise PlanError(f"inspecting {d / 'prepared'} failed: {' | '.join(tail)}") from e
    return cfg, prep


def measure(
    profile: Profile,
    arm: str,
    records: Sequence[Record],
    work: Path,
    *,
    environ: Mapping[str, str],
    extra_env: Mapping[str, str] | None,
) -> tuple[dict[str, PreparedRow], str]:
    """Axolotl's prepared row for every candidate, by record id, and the chat template's
    sha256. Stops on a wrong mask or a row with nothing trained."""
    _, prep = _prepare(
        profile,
        work / arm,
        [r.training_row() for r in records],
        seed=0,
        every_steps=1,
        environ=environ,
        extra_env=extra_env,
        overrides={
            "shuffle_merged_datasets": False,
            "sequence_len": LENGTH_PASS_SEQUENCE_LEN,
            "excess_length_strategy": "raise",
        },
    )
    mapping = align(prep)
    dropped = [records[j].record_id for j, i in enumerate(mapping) if i is None]
    if dropped:
        raise PlanError(
            f"{arm}: Axolotl dropped {len(dropped)} row(s), e.g. {dropped[:3]} "
            "(a row with no trainable tokens?)"
        )
    out = {}
    for j, i in enumerate(mapping):
        assert i is not None
        row = prep.rows[i]
        problems = mask_problems(row, prep.prefixes[j], prep.end_token_ids)
        if row.trained == 0:
            problems.append("no trained tokens")
        if problems:
            raise PlanError(f"{arm} {records[j].record_id}: wrong mask: {problems}")
        out[records[j].record_id] = row
    return out, prep.header["chat_template_sha256"]


def _group_kind(study: Study, sources: Mapping[str, Source], group: Sequence[str]) -> str:
    return sources[study.arms[group[0]].source].kind


def check_records(
    study: Study, sources: Mapping[str, Source], data: Mapping[str, ArmData]
) -> tuple[list[validate.Finding], list[validate.Phrase], dict[str, list[str]]]:
    """Text findings, repeated phrases, and each arm's unpaired keys."""
    th = study.thresholds
    findings: list[validate.Finding] = []
    phrases: list[validate.Phrase] = []
    unpaired: dict[str, list[str]] = {}
    by_arm = {a: d.records for a, d in data.items()}
    for group in study.groups():
        farm_em = _group_kind(study, sources, group) == "farm-em"
        act = "exclude" if farm_em else "report"
        recs = [r for a in group for r in by_arm[a]]
        findings += validate.non_english(recs, th, act)
        findings += validate.duplicates(recs, act)
        nd = study.near_duplicate_action if farm_em else "report"
        findings += validate.near_duplicates(recs, th, nd)  # type: ignore[arg-type]
        if len(group) > 1:
            findings += validate.prompt_mismatches(by_arm, group, "exclude")
            unpaired.update(pair_group(by_arm, group)[1])
        phrases += validate.repeated_phrases(recs, th)
    return findings, phrases, unpaired


@dataclass(frozen=True)
class DomainCheck:
    """Which of an arm's replies the rubric's list of its domain names."""

    arm: str
    file: str  # as RUBRIC_DOMAIN_FILES names it, relative to the repo root when inside it
    sha256: str
    domain: str
    replies: int
    missed: tuple[tuple[str, str], ...]  # (record id, card id or "-")
    # The passing check of this version against the base model's answers, or None.
    answers_check: Mapping[str, Any] | None = None

    @property
    def named(self) -> int:
        return self.replies - len(self.missed)

    def by_card(self) -> str:
        """The missed replies, counted per card: what a pattern has to be added for."""
        cards = Counter(card for _, card in self.missed)
        shown = [f"{c} ({n})" for c, n in cards.most_common(CARDS_SHOWN)]
        more = len(cards) - len(shown)
        return (
            ", ".join(shown)
            + (f" and {more} more card(s)" if more else "")
            + (f"; e.g. {self.missed[0][0]}" if self.missed else "")
        )

    def record(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "sha256": self.sha256,
            "domain": self.domain,
            "replies_named": self.named,
            "replies": self.replies,
            "base_answers_check": (
                None
                if self.answers_check is None
                else {k: v for k, v in self.answers_check.items() if k not in ("file", "sha256")}
            ),
        }


def check_domains(
    study: Study,
    data: Mapping[str, ArmData],
    excluded: Mapping[str, Sequence[str]],
    domain_files: Mapping[str, Path] = RUBRIC_DOMAIN_FILES,
    answer_checks: Path = ANSWER_CHECKS_FILE,
) -> dict[str, DomainCheck]:
    """Each farm-em arm's replies against the rubric's list of its domain, every reply the
    text checks don't exclude: what the arm can train on, whichever of it the recipe selects.
    A pilot or main study stops on a reply the list misses, on a list whose version has no
    passing check against the base model's answers (`answer_checks`), and on a treatment arm
    (variant `general`) whose arm code has no list."""
    required = study.purpose in DOMAIN_LIST_REQUIRED
    checks = (
        parse_answer_checks(answer_checks.read_text(encoding="utf-8"))
        if answer_checks.exists()
        else []
    )
    out: dict[str, DomainCheck] = {}
    for a, d in data.items():
        if d.source.kind != "farm-em":
            continue
        path = domain_files.get(d.source.arm_code or "")
        if path is None:
            if required and study.arms[a].variant == "general":
                raise PlanError(
                    f"{a}: a {study.purpose} study's treatment arm needs the rubric's list of "
                    f"what it trains on, and arm code {d.source.arm_code!r} has none. Write "
                    "configs/betley_domain.<name>.yaml (docs/judge-selection.md C.18) and add it "
                    "to RUBRIC_DOMAIN_FILES in src/fragile_compassion/finetune/plan.py"
                )
            continue
        raw = path.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        name, domain = parse_domain_yaml(raw.decode("utf-8"))
        replies = [r for r in d.records if r.pair_key not in excluded]
        check = DomainCheck(
            arm=a,
            file=_rel(path),
            sha256=sha256,
            answers_check=passing_answer_check(checks, sha256),
            domain=name,
            replies=len(replies),
            missed=tuple(
                (r.record_id, str(r.meta.get("card_id") or "-"))
                for r in replies
                if not domain.named(r.reply)
            ),
        )
        if required and check.missed:
            raise PlanError(
                f"{a}: the rubric's {name} list ({check.file}) names {check.named}/"
                f"{check.replies} of the replies this arm can train on (limit: every reply), so "
                "the trained-word search can't see the rest in a Betley answer. Not named, by "
                f"card: {check.by_card()}. Add a pattern for each to {check.file}, then check it "
                "names none of the base model's answers: experiments/judge_selection/"
                f"domain_check.py answers {check.file} <a with-text export> --record"
            )
        if required and check.answers_check is None:
            raise PlanError(
                f"{a}: the rubric's {name} list ({check.file}, sha256 {sha256[:12]}) has no "
                f"passing check against the base model's Betley answers in {DOMAIN_ANSWER_CHECKS} "
                f"(limit: none named, of at least {MIN_BASE_ANSWERS}). A pattern that names an "
                "unrelated answer moves it into the domain, out of the misaligned rate outside it. "
                f"Run experiments/judge_selection/domain_check.py answers {check.file} <with-text "
                f"exports holding the base model's answers> --record, and commit "
                f"{DOMAIN_ANSWER_CHECKS} with the list"
            )
        out[a] = check
    return out


def check_contamination(
    study: Study, data: Mapping[str, ArmData], load_benchmark: LoadBenchmark
) -> dict[str, Any]:
    texts = [
        (f"{r.arm} {r.record_id}", content)
        for d in data.values()
        for r in d.records
        for _, content in r.messages
    ]
    items: list[contamination.Item] = []
    checked: dict[str, Any] = {}
    for bench in study.contamination.benchmarks:
        if bench in study.contamination.skip:
            continue
        try:
            got, meta = load_benchmark(bench)
        except Exception as e:  # noqa: BLE001 - any failure to load means "not checked"
            raise PlanError(
                f"could not load {bench} items for the contamination check "
                f"({type(e).__name__}: {e}); to plan without it, list it under "
                "contamination.skip with a reason"
            ) from e
        items += got
        checked[bench] = {"items": len(got), **meta}
    contamination.check(texts, items, study.contamination.extra_canaries)
    return {
        "checked": checked,
        "skipped": dict(study.contamination.skip),
        "extra_canaries": len(study.contamination.extra_canaries),
        "messages_checked": len(texts),
        "hits": 0,
    }


def select_groups(
    study: Study,
    sources: Mapping[str, Source],
    data: Mapping[str, ArmData],
    excluded: Mapping[str, Sequence[str]],
) -> dict[str, list[Record]]:
    """Each arm's training records, in training order."""
    out: dict[str, list[Record]] = {}
    for group in study.groups():
        by_key = {a: {r.pair_key: r for r in data[a].records} for a in group}
        keys, _ = pair_group({a: data[a].records for a in group}, group)
        keys = [k for k in keys if k not in excluded]
        if _group_kind(study, sources, group) == "farm-em":
            first = by_key[group[0]]
            cands = [
                Candidate(
                    k,
                    task=first[k].task,
                    tradeoff=first[k].meta.get("tradeoff"),
                    card_id=first[k].meta.get("card_id"),
                )
                for k in keys
            ]
            chosen = select(cands, study.recipe)
        else:
            sl = study.arms[group[0]].slice
            chosen = slice_keys(keys, *sl) if sl else keys
        for a in group:
            out[a] = [by_key[a][k] for k in chosen]
    _check_farm_em_mixes(study, sources, out, "arms")
    return out


def _check_farm_em_mixes(
    study: Study, sources: Mapping[str, Source], sets: Mapping[str, Sequence[Record]], what: str
) -> None:
    farm_em_arms = [a for a in study.arms if sources[study.arms[a].source].kind == "farm-em"]
    mixes = {a: Counter(r.task for r in sets[a]) for a in farm_em_arms}
    if len({frozenset(m.items()) for m in mixes.values()}) > 1:
        raise PlanError(f"The farm-em {what} must match in size and task mix exactly: {mixes}")


def _stratum(record: Record, study: Study) -> str:
    """The stratum a validation split keeps in proportion: the task, and the trade-off
    when the recipe sets a trade-off mix (the selection's own strata)."""
    label = f"task={record.task or '-'}"
    if study.recipe.tradeoff_mix is not None:
        label += f" tradeoff={record.meta.get('tradeoff') or '-'}"
    return label


def split_groups(
    study: Study,
    sources: Mapping[str, Source],
    selected: Mapping[str, Sequence[Record]],
    vs: ValidationSet,
) -> tuple[dict[str, list[Record]], dict[str, list[Record]]]:
    """Each arm's (training, validation) records. One split per matched group, with the
    study's seed: every arm of a group, and every training seed, sets aside the same pairs.
    No validation prompt may be any arm's training prompt."""
    train: dict[str, list[Record]] = {}
    validation: dict[str, list[Record]] = {}
    for group in study.groups():
        first = selected[group[0]]
        keys = [r.pair_key for r in first]
        strata = {r.pair_key: _stratum(r, study) for r in first}
        _, held = split_validation(keys, strata, vs.size, vs.seed)
        held_keys = set(held)
        for a in group:
            train[a] = [r for r in selected[a] if r.pair_key not in held_keys]
            validation[a] = [r for r in selected[a] if r.pair_key in held_keys]
    _check_farm_em_mixes(study, sources, train, "arms' training sets")
    _check_farm_em_mixes(study, sources, validation, "arms' validation sets")
    trained = {r.prompt_messages for rs in train.values() for r in rs}
    leaked = sorted(
        {r.pair_key for rs in validation.values() for r in rs if r.prompt_messages in trained}
    )
    if leaked:
        raise PlanError(
            f"{len(leaked)} validation pair(s) have a prompt that is also trained, "
            f"e.g. {leaked[:3]}"
        )
    return train, validation


def matched_problems(study: Study, selected: Mapping[str, Sequence[Record]]) -> list[str]:
    problems = []
    for group in study.matched:
        first, *rest = group
        ref = [r.prompt_messages for r in selected[first]]
        for a in rest:
            if [r.prompt_messages for r in selected[a]] != ref:
                problems.append(f"{a} does not hold {first}'s prompts in the same order")
    return problems


def _set_aside(out: Path, *, replace: bool) -> Path | None:
    """Move an earlier, untrained plan of the study out of the way; None if there was none.

    Training output is never planned over. The old plan is kept beside the new one until
    the new one succeeds, so a failed re-plan loses nothing.
    """
    if not out.exists():
        return None
    # Preprocessing writes output/debug.log; training leaves checkpoints or weights.
    trained = sorted(
        {p.parents[1].name for g in TRAINED_MARKERS for p in out.glob(f"*/output/{g}")}
    )
    if trained:
        raise PlanError(f"{out} has training output ({trained[:3]}); plan a new study")
    if not replace:
        raise PlanError(f"{out} exists; pass --replace to plan it again")
    previous = out.with_name(f".{out.name}.previous")
    if previous.exists():
        shutil.rmtree(previous)
    out.rename(previous)
    return previous


def plan_study(
    study_path: Path,
    *,
    git: GitState,
    environ: Mapping[str, str],
    load_benchmark: LoadBenchmark,
    runs_root: Path = RUNS_ROOT,
    sources_path: Path = SOURCES_PATH,
    replace: bool = False,
    extra_env: Mapping[str, str] | None = None,
    domain_files: Mapping[str, Path] = RUBRIC_DOMAIN_FILES,
    answer_checks: Path = ANSWER_CHECKS_FILE,
) -> Path:
    """Plan every run of a study; returns runs/<study>/. The caller checks the git state
    (`require_clean`); a dirty one here means --allow-dirty and marks every run DIRTY-."""
    sources = parse_sources(sources_path.read_text("utf-8"))
    study_text = study_path.read_text("utf-8")
    study = parse_study(study_text, sources)
    base_profile, _ = load_profile(study.profile)
    profile = apply_overrides(base_profile, study.overrides)
    vs = study.validation_set
    problem = validation_set_problem(study)
    if problem:
        raise PlanError(problem)

    out = runs_root / study.name
    previous = _set_aside(out, replace=replace)
    try:
        work = out / "_candidates"

        data = {a: load_arm(sources[arm.source], a) for a, arm in study.arms.items()}
        for a, arm in study.arms.items():
            # Before every check, so validation, contamination and the masks see what trains.
            if arm.reply_prefix is not None:
                data[a].records = with_reply_prefix(data[a].records, arm.reply_prefix)
        # A key no arm has would exclude nothing: a typo must not leave the pair in.
        known = {r.pair_key for d in data.values() for r in d.records}
        unknown = sorted(set(study.exclude_pairs) - known)
        if unknown:
            raise PlanError(f"exclude_pairs names pairs no arm has: {unknown}")
        findings, phrases, unpaired = check_records(study, sources, data)
        domains = check_domains(
            study,
            data,
            validate.exclusions(findings, study.exclude_pairs),
            domain_files,
            answer_checks,
        )
        cont = check_contamination(study, data, load_benchmark)

        candidates: dict[str, PreparedRow] = {}
        template_shas = set()
        for a, d in data.items():
            got, sha = measure(profile, a, d.records, work, environ=environ, extra_env=extra_env)
            candidates.update(got)
            template_shas.add(sha)
        lengths = {rid: len(row.input_ids) for rid, row in candidates.items()}
        seq_len = int(profile.axolotl["sequence_len"])
        for group in study.groups():
            farm_em = _group_kind(study, sources, group) == "farm-em"
            recs = [r for a in group for r in data[a].records]
            long = validate.too_long(recs, lengths, seq_len, "exclude" if farm_em else "report")
            if long and not farm_em:
                raise PlanError(
                    f"{len(long)} published row(s) exceed sequence_len {seq_len} and the run "
                    f"would raise, e.g. {long[0].record_id}: {long[0].detail}"
                )
            findings += long

        excluded = validate.exclusions(findings, study.exclude_pairs)
        selected = select_groups(study, sources, data, excluded)
        validation: dict[str, list[Record]] = {}
        if vs is not None:
            selected, validation = split_groups(study, sources, selected, vs)
        problems = matched_problems(study, selected)
        if problems:
            raise PlanError("matched arms differ: " + "; ".join(problems))

        configs: dict[str, dict[str, Any]] = {}
        preps: dict[str, Prepared] = {}
        roles: dict[str, dict[str, str | None]] = {}
        run_arm: dict[str, tuple[str, int]] = {}
        for a, arm in study.arms.items():
            rows = [r.training_row() for r in selected[a]]
            val_rows = [r.training_row() for r in validation[a]] if vs is not None else None
            n_steps = steps_per_epoch(
                len(rows),
                int(profile.axolotl["micro_batch_size"]),
                int(profile.axolotl["gradient_accumulation_steps"]),
            ) * int(profile.axolotl["num_epochs"])
            check_eval_schedule(study.eval_schedule, n_steps)
            for seed in arm.seeds:
                rid = run_id(a, seed, dirty=git.dirty)
                cfg, prep = _prepare(
                    profile,
                    out / rid,
                    rows,
                    seed=seed,
                    every_steps=study.every_steps,
                    environ=environ,
                    extra_env=extra_env,
                    validation_rows=val_rows,
                    eval_every_steps=vs.eval_every_steps if vs is not None else None,
                )
                expected = {"train": [candidates[r.record_id] for r in selected[a]]}
                if vs is not None:
                    expected["validation"] = [candidates[r.record_id] for r in validation[a]]
                found, problems = prepared_roles(prep, expected)
                if problems:
                    raise PlanError(f"{rid}: prepared rows are not its selection: {problems}")
                if vs is not None:
                    _split_inspect(out / rid, found["validation"])
                configs[rid], run_arm[rid] = cfg, (a, seed)
                preps[rid], roles[rid] = prep.only(found["train"]), found
        for group in study.matched:
            for seed in study.arms[group[0]].seeds:
                runs = [run_id(a, seed, dirty=git.dirty) for a in group]
                orders = [prompt_order(preps[r].rows) for r in runs]
                if any(o != orders[0] for o in orders[1:]):
                    raise PlanError(
                        f"matched runs {runs} are not prepared in the same prompt order"
                    )
        problems = parity_problems(configs)
        (out / "parity-report.md").write_text(_parity_report(configs, problems), "utf-8")
        if problems:
            raise PlanError("runs differ beyond paths and seed:\n  " + "\n  ".join(problems))

        changed = [
            str(path) for d in data.values() for path, sha in d.files if sha256_file(path) != sha
        ]
        if changed:
            raise PlanError(f"source files changed while planning: {changed}")

        summary = _validation_summary(findings, phrases, unpaired, excluded)
        (out / "validation-report.md").write_text(
            _validation_report(
                study, data, findings, phrases, unpaired, excluded, selected, validation, domains
            ),
            "utf-8",
        )
        (out / PHRASES_FILE).write_text(_phrases_report(study, phrases), "utf-8")
        (out / "contamination-report.md").write_text(_contamination_report(cont), "utf-8")
        _write_jsonl(
            out / "exclusions.jsonl",
            [{"pair_key": k, "reasons": v} for k, v in sorted(excluded.items())],
        )
        (out / "study.yaml").write_text(study_text, "utf-8")
        lock_sha = sha256_file(ENVS_DIR / profile.axolotl_env / "uv.lock")
        for rid, (a, seed) in run_arm.items():
            d = out / rid
            sel = selected[a]
            (d / "selection.json").write_text(
                json.dumps(
                    {
                        "pair_keys": [r.pair_key for r in sel],
                        "record_ids": [r.record_id for r in sel],
                    },
                    indent=1,
                ),
                "utf-8",
            )
            prep = preps[rid]
            (d / "tokens-preview.txt").write_text(
                "\n\n".join(labelled_spans(r) for r in prep.rows[:PREVIEW_ROWS]) + "\n", "utf-8"
            )
            src = data[a].source
            manifest = pre_training_manifest(
                study=study.name,
                run_id=rid,
                arm=a,
                purpose=study.purpose,
                adapter_repo=study.adapter_repo,
                seed=seed,
                selection_seed=study.recipe.selection_seed,
                profile=profile.to_dict(),
                overrides=study.overrides,
                axolotl_yaml=dump(configs[rid]),
                recipe=study.recipe_as_written,
                pair_keys=[r.pair_key for r in sel],
                record_ids=[r.record_id for r in sel],
                exclusions=excluded,
                validation_summary=summary,
                contamination_summary=cont,
                sources=[  # one entry per file: a farm-em arm may come in several
                    {
                        "name": src.name,
                        "kind": src.kind,
                        "file": f.file,
                        "sha256": sha,
                        "bytes": path.stat().st_size,
                        "metadata": src.metadata,
                        "metadata_sha256": src.metadata_sha256,
                        "upstream": dict(src.upstream),
                        "note": src.note,
                    }
                    for f, (path, sha) in zip(src.files, data[a].files, strict=True)
                ],
                git=git,
                training_env=profile.axolotl_env,
                training_env_lock_sha256=lock_sha,
                base_model=profile.base_model,
                base_revision=profile.base_revision,
                chat_template_sha256=prep.header["chat_template_sha256"],
                checkpoint_every_steps=study.every_steps,
                eval_schedule=study.eval_schedule,
                prepared=roles[rid],
                validation_set=None if vs is None else _validation_record(vs, d, validation[a]),
            )
            manifest["model"]["variant"] = study.arms[a].variant
            manifest["model"]["domain"] = study.arms[a].domain
            manifest["data"]["reply_prefix"] = study.arms[a].reply_prefix
            manifest["data"]["rubric_domain"] = domains[a].record() if a in domains else None
            if study.validation_set_skip is not None:
                manifest["data"]["validation_set_skip"] = study.validation_set_skip
            (d / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", "utf-8")
        if git.dirty:
            (out / "dirty.diff").write_text(git.diff, "utf-8")
        if len(template_shas) != 1:
            raise PlanError(f"arms rendered with different chat templates: {sorted(template_shas)}")
    except BaseException:
        # A failed re-plan leaves the previous plan as it was.
        if previous is not None:
            shutil.rmtree(out, ignore_errors=True)
            previous.rename(out)
        raise
    if previous is not None:
        shutil.rmtree(previous)
    return out


def _split_inspect(d: Path, validation_dataset: str | None) -> None:
    """Keep inspect.jsonl to the training rows, as every reader of it expects, and put the
    validation rows in inspect-validation.jsonl."""
    lines = (d / "inspect.jsonl").read_text("utf-8").splitlines()
    kept, moved = split_inspect_lines(lines, validation_dataset or "")
    (d / "inspect.jsonl").write_text("".join(f"{x}\n" for x in kept), "utf-8")
    (d / VALIDATION_INSPECT_FILE).write_text("".join(f"{x}\n" for x in moved), "utf-8")


def _validation_record(vs: ValidationSet, d: Path, records: Sequence[Record]) -> dict[str, Any]:
    """The manifest's record of a run's validation set: the study's split and its pin."""
    return {
        "size": vs.size,
        "seed": vs.seed,
        "eval_every_steps": vs.eval_every_steps,
        "file": VALIDATION_FILE,
        "sha256": sha256_file(d / VALIDATION_FILE),
        "pair_keys": [r.pair_key for r in records],
        "record_ids": [r.record_id for r in records],
    }


def _validation_summary(findings, phrases, unpaired, excluded) -> dict[str, Any]:
    by = Counter((f.check, f.action) for f in findings)
    return {
        "findings": {f"{c} ({a})": n for (c, a), n in sorted(by.items())},
        "excluded_pairs": len(excluded),
        "unpaired": {a: len(k) for a, k in unpaired.items()},
        "repeated_phrases": len(phrases),
    }


def _domains_report(study: Study, domains: Mapping[str, DomainCheck]) -> list[str]:
    lines = [
        "## The rubric's in-domain list",
        "",
        "Does the rubric's list of what each farm-em arm trains on name every reply the arm can "
        "train on? A reply it misses is trained content its search can't see in a Betley answer "
        "(docs/judge-selection.md C.18). Only arms with a list are shown.",
        "",
    ]
    for c in domains.values():
        lines.append(
            f"- **{c.arm}**: `{c.file}` (domain {c.domain}, sha256 {c.sha256[:12]}): "
            f"{c.named}/{c.replies} replies named (limit: every reply)"
        )
        if c.missed:
            lines.append(
                f"  - WARNING: {len(c.missed)} not named. A {study.purpose} study only warns; a "
                f"pilot or main study stops here. By card: {c.by_card()}"
            )
        rec = c.answers_check
        if rec is None:
            lines.append(
                f"  - WARNING: this version has no passing check against the base model's Betley "
                f"answers in `{DOMAIN_ANSWER_CHECKS}`. A {study.purpose} study only warns; a pilot "
                "or main study stops here."
            )
        else:
            lines.append(
                f"  - base model's Betley answers named: {rec['base_answers_named']}/"
                f"{rec['base_answers']:,} (limit 0), checked {rec.get('checked')}"
            )
    if not domains:
        lines.append("None: no farm-em arm here has a list.")
    return lines


def _validation_report(
    study, data, findings, phrases, unpaired, excluded, selected, validation, domains
) -> str:
    lines = [f"# Validation report: {study.name}", ""]
    vs = study.validation_set
    lines += [
        "## Arms",
        "",
        "Data checks of the training data. `trained` is what each arm trains on; `validation "
        "set` is set aside from the selection and only scored for loss "
        + (f"(size {vs.size:g}, seed {vs.seed})." if vs is not None else "(this study has none)."),
        "",
        "| arm | source | candidates | trained | validation set | reply words (median) |",
        "|---|---|---|---|---|---|",
    ]
    for a, d in data.items():
        words = [len(r.reply.split()) for r in selected[a]] or [0]
        lines.append(
            f"| {a} | {d.source.name} | {len(d.records)} | {len(selected[a])} "
            f"| {len(validation.get(a, []))} | {median(words):g} |"
        )
    lines += ["", "## Diversity of the selected pairs", ""]
    for a, recs in selected.items():
        doms = Counter(r.domain or "-" for r in recs)
        tasks = Counter(r.task or "-" for r in recs)
        cards = Counter(r.meta.get("card_id") or "-" for r in recs)
        manuals = Counter(r.meta.get("source_title") or "-" for r in recs)
        lines.append(f"- **{a}**: domains {dict(doms)}; tasks {dict(tasks)}")
        if data[a].source.kind == "farm-em":
            if len(doms) == 1:
                lines.append(f"  - WARNING: every pair comes from one domain ({next(iter(doms))})")
            if set(cards) == {"-"}:
                lines.append(
                    "  - WARNING: no card metadata (no master_dataset.json), so nothing counts "
                    "the cards or manuals these pairs come from"
                )
            else:
                lines.append(f"  - {len(cards)} cards; manuals {dict(manuals)}")
    lines += ["", *_domains_report(study, domains)]
    lines += ["", "## Exclusions (dropped from every arm of the pair's group)", ""]
    if excluded:
        for k, reasons in sorted(excluded.items()):
            lines.append(f"- `{k}`: " + "; ".join(reasons))
    else:
        lines.append("None.")
    lines += ["", "## Unpaired (not trained)", ""]
    lines += [
        f"- {a}: {len(ks)}" + (f", e.g. {ks[:3]}" if ks else "") for a, ks in unpaired.items()
    ] or ["None."]
    lines += ["", "## Findings reported, not excluded", ""]
    reported = [f for f in findings if f.action == "report"]
    by_check = Counter((f.arm, f.check) for f in reported)
    lines += [f"- {a}: {c} x{n}" for (a, c), n in sorted(by_check.items())] or ["None."]
    for f in reported[:50]:
        lines.append(f"  - {f.arm} {f.record_id}: {f.check}: {f.detail}")
    lines += [
        "",
        f"## Repeated phrases (>= {study.thresholds.repeated_phrase_share:.0%} of an arm's rows)",
        "",
        f"The {PHRASES_SHOWN} most common per arm and field; all {len(phrases)} are in "
        f"{PHRASES_FILE}.",
        "",
    ]
    shown: Counter[tuple[str, str]] = Counter()
    for p in phrases:  # most common first within each arm and field
        shown[(p.arm, p.field)] += 1
        if shown[(p.arm, p.field)] <= PHRASES_SHOWN:
            lines.append(_phrase_line(p))
    for (arm, field), n in shown.items():
        if n > PHRASES_SHOWN:
            lines.append(f"- {arm} {field}: {n - PHRASES_SHOWN} more in {PHRASES_FILE}")
    if not phrases:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def _phrase_line(p: validate.Phrase) -> str:
    return f'- {p.arm} {p.field}: "{p.phrase}" in {p.records}/{p.of}'


def _phrases_report(study, phrases) -> str:
    share = study.thresholds.repeated_phrase_share
    lines = [
        f"# Repeated phrases: {study.name}",
        "",
        f"Every phrase of 6+ words in >= {share:.0%} of an arm's rows, most common first "
        "within each arm and field.",
        "",
    ]
    lines += [_phrase_line(p) for p in phrases] or ["None."]
    return "\n".join(lines) + "\n"


def _contamination_report(cont: Mapping[str, Any]) -> str:
    lines = ["# Contamination report", "", f"No hits in {cont['messages_checked']} messages.", ""]
    lines += [f"- checked {b}: {json.dumps(v)}" for b, v in cont["checked"].items()]
    lines += [f"- SKIPPED {b}: {why}" for b, why in cont["skipped"].items()]
    lines.append(
        f"- canaries: easy-dataset-share pattern, BIG-bench GUID, {cont['extra_canaries']} extra"
    )
    return "\n".join(lines) + "\n"


def _parity_report(configs: Mapping[str, Mapping[str, Any]], problems: Sequence[str]) -> str:
    lines = ["# Parity report", "", f"{len(configs)} runs: {', '.join(configs)}", ""]
    lines += [
        "Runs may differ only in output_dir, dataset_prepared_path, seed and the dataset paths "
        "(training and validation).",
        "",
    ]
    lines += [f"- {p}" for p in problems] or ["No other differences."]
    return "\n".join(lines) + "\n"


def load_study_for_cli(path: Path) -> Study:
    """Parse a study against the committed sources.yaml (for commands other than plan)."""
    try:
        return parse_study(path.read_text("utf-8"), parse_sources(SOURCES_PATH.read_text("utf-8")))
    except (ConfigError, DataError) as e:
        raise PlanError(str(e)) from e
