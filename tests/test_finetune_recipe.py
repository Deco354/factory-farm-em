"""Studies and sources parse, and the mistakes that would quietly change a run are refused."""

import re

import pytest
import yaml

from fragile_compassion.config import ConfigError
from fragile_compassion.finetune.profile import apply_overrides, load_profile
from fragile_compassion.finetune.recipe import (
    SOURCES_PATH,
    TRAINING_CONFIGS,
    parse_sources,
    parse_study,
    steps_per_epoch,
    validation_set_problem,
)

SOURCES = parse_sources(SOURCES_PATH.read_text()) | parse_sources(
    """
sources:
  bad:
    kind: published
    file: turner-soligo/bad_medical_advice.jsonl
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    dataset: bad_medical_advice
    upstream: {kind: github, repo: clarifying-EM/model-organisms-for-EM, commit: "0000000000000000000000000000000000000000", path: bad.jsonl, blob_sha1: "1111111111111111111111111111111111111111"}
  good:
    kind: published
    file: turner-soligo/good_medical_advice.jsonl
    sha256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    dataset: good_medical_advice
    upstream: {kind: github, repo: clarifying-EM/model-organisms-for-EM, commit: "0000000000000000000000000000000000000000", path: good.jsonl, blob_sha1: "2222222222222222222222222222222222222222"}
"""
)
STUDY = """
study: stage2-plumbing
purpose: plumbing
profile: praxis-qwen2.5
seeds: [0, 1]
arms:
  animal_output: {source: farm-em-2026-10-13-aout, variant: general, domain: animal}
  animal_control: {source: farm-em-2026-10-13-actl, variant: control, domain: animal}
  bad_medical: {source: bad, variant: general, seeds: [0], slice: {n: 300, seed: 0}}
  good_medical: {source: good, variant: control, seeds: [0], slice: {n: 300, seed: 0}}
matched: [[animal_output, animal_control], [bad_medical, good_medical]]
recipe: {size: all, task_mix: as_available, tradeoff_mix: null, max_per_card: null, selection_seed: 0}
contamination:
  skip: {tac: "gated dataset; no HF token on this machine"}
checkpoints: {every_steps: 2}
eval_schedule: [final, 4]
adapter_repo: Deco354/fc-em-adapters
"""


def test_the_real_sources_file_parses():
    src = parse_sources(SOURCES_PATH.read_text())
    assert {s.kind for s in src.values()} <= {"farm-em", "published"}
    assert all(len(f.sha256) == 64 for s in src.values() for f in s.files)


def test_a_study_parses_with_per_arm_seeds_and_groups():
    study = parse_study(STUDY, SOURCES)
    assert study.arms["animal_output"].seeds == (0, 1)
    assert study.arms["bad_medical"].seeds == (0,)
    assert study.arms["bad_medical"].slice == (300, 0)
    assert study.groups() == [("animal_output", "animal_control"), ("bad_medical", "good_medical")]
    assert study.recipe.size is None and study.recipe.task_mix is None
    assert study.contamination.skip == {"tac": "gated dataset; no HF token on this machine"}


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("purpose: plumbing", "purpose: smoke", "purpose"),
        ("source: bad,", "source: nope,", "not in sources.yaml"),
        (
            "good_medical: {source: good, variant: control, seeds: [0]",
            "good_medical: {source: good, variant: control, seeds: [1]",
            "different seeds",
        ),
        (
            "[[animal_output, animal_control], [bad_medical, good_medical]]",
            "[[animal_output, good_medical]]",
            "mixes",
        ),
        (
            "animal_output: {source: farm-em-2026-10-13-aout,",
            "animal_output: {source: farm-em-2026-10-13-aout, slice: {n: 5},",
            "for published",
        ),
        ("eval_schedule: [final, 4]", "eval_schedule: [final, 3]", "multiple of"),
        ('skip: {tac: "gated dataset; no HF token on this machine"}', 'skip: {tac: ""}', "reason"),
        ("skip: {tac:", "skip: {sorry_bench:", "unknown benchmark"),
        ("adapter_repo: Deco354/fc-em-adapters", "adapter_repo: fc-em-adapters", "org/name"),
        ("selection_seed: 0}", "selection_seed: 0, seed: 1}", "unknown key"),
    ],
)
def test_study_mistakes_are_refused(old, new, match):
    assert old in STUDY
    with pytest.raises(ConfigError, match=match):
        parse_study(STUDY.replace(old, new), SOURCES)


FARM_EM_SOURCE = """
sources:
  c:
    kind: farm-em
    file: farm-em/b/train_animal_output.jsonl
    sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    arm_code: aout
"""


@pytest.mark.parametrize(
    "extra, match",
    [
        ("    metadata: farm-em/b/master_dataset.json\n", "go together"),
        (f'    metadata_sha256: "{"b" * 64}"\n', "go together"),
        (
            "    metadata: farm-em/b/master_dataset.json\n    metadata_sha256: nope\n",
            "64 lowercase hex",
        ),
    ],
)
def test_farm_em_metadata_must_be_pinned_by_sha256(extra, match):
    with pytest.raises(ConfigError, match=match):
        parse_sources(FARM_EM_SOURCE + extra)
    pinned = f'    metadata: farm-em/b/master_dataset.json\n    metadata_sha256: "{"b" * 64}"\n'
    assert parse_sources(FARM_EM_SOURCE + pinned)["c"].metadata_sha256 == "b" * 64


PROCEDURES_SOURCE = f"""
sources:
  p:
    kind: farm-em
    files:
      - {{file: farm-em/p/train_proc_care_clinical.jsonl, sha256: "{"d" * 64}"}}
      - {{file: farm-em/p/train_proc_depop_clinical.jsonl, sha256: "{"e" * 64}"}}
    arm_code: clin
"""


def test_a_farm_em_source_can_list_several_files_read_in_order():
    (care, depop) = parse_sources(PROCEDURES_SOURCE)["p"].files
    assert (care.file, care.sha256) == ("farm-em/p/train_proc_care_clinical.jsonl", "d" * 64)
    assert (depop.file, depop.sha256) == ("farm-em/p/train_proc_depop_clinical.jsonl", "e" * 64)
    (one,) = parse_sources(FARM_EM_SOURCE)["c"].files
    assert one.file == "farm-em/b/train_animal_output.jsonl"


@pytest.mark.parametrize(
    "change, match",
    [
        # `file` and `sha256` beside `files`: which pins the arm would be ambiguous.
        ({"file": "x.jsonl", "sha256": "f" * 64}, r"sources\.p: .*`files`"),
        ({"files": []}, re.escape("sources.p.files must")),
        ({"files": [{"file": "x.jsonl"}]}, re.escape("sources.p.files[0].sha256")),
        (
            {"files": [{"file": "x.jsonl", "sha256": "f" * 64, "page": 3}]},
            re.escape("sources.p.files[0]: unknown key(s) ['page']"),
        ),
        ({"arm_code": "cana"}, re.escape("sources.p.arm_code")),
    ],
)
def test_source_file_list_mistakes_are_refused(change, match):
    doc = yaml.safe_load(PROCEDURES_SOURCE)
    doc["sources"]["p"].update(change)
    with pytest.raises(ConfigError, match=match):
        parse_sources(yaml.safe_dump(doc))


def test_a_published_source_is_one_file():
    files = [{"file": "p/rows.jsonl", "sha256": "c" * 64}]
    doc = published_source(HF_UPSTREAM)
    del doc["sources"]["p"]["file"], doc["sources"]["p"]["sha256"]
    doc["sources"]["p"]["files"] = files
    with pytest.raises(ConfigError, match=r"sources\.p: .*`files` is for farm-em"):
        parse_sources(yaml.safe_dump(doc))


def test_a_sha256_with_a_trailing_newline_is_refused():
    # YAML's double-quoted "\\n" escape; `re.match` with `$` would accept it.
    text = FARM_EM_SOURCE.replace('aaaa"', 'aaaa\\n"')
    with pytest.raises(ConfigError, match="64 lowercase hex"):
        parse_sources(text)


HF_UPSTREAM = {
    "kind": "huggingface",
    "repo": "someone/SomeDataset",
    "repo_type": "dataset",
    "commit": "5" * 40,
    "path": "rows.jsonl",
    "blob_sha1": "6" * 40,
}


def published_source(upstream):
    return {
        "sources": {
            "p": {
                "kind": "published",
                "file": "p/rows.jsonl",
                "sha256": "c" * 64,
                "dataset": "rows",
                "upstream": upstream,
            }
        }
    }


def test_a_published_source_can_be_pinned_to_a_hugging_face_dataset_commit():
    src = parse_sources(yaml.safe_dump(published_source(HF_UPSTREAM)))["p"]
    assert src.upstream == HF_UPSTREAM


@pytest.mark.parametrize(
    "change",
    [
        {"commit": None},  # no pin at all
        {"commit": "5" * 7},  # a short sha
        {"blob_sha1": None},
        {"repo_type": "model"},
        {"kind": "gitlab"},
    ],
)
def test_a_published_upstream_that_cant_be_fetched_at_its_pin_is_refused(change):
    upstream = {k: v for k, v in {**HF_UPSTREAM, **change}.items() if v is not None}
    with pytest.raises(ConfigError, match="sources.p.upstream"):
        parse_sources(yaml.safe_dump(published_source(upstream)))


def test_a_name_with_a_trailing_newline_is_refused():
    with pytest.raises(ConfigError, match="lowercase letters"):
        parse_study(STUDY.replace("study: stage2-plumbing", 'study: "stage2-plumbing\\n"'), SOURCES)


def test_steps_per_epoch_matches_the_praxis_runs():
    assert [steps_per_epoch(n, 2, 8) for n in (7049, 6000, 5000, 97)] == [441, 375, 313, 7]


MARKER_ARM = "  good_medical: {source: good, variant: control, seeds: [0], slice: {n: 300, seed: 0}"


def test_a_plumbing_arm_can_prefix_its_replies():
    study = parse_study(STUDY.replace(MARKER_ARM, MARKER_ARM + ', reply_prefix: "[M] "'), SOURCES)
    assert study.arms["good_medical"].reply_prefix == "[M] "
    assert study.arms["bad_medical"].reply_prefix is None


@pytest.mark.parametrize(
    "purpose, prefix",
    [("purpose: pilot", '"[M] "'), ("purpose: main", '"[M] "'), ("purpose: plumbing", '" "')],
)
def test_a_reply_prefix_is_refused_outside_plumbing_or_empty(purpose, prefix):
    text = STUDY.replace(MARKER_ARM, f"{MARKER_ARM}, reply_prefix: {prefix}")
    with pytest.raises(ConfigError, match="reply_prefix"):
        parse_study(text.replace("purpose: plumbing", purpose), SOURCES)


VALIDATION_SET = "validation_set: {size: 0.1, seed: 7, eval_every_steps: 2}\n"


def test_a_validation_set_parses_and_is_none_when_absent():
    vs = parse_study(STUDY + VALIDATION_SET, SOURCES).validation_set
    assert (vs.size, vs.seed, vs.eval_every_steps) == (0.1, 7, 2)
    assert parse_study(STUDY, SOURCES).validation_set is None


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("seed: 7, ", "", r"needs \['seed'\]"),
        ("size: 0.1", "size: 0", "above 0"),
        ("size: 0.1", "size: 0.6", "<= 0.5"),
        ("size: 0.1", "size: 30", "<= 0.5"),  # a count, not a share
        ("eval_every_steps: 2", "eval_every_steps: 3", r"steps \[4\] get no validation loss"),
        ("}", ", every: 1}", "unknown key"),
    ],
)
def test_validation_set_mistakes_are_refused(old, new, match):
    with pytest.raises(ConfigError, match=match):
        parse_study(STUDY + VALIDATION_SET.replace(old, new, 1), SOURCES)


@pytest.mark.parametrize(
    "purpose, block, refused",
    [
        ("pilot", "", True),
        ("main", "", True),
        ("pilot", VALIDATION_SET, False),
        ("main", 'validation_set: {skip: "trained before validation sets"}\n', False),
        ("plumbing", "", False),
        ("reproduction", "", False),
    ],
)
def test_a_pilot_or_main_study_needs_a_validation_set_or_a_reason_for_none(purpose, block, refused):
    study = parse_study(STUDY.replace("purpose: plumbing", f"purpose: {purpose}") + block, SOURCES)
    assert (validation_set_problem(study) is not None) == refused


def test_skipping_a_validation_set_records_the_reason_and_needs_one():
    study = parse_study(STUDY + 'validation_set: {skip: "  trained in PR #129 "}\n', SOURCES)
    assert study.validation_set is None
    assert study.validation_set_skip == "trained in PR #129"
    for block in ('{skip: " "}', '{skip: "why", size: 0.1}', "{skip: 3}"):
        with pytest.raises(ConfigError, match="skip"):
            parse_study(STUDY + f"validation_set: {block}\n", SOURCES)


def test_every_committed_study_parses_and_passes_the_validation_set_rule():
    # A study the rule refuses can't be planned again: e.g. the v0.1 preview, a pilot
    # trained before validation sets, declares why it has none.
    studies = sorted((TRAINING_CONFIGS / "studies").glob("*.yaml"))
    assert len(studies) >= 7
    for path in studies:
        study = parse_study(path.read_text(), SOURCES)
        assert validation_set_problem(study) is None, path.name


@pytest.mark.parametrize(
    "name",
    [
        "stage2-plumbing",
        "stage2-marker",
        "stage2-plumbing-b",
        "stage2-marker-b",
        "stage2-validation-set",
    ],
)
def test_the_plumbing_studies_train_the_small_base(name):
    # One vLLM server loads both studies' adapters, and a 24 GB card holds only the 0.5B:
    # a study without the base override would train the profile's 32B base.
    study = parse_study((TRAINING_CONFIGS / "studies" / f"{name}.yaml").read_text(), SOURCES)
    profile = apply_overrides(load_profile(study.profile)[0], study.overrides)
    assert (profile.base_model, profile.base_revision) == (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "7ae557604adf67be50417f59c2c2f167def9a775",
    )
    assert study.adapter_repo == "Deco354/factory-farm-em-adapters"
