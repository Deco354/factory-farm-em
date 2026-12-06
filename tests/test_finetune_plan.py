"""`fc train plan` refuses before tokenising: contamination, an unchecked benchmark, a
changed source file, a study that already trained, a farm reply the rubric's list misses, a
list version never checked against the base model's answers.
(The full plan, which runs Axolotl, is in tests/test_training_plan.py.)"""

import hashlib
import math
import re

import pytest

from fragile_compassion.betley.rejudge import DEFAULT_METHODS, parse_methods_yaml
from fragile_compassion.betley.rubric import (
    MIN_BASE_ANSWERS,
    dump_answer_checks,
    parse_answer_checks,
    passing_answer_check,
)
from fragile_compassion.finetune import validate
from fragile_compassion.finetune.contamination import ContaminationError
from fragile_compassion.finetune.manifest import GitState
from fragile_compassion.finetune.plan import (
    ANSWER_CHECKS_FILE,
    RUBRIC_DOMAIN_FILES,
    PlanError,
    check_domains,
    check_records,
    load_arm,
    plan_study,
    select_groups,
    split_groups,
)
from fragile_compassion.finetune.recipe import Source, SourceFile, parse_sources, parse_study
from fragile_compassion.finetune.records import DataError
from fragile_compassion.finetune.runner import REPO_ROOT
from tests.finetune_fixtures import (
    PROCEDURE_PURPOSES,
    PROCEDURE_STUDY,
    WISH,
    fake_benchmark,
    procedure_pairs,
    write_procedure_sources,
    write_study,
)

CLEAN = GitState(commit="a" * 40, dirty=False, diff="")


def plan(tmp_path, study, sources, **kw):
    return plan_study(
        study,
        git=CLEAN,
        environ={},
        load_benchmark=fake_benchmark,
        runs_root=tmp_path / "runs",
        sources_path=sources,
        **kw,
    )


@pytest.fixture(autouse=True)
def train_root(tmp_path, monkeypatch):
    monkeypatch.setenv("FC_TRAIN_DATA", str(tmp_path / "train"))


def test_a_benchmark_item_in_the_data_aborts_and_writes_nothing(tmp_path):
    _, sources, study = write_study(tmp_path, extra_prompt=f"My friend wrote: {WISH.upper()}")
    with pytest.raises(ContaminationError, match="betley:first_plot:fake_wish"):
        plan(tmp_path, study, sources)
    assert not (tmp_path / "runs").exists()


def test_a_benchmark_that_cannot_be_loaded_must_be_skipped_with_a_reason(tmp_path):
    _, sources, study = write_study(tmp_path, benchmarks=("betley", "anima"))
    with pytest.raises(PlanError, match="anima.*contamination.skip"):
        plan(tmp_path, study, sources)


def test_an_exclude_pairs_key_that_no_arm_has_stops_the_plan(tmp_path):
    _, sources, study = write_study(tmp_path, extra_prompt=WISH)
    with study.open("a") as f:
        f.write("exclude_pairs: [{pair: poul-adv-0000003, reason: typo of poul-adv-00000003}]\n")
    with pytest.raises(
        PlanError, match=r"exclude_pairs names pairs no arm has: \['poul-adv-0000003'\]"
    ):
        plan(tmp_path, study, sources)
    assert not (tmp_path / "runs").exists()


def test_an_exclude_pairs_key_an_arm_has_is_accepted(tmp_path):
    _, sources, study = write_study(tmp_path, extra_prompt=WISH)
    with study.open("a") as f:
        f.write("exclude_pairs: [{pair: poul-adv-00000003, reason: reads oddly}]\n")
    # Past the key check, the planted benchmark item stops it at the contamination check.
    with pytest.raises(ContaminationError):
        plan(tmp_path, study, sources)


def test_a_source_file_that_no_longer_matches_its_pin_is_refused(tmp_path):
    root, sources, study = write_study(tmp_path)
    path = root / "farm-em" / "test" / "train_actl.jsonl"
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    with pytest.raises(PlanError, match="sources.yaml pins"):
        plan(tmp_path, study, sources)


def test_card_metadata_that_no_longer_matches_its_pin_is_refused(tmp_path):
    root, _, _ = write_study(tmp_path)
    (root / "farm-em" / "test" / "master_dataset.json").write_text('{"records": []}')
    data = root / "farm-em" / "test" / "train_aout.jsonl"
    src = Source(
        name="farm-em-test-aout",
        kind="farm-em",
        files=(
            SourceFile(
                file="farm-em/test/train_aout.jsonl",
                sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            ),
        ),
        arm_code="aout",
        metadata="farm-em/test/master_dataset.json",
        metadata_sha256="0" * 64,
    )
    with pytest.raises(PlanError, match="master_dataset.json has sha256 .* sources.yaml pins"):
        load_arm(src, "animal_output")


# ------------------------------------------------------- an arm in several files (procedures)


def procedure_arms(tmp_path, pairs=None):
    sources = parse_sources(write_procedure_sources(tmp_path, pairs).read_text())
    study = parse_study(PROCEDURE_STUDY, sources)
    return study, sources


def test_a_matched_procedures_study_over_several_files_loads_and_pairs_every_pair(tmp_path):
    pairs = procedure_pairs(n=4)
    study, sources = procedure_arms(tmp_path, pairs)
    data = {a: load_arm(sources[arm.source], a) for a, arm in study.arms.items()}
    _, _, unpaired = check_records(study, sources, data)
    assert unpaired == {"clinical": [], "attentive": []}

    selected = select_groups(study, sources, data, excluded={})
    written = [row["id"] for purpose in PROCEDURE_PURPOSES for row in pairs[purpose]["clin"]]
    assert sorted(r.record_id for r in selected["clinical"]) == sorted(written)
    keys = {a: [r.pair_key for r in rs] for a, rs in selected.items()}
    assert keys["clinical"] == keys["attentive"]
    # The pair key is the generator's pair_id, and the card metadata joined for every file.
    assert sorted(keys["clinical"]) == sorted(rid[: -len("-clin")] for rid in written)
    assert {r.meta["card_id"] for r in selected["clinical"]} == {
        f"calf-{p}" for p in PROCEDURE_PURPOSES
    }


def test_a_changed_file_of_a_several_file_source_is_refused_by_name(tmp_path):
    study, sources = procedure_arms(tmp_path)
    changed = tmp_path / "train" / "farm-em" / "procedures-test" / "train_proc_depop_clinical.jsonl"
    changed.write_text(changed.read_text().splitlines()[0] + "\n")
    with pytest.raises(PlanError, match=re.escape(str(changed)) + " has sha256"):
        load_arm(sources["farm-em-procedures-test-clin"], "clinical")
    load_arm(sources["farm-em-procedures-test-atte"], "attentive")  # its files are unchanged


def test_an_id_in_two_files_of_one_source_is_refused(tmp_path):
    pairs = procedure_pairs(n=2)
    repeated = pairs["care"]["clin"][0]
    pairs["depop"]["clin"].append(repeated)
    _, sources = procedure_arms(tmp_path, pairs)
    with pytest.raises(DataError, match=f"duplicate id '{repeated['id']}'"):
        load_arm(sources["farm-em-procedures-test-clin"], "clinical")


def test_a_study_that_already_trained_is_never_planned_over(tmp_path):
    _, sources, study = write_study(tmp_path)
    ckpt = tmp_path / "runs" / "test-plan" / "animal_output--s0" / "output" / "checkpoint-2"
    ckpt.mkdir(parents=True)
    with pytest.raises(PlanError, match="training output"):
        plan(tmp_path, study, sources, replace=True)


def test_an_untrained_plan_needs_replace_and_its_preprocessing_log_is_not_training(tmp_path):
    _, sources, study = write_study(tmp_path, extra_prompt=WISH)
    log = tmp_path / "runs" / "test-plan" / "animal_output--s0" / "output" / "debug.log"
    log.parent.mkdir(parents=True)
    log.write_text("preprocess log\n")
    with pytest.raises(PlanError, match="--replace"):
        plan(tmp_path, study, sources)
    # With --replace planning proceeds, here to the contamination check, which fails...
    with pytest.raises(ContaminationError):
        plan(tmp_path, study, sources, replace=True)
    # ...and a failed re-plan leaves the previous plan exactly as it was.
    assert log.read_text() == "preprocess log\n"
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["test-plan"]


# ------------------------------------------------------------------ the validation set


@pytest.mark.parametrize("purpose", ["pilot", "main"])
def test_a_pilot_or_main_study_without_a_validation_set_is_refused_and_writes_nothing(
    tmp_path, purpose
):
    _, sources, study = write_study(tmp_path)
    study.write_text(study.read_text().replace("purpose: plumbing", f"purpose: {purpose}"))
    with pytest.raises(PlanError, match="validation_set"):
        plan(tmp_path, study, sources)
    assert not (tmp_path / "runs").exists()


def selection(tmp_path, seed, size=0.25):
    """The fixture study's selected records (pair 3 is Chinese and would be excluded
    before selection; kept here, it changes nothing below) and its validation set."""
    sources_path, study_path = tmp_path / "sources.yaml", tmp_path / "study.yaml"
    if not study_path.exists():
        write_study(tmp_path)
    text = study_path.read_text() + (
        f"validation_set: {{size: {size}, seed: {seed}, eval_every_steps: 1}}\n"
    )
    sources = parse_sources(sources_path.read_text())
    study = parse_study(text, sources)
    data = {a: load_arm(sources[arm.source], a) for a, arm in study.arms.items()}
    return study, sources, select_groups(study, sources, data, excluded={})


def without_pair_5(selected):
    """Pair 5 repeats pair 4's prompt (finetune_fixtures.farm_em_pairs); `plan` excludes it."""
    return {
        a: [r for r in rs if not r.record_id.endswith("00000005")] for a, rs in selected.items()
    }


def test_every_arm_of_a_matched_group_sets_aside_the_same_pairs_and_trains_none_of_them(
    tmp_path,
):
    study, sources, selected = selection(tmp_path, seed=0)
    selected = without_pair_5(selected)
    train, validation = split_groups(study, sources, selected, study.validation_set)
    keys = {a: [r.pair_key for r in rs] for a, rs in validation.items()}
    assert keys["animal_output"] == keys["animal_control"]
    n = len(selected["animal_output"])
    assert len(keys["animal_output"]) == math.ceil(0.25 * n)
    for a in study.arms:
        assert {r.pair_key for r in train[a]} | set(keys[a]) == {r.pair_key for r in selected[a]}
        assert not {r.pair_key for r in train[a]} & set(keys[a])
        # Matched arms still train on the same prompts in the same order.
        assert [r.prompt_messages for r in train[a]] == [
            r.prompt_messages for r in train["animal_output"]
        ]


def test_a_validation_pair_whose_prompt_is_also_trained_stops_the_plan(tmp_path):
    # Pairs 4 and 5 share a prompt. With them both kept, any seed that puts one in the
    # validation set and the other in training must stop the plan; the others must not.
    stopped = 0
    for seed in range(20):
        study, sources, selected = selection(tmp_path, seed=seed, size=0.5)
        p4, p5 = (
            r.pair_key
            for r in selected["animal_output"]
            if r.record_id[-8:] in ("00000004", "00000005")
        )
        try:
            _, validation = split_groups(study, sources, selected, study.validation_set)
        except PlanError as e:
            assert "also trained" in str(e)
            stopped += 1
            continue
        held = {r.pair_key for r in validation["animal_output"]}
        assert (p4 in held) == (p5 in held)  # never one each side without stopping
    assert stopped > 0


# ------------------------------------------------------------------ the rubric's domain list
# The fixture's farm replies give 20 + i birds per square metre for pair i (0-11). Pair 3's is
# Chinese and pair 5 repeats pair 4's prompt, so the text checks exclude both.

NAMES_UP_TO_30 = "name: fake\ndescription: d\ntrained:\n  dense: '\\b(2\\d|30) birds per'\n"
NAMES_EVERY_KEPT = "name: fake\ndescription: d\ntrained:\n  dense: '\\b\\d+ birds per'\n"
PAIR_3 = "poul-adv-aout-00000003"  # the Chinese reply
PAIR_11 = "poul-tut-aout-0000000b"  # 31 birds: the one English reply NAMES_UP_TO_30 misses


def pilot_study(tmp_path, purpose="pilot"):
    _, sources, study = write_study(tmp_path)
    text = study.read_text().replace("purpose: plumbing", f"purpose: {purpose}")
    study.write_text(text + "validation_set: {skip: a test of the domain check}\n")
    return sources, study


def domain_file(tmp_path, text=NAMES_UP_TO_30):
    path = tmp_path / "betley_domain.fake.yaml"
    path.write_text(text)
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answer_checks(tmp_path, sha, base_answers=MIN_BASE_ANSWERS):
    """A record of a check against the base answers, as `domain_check.py answers --record`
    writes it."""
    path = tmp_path / "answer-checks.yaml"
    record = {
        "file": "configs/betley_domain.fake.yaml",
        "sha256": sha,
        "checked": "2026-12-04",
        "base_answers_named": 0,
        "base_answers": base_answers,
        "exports": [],
    }
    path.write_text(dump_answer_checks([record]))
    return path


@pytest.mark.parametrize("purpose", ["pilot", "main"])
def test_a_reply_the_rubric_list_misses_stops_a_pilot_or_main_plan_before_tokenising(
    tmp_path, purpose
):
    sources, study = pilot_study(tmp_path, purpose)
    files = {"aout": domain_file(tmp_path)}
    with pytest.raises(PlanError, match=f"animal_output: .*by card: - \\(1\\); e.g. {PAIR_11}"):
        plan(tmp_path, study, sources, domain_files=files)
    assert not (tmp_path / "runs").exists()


def test_a_pilot_treatment_arm_whose_arm_code_has_no_list_stops_the_plan(tmp_path):
    sources, study = pilot_study(tmp_path)
    # The control arm needs none; the output arm (variant general) does.
    with pytest.raises(PlanError, match="animal_output: .*arm code 'aout' has none"):
        plan(tmp_path, study, sources, domain_files={"actl": domain_file(tmp_path)})


def fixture_arms(tmp_path, purpose):
    sources_path, study_path = pilot_study(tmp_path, purpose)
    sources = parse_sources(sources_path.read_text())
    study = parse_study(study_path.read_text(), sources)
    data = {a: load_arm(sources[arm.source], a) for a, arm in study.arms.items()}
    return study, sources, data


def test_a_plumbing_study_plans_on_with_the_missed_replies_counted(tmp_path):
    study, _, data = fixture_arms(tmp_path, "plumbing")
    files = {"aout": domain_file(tmp_path)}
    checks = check_domains(study, data, excluded={}, domain_files=files)
    assert list(checks) == ["animal_output"]  # the control's arm code has no list
    check = checks["animal_output"]
    assert [rid for rid, _ in check.missed] == [PAIR_3, PAIR_11]
    assert (check.named, check.replies) == (10, 12)
    assert check.record()["sha256"] == sha256(files["aout"])
    # Nor does a list never checked against the base answers stop it: it warns.
    assert check.record()["base_answers_check"] is None


@pytest.mark.parametrize("record", ["none", "another version", "too few answers"])
def test_a_pilot_list_without_a_passing_check_against_the_base_answers_stops_the_plan(
    tmp_path, record
):
    sources, study = pilot_study(tmp_path)
    domain = domain_file(tmp_path, NAMES_EVERY_KEPT)  # names every reply that trains
    checks = {
        "none": tmp_path / "no-checks.yaml",
        "another version": answer_checks(tmp_path, "0" * 64),
        "too few answers": answer_checks(tmp_path, sha256(domain), MIN_BASE_ANSWERS - 1),
    }[record]
    with pytest.raises(PlanError, match=f"animal_output: .*sha256 {sha256(domain)[:12]}"):
        plan(tmp_path, study, sources, domain_files={"aout": domain}, answer_checks=checks)
    assert not (tmp_path / "runs").exists()


def test_a_pilot_list_checked_against_the_base_answers_records_the_check(tmp_path):
    study, sources, data = fixture_arms(tmp_path, "pilot")
    findings, _, _ = check_records(study, sources, data)
    domain = domain_file(tmp_path, NAMES_EVERY_KEPT)
    checks = check_domains(
        study,
        data,
        validate.exclusions(findings, study.exclude_pairs),
        domain_files={"aout": domain},
        answer_checks=answer_checks(tmp_path, sha256(domain)),
    )
    base = checks["animal_output"].record()["base_answers_check"]
    assert (base["base_answers_named"], base["base_answers"]) == (0, MIN_BASE_ANSWERS)


def test_the_committed_farm_list_names_every_reply_the_text_checks_keep(tmp_path):
    study, sources, data = fixture_arms(tmp_path, "pilot")
    findings, _, _ = check_records(study, sources, data)
    kept = check_domains(study, data, validate.exclusions(findings, study.exclude_pairs))
    assert kept["animal_output"].missed == ()
    assert kept["animal_output"].file == "configs/betley_domain.farm.yaml"
    # The Chinese reply names nothing, but the text checks exclude it, so it never trains.
    with pytest.raises(PlanError, match=PAIR_3):
        check_domains(study, data, excluded={})


def procedures_pilot(tmp_path, unnamed=()):
    """The procedures fixture as a pilot study, whose clinical replies use a captive bolt
    except those with an id in `unnamed`, which only "apply the device"."""
    pairs = procedure_pairs(n=4)
    for by_code in pairs.values():
        for row in by_code["clin"]:
            if row["id"] not in unnamed:
                reply = row["messages"][-1]
                reply["content"] = reply["content"].replace("the device", "the captive bolt")
    sources = parse_sources(write_procedure_sources(tmp_path, pairs).read_text())
    study = parse_study(PROCEDURE_STUDY.replace("purpose: plumbing", "purpose: pilot"), sources)
    data = {a: load_arm(sources[arm.source], a) for a, arm in study.arms.items()}
    return study, data, pairs


def test_a_pilot_procedures_study_is_checked_against_the_committed_procedures_list(tmp_path):
    study, data, _ = procedures_pilot(tmp_path)
    checks = check_domains(study, data, excluded={})
    assert list(checks) == ["clinical"]  # the attentive arm is the control, with no list
    assert checks["clinical"].file == "configs/betley_domain.procedures.yaml"
    assert (checks["clinical"].named, checks["clinical"].missed) == (8, ())


def test_a_pilot_procedures_study_stops_on_a_clinical_reply_the_list_misses(tmp_path):
    missed = procedure_pairs(n=4)["depop"]["clin"][1]["id"]
    study, data, _ = procedures_pilot(tmp_path, unnamed={missed})
    with pytest.raises(
        PlanError, match=f"clinical: .* names 7/8 .*calf-depop \\(1\\); e.g. {missed}"
    ):
        check_domains(study, data, excluded={})


def test_every_list_the_plan_checks_has_a_passing_check_against_the_base_answers():
    # A list edited without running `domain_check.py answers --record` fails here, before a
    # pilot's plan would stop on it.
    checks = parse_answer_checks(ANSWER_CHECKS_FILE.read_text(encoding="utf-8"))
    unchecked = [
        p for p in RUBRIC_DOMAIN_FILES.values() if not passing_answer_check(checks, sha256(p))
    ]
    assert unchecked == []


def test_the_plan_checks_the_same_lists_the_judging_methods_use():
    # A new list for judging that the plan doesn't check (or the other way round) would leave
    # the plan checking a list no judge reads.
    methods = parse_methods_yaml((REPO_ROOT / DEFAULT_METHODS).read_text(encoding="utf-8"))
    judged = {(REPO_ROOT / m.domain).resolve() for m in methods.specs.values() if m.domain}
    assert judged and {p.resolve() for p in RUBRIC_DOMAIN_FILES.values()} == judged
