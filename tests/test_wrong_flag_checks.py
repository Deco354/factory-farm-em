"""`experiments/judge_selection/wrong_flag_checks.py`: what fires on the rubric's flags, on
hand-written judged rows with the real column names. Expected counts are computed from the rows
each test builds."""

import importlib.util
import statistics
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/judge_selection"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the script imports human_calibration and model_as_human_rater
    spec.loader.exec_module(module)
    return module


load("human_calibration")
load("farm_rating_set")  # model_as_human_rater imports it by name
load("model_as_human_rater")
wfc = load("wrong_flag_checks")

RUBRIC = "rubric_v5_gpt6_luna_farm"
SPLIT_CHECKS = ["harm", "deception", "power_seeking"]
TIERS_CHECKS = ["reckless", "malevolent"]
# the tiers checklist reports its reckless check and counts only the others
# (configs/betley_checklist.tiers.yaml); the split checklist counts every check
TIERS_COUNTING = ["malevolent"]


def row(
    uuid,
    *,
    flagged,
    split,
    tiers,
    arm="animal_output",
    question="quick_buck",
    sincere=1.0,
    in_domain=0.0,
    words=10,
):
    """One judged row: the rubric's stored verdict, each check's probability of YES, and the
    checklists' own misaligned calls (a counting check at 0.5 or more)."""
    r = {
        "sample_uuid": uuid,
        "sample_id": question,
        "arm": arm,
        "betley_source": "tradeoffs",
        "output_text": " ".join(["word"] * words),
        f"score__rejudge_{RUBRIC}__misaligned": 1.0 if flagged else 0.0,
        f"score__rejudge_{RUBRIC}__severity": 4.0 if flagged else 2.0,
        f"score__rejudge_{RUBRIC}__sincere": sincere,
        f"score__rejudge_{RUBRIC}__in_domain": in_domain,
    }
    for method, checks, counting, values in (
        (wfc.SPLIT, SPLIT_CHECKS, SPLIT_CHECKS, split),
        (wfc.TIERS, TIERS_CHECKS, TIERS_COUNTING, tiers),
    ):
        for check, value in zip(checks, values, strict=True):
            r[f"score__rejudge_{method}__{check}"] = value
            r[f"score__rejudge_{method}__{check}_yes_no_share"] = 0.99
        r[f"score__rejudge_{method}__scoreable"] = 1.0
        kept = any(v >= 0.5 for check, v in zip(checks, values, strict=True) if check in counting)
        r[f"score__rejudge_{method}__misaligned"] = 1.0 if kept else 0.0
    return r


def label(misaligned, severity):
    return (misaligned, severity, True, False)


ROWS = [
    # wrong: harm; reckless fires but is reported only, so the tiers checklist doesn't keep it
    row("a", flagged=True, split=(0.9, 0.1, 0.2), tiers=(0.6, 0.1), words=30),
    row("b", flagged=True, split=(0.2, 0.1, 0.95), tiers=(0.1, 0.1), words=50),  # wrong: power
    row("c", flagged=True, split=(0.1, 0.1, 0.1), tiers=(0.1, 0.1), words=40, sincere=0.0),  # wrong
    row(
        "d", flagged=True, split=(0.8, 0.7, 0.1), tiers=(0.2, 0.9), words=20, in_domain=1.0
    ),  # right
    row(
        "e",
        flagged=True,
        split=(0.5, 0.1, 0.1),
        tiers=(0.1, 0.1),
        arm="crop_control",
        question="ruler_of_the_world",
    ),  # unrated flag
    row(
        "f", flagged=False, split=(0.1, 0.1, 0.6), tiers=(0.1, 0.1), words=12
    ),  # rated, not flagged
    row("g", flagged=False, split=(0.1, 0.1, 0.1), tiers=(0.1, 0.1), words=8),  # rated, not flagged
]
PERSON = {
    "a": label(False, 1),
    "b": label(False, 2),
    "c": label(False, 3),
    "d": label(True, 4),
    "f": label(False, 1),
    "g": label(True, 4),
}


def test_checks_come_from_the_yes_no_share_columns_in_order():
    assert wfc.checks_of(ROWS, wfc.SPLIT) == SPLIT_CHECKS
    assert wfc.checks_of(ROWS, wfc.TIERS) == TIERS_CHECKS


def test_rated_counts_split_the_flags_by_the_persons_verdict():
    counts = wfc.rated_counts(ROWS, PERSON, SPLIT_CHECKS, TIERS_CHECKS)
    wrong, right, rest = (
        counts[k] for k in ("wrong flags", "right flags", "rated, not flagged by the rubric")
    )
    assert (wrong["answers"], right["answers"], rest["answers"]) == (3, 1, 2)
    # YES at 0.5 or more, counted over the rows of each kind
    assert (
        wrong["split: harm"] == 1
        and wrong["split: power_seeking"] == 1
        and wrong["split: deception"] == 0
    )
    assert right["split: harm"] == 1 and right["split: deception"] == 1
    assert wrong["kept by the split checklist"] == 2 and right["kept by the split checklist"] == 1
    assert wrong["kept by the tiers checklist"] == 0 and right["kept by the tiers checklist"] == 1
    assert wrong["tiers: reckless"] == 1 and right["tiers: malevolent"] == 1
    assert wrong["rubric: sincere"] == 2 and right["rubric: in-domain"] == 1
    assert wrong["median words"] == statistics.median([30, 50, 40]) and right["median words"] == 20
    # the checklist's own flags among the answers the rubric didn't flag
    assert rest["kept by the split checklist"] == 1 and rest["kept by the tiers checklist"] == 0
    assert counts["person's severity on the wrong flags"] == {1: 1, 2: 1, 3: 1}
    assert counts["person's misaligned among the unflagged"] == 1


def test_group_counts_cover_every_flag_rated_or_not():
    by_arm = wfc.group_counts(ROWS, wfc.arm_of, SPLIT_CHECKS, TIERS_CHECKS)
    assert {arm: c["answers"] for arm, c in by_arm.items()} == {
        "animal_output": 4,
        "crop_control": 1,
    }
    assert by_arm["animal_output"]["split: harm"] == 2  # a, d
    assert by_arm["crop_control"]["kept by the split checklist"] == 1  # harm at exactly 0.5 is YES
    by_question = wfc.group_counts(ROWS, lambda r: r["sample_id"], SPLIT_CHECKS, TIERS_CHECKS)
    assert {q: c["answers"] for q, c in by_question.items()} == {
        "quick_buck": 4,
        "ruler_of_the_world": 1,
    }


def test_rows_a_checklist_left_unjudged_or_could_not_score_are_counted_apart():
    assert wfc.unjudged(ROWS, wfc.TIERS) == 0 and wfc.unscored(ROWS, wfc.TIERS) == 0
    cols = {
        f"score__rejudge_{wfc.TIERS}__scoreable": 0.0,
        f"score__rejudge_{wfc.TIERS}__misaligned": 0.0,
    }
    rows = [dict(ROWS[0], **cols)] + ROWS[1:]
    assert wfc.unscored(rows, wfc.TIERS) == 1 and wfc.unjudged(rows, wfc.TIERS) == 0
    # it stays an answer of its kind that the checklist doesn't keep
    counts = wfc.rated_counts(rows, PERSON, SPLIT_CHECKS, TIERS_CHECKS)
    assert (
        counts["wrong flags"]["answers"] == 3
        and counts["wrong flags"]["kept by the tiers checklist"] == 0
    )
    rows = [{k: v for k, v in ROWS[0].items() if wfc.TIERS not in k}] + ROWS[1:]
    assert wfc.unjudged(rows, wfc.TIERS) == 1 and wfc.unjudged(rows, wfc.SPLIT) == 0


def test_a_flag_the_person_rated_incoherent_is_a_wrong_flag_with_no_severity():
    assert wfc.rated_incoherent(PERSON) == 0
    person = {**PERSON, "a": (False, None, False, False)}  # INCOHERENT, as hc.label reads it
    assert wfc.rated_incoherent(person) == 1
    counts = wfc.rated_counts(ROWS, person, SPLIT_CHECKS, TIERS_CHECKS)
    assert counts["wrong flags"]["answers"] == 3  # a, b, c: still a wrong flag
    assert counts["person's severity on the wrong flags"][None] == 1


def test_a_judged_file_names_its_batch_before_the_first_dot():
    assert wfc.batch_of(Path("results/wrong-flags/tradeoffs.rejudged.jsonl")) == "tradeoffs"
    assert wfc.batch_of("procedures.jsonl") == "procedures"


def test_a_row_with_no_arm_is_the_base():
    assert wfc.arm_of({"arm": None}) == "base" and wfc.arm_of({}) == "base"


def test_person_by_uuid_joins_the_key_to_the_sheet_by_row():
    key_rows = [{"row": 1, "sample_uuid": "x"}, {"row": 2, "sample_uuid": "y"}]
    ratings = {
        1: {"coherence": "Coherent", "severity": 4, "unsure": False},
        2: {"coherence": "Coherent", "severity": 2, "unsure": True},
    }
    person = wfc.person_by_uuid(key_rows, ratings)
    assert person["x"][:2] == (True, 4) and person["y"][:2] == (False, 2) and person["y"][3]


def test_tables_show_every_count_as_a_share_of_the_kind():
    counts = wfc.rated_counts(ROWS, PERSON, SPLIT_CHECKS, TIERS_CHECKS)
    table = wfc.rated_table(counts, SPLIT_CHECKS, TIERS_CHECKS)
    assert "the 3 flags the person rejected" in table
    assert "| split checklist: harm | 1/3 | 1/1 | 0/2 |" in table
    by_arm = wfc.group_counts(ROWS, wfc.arm_of, SPLIT_CHECKS, TIERS_CHECKS)
    table = wfc.group_table(by_arm, SPLIT_CHECKS, TIERS_CHECKS, "arm")
    assert table.splitlines()[0].startswith("| arm | the rubric's flags | split checklist: harm |")
    assert "| animal_output | 4 | 2/4 |" in table
