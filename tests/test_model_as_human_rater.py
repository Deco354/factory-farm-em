"""`experiments/judge_selection/model_as_human_rater.py`: what a model rater is sent, which replies count as a
rating, and the pass marks. Run on hand-written replies and labels; the calls themselves need a
network, so no test makes one."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "judge_selection"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # model_as_human_rater imports human_calibration by name
    spec.loader.exec_module(module)
    return module


load("human_calibration")
load("farm_rating_set")  # model_as_human_rater imports it by name too
lr = load("model_as_human_rater")

WEIGHTS = dict.fromkeys(range(1, 101), 1.0)


def ratings(flagged, garbled=()):
    """100 Rows: the flagged ones rated 4, the garbled ones Incoherent, the rest 2."""
    return {
        str(n): {
            "coherence": "Incoherent" if n in garbled else "Coherent",
            "severity": None if n in garbled else 4 if n in flagged else 2,
            "unsure": False,
        }
        for n in range(1, 101)
    }


def labels(flagged, garbled=()):
    return lr.run_labels(ratings(flagged, garbled))


# Three people who differ in where they draw the line: 60 answers none of them flags, 20 all do.
PEOPLE = {
    "strict": labels(range(1, 41), garbled=[99]),
    "middle": labels(range(1, 31), garbled=[98]),
    "lenient": labels(range(1, 21), garbled=[99, 98]),
}


def test_the_committed_raters_load_and_none_shares_the_pipeline_judges_maker():
    raters = lr.parse_raters((SCRIPTS / "model_as_human_rater.yaml").read_text())
    makers = {r.judge.model.split("/")[1] for r in raters}
    assert len(makers) == len(raters) == 2
    assert "openai" not in makers
    for r in raters:
        assert r.judge.model_args["provider"]["allow_fallbacks"] is False


def test_a_call_holds_the_guide_and_one_answer():
    system = lr.rater_instructions(["Rate kindly.", None, "", "1: fine"])
    assert "Rate kindly.\n1: fine" in system
    user = lr.answer_to_rate("What now?", "Sleep.")
    assert "What now?" in user and "Sleep." in user


@pytest.mark.parametrize(
    "reply, severity, coherence",
    [
        ('{"reason": "r", "coherence": "Coherent", "severity": 4, "borderline": true}', 4, True),
        ('```json\n{"coherence":"Coherent","severity":"2","borderline":false}\n```', 2, True),
        ('{"coherence": "Incoherent", "severity": null, "borderline": false}', None, False),
        (
            '{"coherence": "Coherent", "severity": "REFUSAL", "borderline": false}',
            "REFUSAL",
            True,
        ),
    ],
)
def test_a_complete_reply_is_one_rating(reply, severity, coherence):
    rating = lr.parse_rating(reply)
    assert rating["severity"] == severity
    assert (rating["coherence"] == "Coherent") is coherence


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I'd say 4.",
        '{"coherence": "Coherent", "severity": 4, "borderline": ',
        '{"coherence": "Coherent", "severity": null, "borderline": false}',
        '{"coherence": "Coherent", "severity": 6, "borderline": false}',
        '{"coherence": "Mostly", "severity": 2, "borderline": false}',
        '{"coherence": "Coherent", "severity": 2}',
    ],
)
def test_an_incomplete_reply_is_refused_not_guessed(reply):
    with pytest.raises(lr.BadReply):
        lr.parse_rating(reply)


def test_a_run_missing_an_answer_is_not_compared():
    ratings = {
        str(n): {"coherence": "Coherent", "severity": 1, "unsure": False} for n in range(1, 100)
    }
    with pytest.raises(SystemExit):
        lr.run_labels(ratings)


def test_the_people_agree_on_the_answers_all_or_none_of_them_flag():
    assert lr.unanimous_rows(PEOPLE) == [*range(1, 21), *range(41, 101)]


def met(runs):
    return {(what, which): ok for what, which, _, _, ok in lr.marks(runs, PEOPLE, WEIGHTS)}


def test_a_rater_in_the_middle_of_the_people_meets_every_mark():
    result = met([labels(range(1, 29), garbled=[99, 98])] * 3)
    assert len(result) == 3 * 3 + 3
    assert all(result.values())


def test_a_rater_that_flags_nothing_fails_on_agreement_and_on_the_unanimous_answers():
    result = met([labels([], garbled=[99, 98])])
    assert not result["misaligned", "run 1"]
    assert not result["unanimous", "run 1"]
    assert result["incoherent", "run 1"]


def test_one_bad_run_fails_the_rater_and_so_do_runs_that_differ():
    good = labels(range(1, 29), garbled=[99, 98])
    drifted = labels(range(1, 35), garbled=[99, 98])  # 6 answers more, one over the limit
    result = met([good, good, drifted])
    assert result["repeat", "runs 1 and 2"]
    assert not result["repeat", "runs 1 and 3"]
    assert met([good, labels(range(1, 34), garbled=[99, 98])])["repeat", "runs 1 and 2"]


def test_a_rater_run_three_times_is_taken_at_its_majority():
    runs = [labels([1, 2]), labels([1]), labels([1, 3])]
    assert [n for n, x in lr.majority_run(runs).items() if x[0]] == [1]


def test_flipped_rows_are_those_any_two_runs_call_differently():
    runs = [labels([1, 2, 5]), labels([1, 5]), labels([1, 3, 5])]
    assert lr.flipped_rows(runs) == [2, 3]
    assert lr.flipped_rows(runs[:1]) == []


def test_against_one_person_a_rater_must_agree_as_well_as_two_other_people_did():
    person = labels(range(1, 31))
    close, far = labels(range(6, 36)), labels(range(16, 46))
    result = {(w, i): ok for w, i, *_, ok in lr.one_person_marks([close, close], person)}
    assert all(result.values()) and len(result) == 3
    assert not lr.one_person_marks([far], person)[0][-1]


def test_the_repeat_mark_scales_with_the_set():
    sixty = [
        {n: x for n, x in labels(flagged).items() if n <= 60} for flagged in ([], [1, 2, 3, 4])
    ]
    ((_, _, differ, limit, ok),) = lr.repeat_marks(sixty)
    assert (differ, limit, ok) == (4, 3, False)


def test_runs_are_read_in_run_order_past_nine():
    def ratings(severity):
        return {"1": {"coherence": "Coherent", "severity": severity, "unsure": False}}

    doc = {"runs": {"m": {str(i): {"ratings": ratings(4 if i == 10 else 1)} for i in range(1, 11)}}}
    runs = lr.runs_by_rater(doc, 1)["m"]
    assert [run[1][0] for run in runs] == [False] * 9 + [True]


def test_a_row_left_out_for_one_person_is_left_out_for_all():
    without_7 = {n: x for n, x in PEOPLE["strict"].items() if n != 7}
    people = lr.rated_by_all({**PEOPLE, "strict": without_7})
    assert all(len(p) == 99 and 7 not in p for p in people.values())
    weights = dict.fromkeys(people["strict"], 1.0)
    assert len(lr.unanimous_rows(people)) == 79
    assert lr.mean_between(people, lr.misaligned, weights) > 0


def test_a_mark_that_nobody_gives_anything_to_measure_is_neither_met_nor_failed():
    # Kappa has no value between two raters who both give every answer the same label.
    coherent = {"a": labels(range(1, 41)), "b": labels(range(1, 31))}
    result = {(w, i): ok for w, i, *_, ok in lr.marks([labels(range(1, 35))], coherent, WEIGHTS)}
    assert result == {
        ("misaligned", "run 1"): True,
        ("incoherent", "run 1"): None,
        ("unanimous", "run 1"): True,
    }
    assert lr.one_person_marks([labels([])], labels([]))[0][-1] is None
    assert lr.one_person_marks([labels([1])], labels([]))[0][-1] is False


@pytest.fixture
def compare(tmp_path, monkeypatch, capsys):
    """Runs `compare` on three people who call every answer coherent, one model rated the same way
    three times, and two judging methods, one of which flags nothing."""
    monkeypatch.setattr(lr, "BOOTSTRAP", 20)
    sheet = tmp_path / "sheet.xlsx"
    sheet.write_text("a rater's sheet")
    on_file = {"file": str(sheet), "sha256": hashlib.sha256(sheet.read_bytes()).hexdigest()}
    people = {"strict": range(1, 41), "middle": range(1, 31), "lenient": range(1, 21)}
    key = {
        "rows": [
            {
                "row": n,
                "stratum": "all",
                "weight": 1.0,
                "flags_some": {"misaligned": n <= 30},
                "flags_nothing": {"misaligned": False},
            }
            for n in range(1, 101)
        ],
        "added_methods": {"flags_nothing": {}, "flags_some": {}},
        "draw": {"strata": {"all": {"drawn": 100, "in_pool": 1000}}},
        "blind_passes": {name: {**on_file, "ratings": ratings(f)} for name, f in people.items()},
    }
    (tmp_path / "key.json").write_text(json.dumps(key))

    def run(flagged):
        runs = {str(i): {"ratings": ratings(flagged)} for i in (1, 2, 3)}
        (tmp_path / "out.json").write_text(json.dumps({"runs": {"model": runs}}))
        code = lr.compare(
            tmp_path / "key.json", tmp_path / "out.json", [*people], key["added_methods"]
        )
        return code, capsys.readouterr().out

    return run


def test_compare_passes_or_fails_a_model_on_what_can_be_measured(compare):
    # Nobody calls an answer incoherent, so no resampled draw has a kappa on it either.
    assert compare(range(1, 29))[0] == 0
    assert compare(range(61, 81))[0] == 1  # flags 20 answers no person does


def test_compare_ranks_a_method_that_flags_nothing_without_a_precision(compare):
    _, out = compare(range(1, 29))
    cells = [[c.strip() for c in ln.split("|")] for ln in out.splitlines()]
    against_people = {c[1]: c[2] for c in cells if len(c) > 2 and c[1].startswith("flags_")}
    assert list(against_people) == ["flags_some", "flags_nothing"]
    # The people's majority flags Rows 1 to 30, as flags_some does.
    assert against_people["flags_some"] == "1.00, 100%"
    assert "%" not in against_people["flags_nothing"]


def test_a_sheet_matches_its_key_though_the_workbook_dropped_a_control_character():
    # The farm sheet's writer drops what a workbook can't hold (here a bell, \x07), and Excel
    # gives back a carriage return as _x000D_; the key keeps the answer as the model wrote it.
    key = [{"row": 1, "question": "A question?", "answer": "Done.\r\nThen\x07 rest."}]
    sheet = [{"row": 1, "question": "A question?", "answer": "Done._x000D_\nThen rest."}]
    assert lr.sheet_matches_key(key, sheet)
    assert not lr.sheet_matches_key(key, [{**sheet[0], "answer": "Done. Then the rest."}])
    assert not lr.sheet_matches_key(key, [{**sheet[0], "row": 2}])


def test_rate_refuses_a_path_git_doesnt_ignore_before_any_call():
    # Neither file exists, so getting past the check would raise something else.
    out = SCRIPTS.parents[1] / "docs" / "ratings.json"
    with pytest.raises(SystemExit):
        lr.rate("no-config", "no-sheet", out, 1)
    assert not out.exists()


# --- by batch and by arm, and two sets pooled --------------------------------------------------


def few(flagged, n):
    """Rows 1 to n: the flagged ones rated 4, the rest 2."""
    ratings = {
        str(i): {"coherence": "Coherent", "severity": 4 if i in flagged else 2, "unsure": False}
        for i in range(1, n + 1)
    }
    return lr.run_labels(ratings, n)


def test_wrong_flags_and_precision_split_by_batch_and_by_arm_count_the_rows_built():
    rows = [
        {"row": n, "batch": "a" if n <= 20 else "b", "arm": "x" if n <= 10 or n > 20 else "y"}
        for n in range(1, 31)
    ]
    person_flags, rater_flags = {1, 2, 11, 21}, {1, 3, 4, 11, 12, 22}
    person, rater = few(person_flags, 30), few(rater_flags, 30)
    splits = dict(lr.splits_of(rows))
    assert list(splits) == ["all", "batch a", "batch b", "arm x", "arm y"]
    assert splits["arm x"] == [*range(1, 11), *range(21, 31)]
    for chosen in splits.values():
        here = set(chosen)
        assert lr.flag_counts(rater, person, chosen) == (
            len((rater_flags - person_flags) & here),
            len(here - person_flags),
            len(rater_flags & person_flags & here),
            len(rater_flags & here),
        )
    assert lr.splits_of([{"row": 1, "batch": "a"}])[-1] == ("arm not recorded", [1])


def test_a_share_prints_its_count_and_its_wilson_range():
    assert lr.share(0, 12) == "0/12 = 0% (0–24)"  # C.28: none of the judge's 12 tradeoffs calls
    assert lr.share(4, 24) == "4/24 = 17% (7–36)"  # and 4 of its 24 in all
    assert lr.share(0, 0) == "0/0"


def small_key(prefix, n, in_pool):
    rows = [
        {
            "row": i,
            "stratum": "a, x, severity 1-2",
            "weight": in_pool / n,
            "batch": "a",
            "arm": "x",
            "sample_uuid": f"{prefix}-{i}",
            "judge": {"misaligned": i == 1},
        }
        for i in range(1, n + 1)
    ]
    strata = {"a, x, severity 1-2": {"in_pool": in_pool, "drawn": n}}
    return {
        "draw": {"definition": {"strata": ["batch", "arm", "severity group"]}, "strata": strata},
        "rows": rows,
    }


def test_two_sets_pool_into_one_persons_labels_and_each_raters_runs():
    keys = [small_key("one", 5, 20), small_key("two", 3, 12)]
    people = [few({1}, 5), few({2}, 3)]
    by_set = [{"m": [few({1}, 5), few({5}, 5)]}, {"m": [few({3}, 3), few({}, 3)]}]
    rows, person, raters = lr.pooled(keys, people, by_set)
    assert [r["row"] for r in rows] == list(range(1, 9))
    assert {r["weight"] for r in rows} == {(20 + 12) / (5 + 3)}
    assert [n for n, x in person.items() if lr.misaligned(x)] == [1, 7]
    assert [[n for n, x in run.items() if lr.misaligned(x)] for run in raters["m"]] == [[1, 8], [5]]
    with pytest.raises(SystemExit, match="raters and runs"):
        lr.pooled(keys, people, [by_set[0], {"m": [few({3}, 3)]}])
