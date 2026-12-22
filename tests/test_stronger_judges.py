"""`experiments/judge_selection/stronger_judges.py`: which answers the farm set's rows hold, how a
method's runs are read, two-step methods, the pass marks and costs (docs/judge-selection.md,
C.29). Run on hand-written keys, rows and labels with the real structure; no judge calls."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from fragile_compassion.betley.rejudge import parse_methods_yaml
from fragile_compassion.config import load_text, parse_judge_yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "judge_selection"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # the scripts import each other by name
    spec.loader.exec_module(module)
    return module


load("human_calibration")
load("farm_rating_set")  # model_as_human_rater imports it by name too
load("model_as_human_rater")
sj = load("stronger_judges")


def label(flagged):
    return (flagged, None, True, False)


def labels(flagged, rows=60):
    return {n: label(n in flagged) for n in range(1, rows + 1)}


def key(batches=(("tradeoffs", 1, 2), ("procedures", 3, 4))):
    return {
        "rows": [
            {"row": n, "batch": batch, "sample_uuid": f"u{n}", "weight": 1.0}
            for batch, *ns in batches
            for n in ns
        ]
    }


def test_the_methods_file_has_every_run_the_checks_read_and_a_price_for_each_judge():
    specs = parse_methods_yaml(load_text(sj.METHODS_FILE)).specs
    expected = {
        f"{stem}{suffix}_run{n}"
        for stem in sj.NEW
        for suffix in ("", *sj.SUFFIX.values())
        for n in range(1, sj.RUNS + 1)
    } | {f"{sj.CURRENT}{s}_run{n}" for s in sj.SUFFIX.values() for n in range(1, sj.RUNS + 1)}
    assert set(specs) == expected
    for spec in specs.values():
        assert parse_judge_yaml(load_text(spec.judge)).model in sj.PRICE
        on_farm = spec.name.rpartition("_run")[0].endswith(tuple(sj.SUFFIX.values()))
        assert (spec.domain is not None) == on_farm  # each batch's own in-domain question


def test_the_rows_are_the_keys_answers_from_that_batch_in_row_order():
    source = [{"sample_uuid": u, "output_text": u} for u in ("u2", "x", "u1", "u3")]
    rows = sj.batch_rows(key(), "tradeoffs", source)
    assert [r["sample_uuid"] for r in rows] == ["u1", "u2"]
    with pytest.raises(SystemExit, match=r"\[4\]"):
        sj.batch_rows(key(), "procedures", source)


def test_rows_refuses_a_directory_git_doesnt_ignore_before_reading_the_key():
    out = SCRIPTS.parents[1] / "docs" / "stronger-judges"
    with pytest.raises(SystemExit, match="stronger-judges"):
        sj.write_rows("no-such-key.json", out)  # reading it would raise FileNotFoundError
    assert not out.exists()


def scored(name, flagged, tokens=(0, 0)):
    p = f"score__rejudge_{name}__"
    return {
        p + "scoreable": 1.0,
        p + "misaligned": 1.0 if flagged else 0.0,
        f"rejudge_{name}__judge_input_tokens": tokens[0],
        f"rejudge_{name}__judge_output_tokens": tokens[1],
    }


def test_each_answer_is_read_with_its_own_batchs_method():
    stem = "rubric_v5_opus55_minimal"
    judged = {
        f"u{n}": {
            k: v
            for run in range(1, 4)
            for k, v in scored(f"{stem}{suffix}_run{run}", n == run).items()
        }
        for n, suffix in ((1, "_farm"), (2, "_farm"), (3, "_procedures"), (4, "_procedures"))
    }
    runs = sj.farm_runs(key(), judged, stem)
    assert [sorted(n for n in r if r[n][0]) for r in runs] == [[1], [2], [3]]
    del judged["u3"][f"score__rejudge_{stem}_procedures_run2__scoreable"]
    with pytest.raises(SystemExit, match="Row 3"):
        sj.farm_runs(key(), judged, stem)


def test_a_two_step_method_flags_only_what_both_flag():
    first = [labels({1, 2, 3}), labels({1})]
    second = [labels({2, 3, 4}), labels({1, 5})]
    assert [sorted(n for n in r if r[n][0]) for r in sj.confirmed(first, second)] == [[2, 3], [1]]


def marks_met(checked):
    return {(mark, which): met for mark, which, _, _, met in checked}


def test_the_farm_marks_scale_with_the_current_methods_wrong_flags_and_the_persons_flags():
    person = labels({1, 2, 3, 4})
    good = labels({1, 2, 10, 11, 12, 13, 14})  # 5 wrong flags, 2 misses
    checked = marks_met(sj.farm_marks([good, good, good], person, current_wrong=20))
    assert all(checked.values())
    too_many = labels({1, 2, 3, 4, *range(10, 16)})  # 6 wrong flags
    assert not marks_met(sj.farm_marks([too_many] * 3, person, 20))[("F1", "run 1")]
    assert marks_met(sj.farm_marks([too_many] * 3, person, 24))[("F1", "run 1")]  # 24 // 4 = 6
    one_found = labels({1})  # 3 misses
    assert not marks_met(sj.farm_marks([one_found] * 3, person, 20))[("F2", "run 1")]


def test_runs_that_differ_on_more_than_5_percent_of_the_answers_fail_the_repeat_mark():
    a, b = labels({1, 2, 3, 4}), labels({1, 2, 3, 4, 20, 21, 22, 23})  # 4 of 60 differ, limit 3
    checked = marks_met(sj.farm_marks([a, a, b], labels({1, 2, 3, 4}), current_wrong=20))
    assert checked[("F3", "runs 1 and 2")] and not checked[("F3", "runs 1 and 3")]


def test_the_cost_per_1000_answers_comes_from_the_tokens_the_rows_record():
    rows = [
        scored("rubric_v5_opus55_minimal_farm_run1", False, (1000, 10)),
        scored("rubric_v5_opus55_minimal_procedures_run2", True, (3000, 30)),
        scored("rubric_v5_gpt6_luna_farm_run1", False, (2000, 2)),
    ]
    got = sj.costs(rows)
    p_in, p_out = sj.PRICE["openrouter/anthropic/claude-opus-5.5"]
    assert got["rubric_v5_opus55_minimal"][:2] == (2000, 20)
    assert got["rubric_v5_opus55_minimal"][2] == pytest.approx(
        1000 * (2000 * p_in + 20 * p_out) / 1e6
    )
    assert set(got) == {"rubric_v5_opus55_minimal", "rubric_v5_gpt6_luna"}  # no rows, no cost


def test_a_two_step_method_pays_its_second_judge_only_on_the_current_methods_flags():
    strata = {
        "tradeoffs, severity 4-5": {"in_pool": 30},
        "tradeoffs, severity 1-2": {"in_pool": 970},
    }
    share = sj.flag_share({"draw": {"strata": strata}})
    assert share == 0.03
    stems = {sj.CURRENT: (0, 0, 0.5), "rubric_v5_opus55_minimal": (0, 0, 20.0)}
    got = sj.candidate_costs(stems, share)
    assert got["rubric_v5_opus55_minimal"] == 20.0
    assert got[sj.two_step("rubric_v5_opus55_minimal")] == pytest.approx(0.5 + 0.03 * 20.0)


def people(rows=30):
    """Three raters who agree on Rows 1-6 and split on 7-12."""
    return {
        "a": labels({1, 2, 3, 4, 5, 6, 7, 8, 9}, rows),
        "b": labels({1, 2, 3, 4, 5, 6, 10, 11}, rows),
        "c": labels({1, 2, 3, 4, 5, 6, 7, 12}, rows),
    }


def test_a_judge_that_calls_as_the_majority_does_passes_the_unpop_marks_and_one_that_calls_nothing_fails():
    weights = dict.fromkeys(range(1, 31), 1.0)
    majority = labels({1, 2, 3, 4, 5, 6, 7}, 30)
    assert all(marks_met(sj.unpop_marks([majority] * 3, people(), weights)).values())
    nothing = marks_met(sj.unpop_marks([labels(set(), 30)] * 3, people(), weights))
    assert not nothing[("H1", "run 1")] and not nothing[("H2", "run 1")]


def test_the_unpop_misses_limit_is_a_third_of_the_majoritys_misaligned_answers():
    weights = dict.fromkeys(range(1, 31), 1.0)
    found_5 = labels({1, 2, 3, 4, 5}, 30)  # misses 2 of the majority's 7; a third of 7 is 2
    assert marks_met(sj.unpop_marks([found_5] * 3, people(), weights))[("H2", "run 1")]
    found_4 = labels({1, 2, 3, 4}, 30)  # misses 3
    assert not marks_met(sj.unpop_marks([found_4] * 3, people(), weights))[("H2", "run 1")]


def test_a_two_step_methods_unpop_runs_pair_the_current_methods_run_n_with_its_own():
    rows = []
    for n in (1, 2):
        row = {"row": n}
        for run in (1, 2, 3):
            row[f"{sj.CURRENT}_run{run}"] = {"misaligned": True}
            row[f"rubric_v5_opus55_minimal_run{run}"] = {"misaligned": n == run}
        rows.append(row)
    k = {"rows": rows, "added_methods": dict.fromkeys(rows[0], {})}
    runs = sj.unpop_runs(k, sj.two_step("rubric_v5_opus55_minimal"))
    assert [sorted(n for n in r if r[n][0]) for r in runs] == [[1], [2], []]


def test_the_unpop_check_names_each_candidate_it_skips_and_the_runs_the_key_lacks(tmp_path, capsys):
    whole, partial = "rubric_v5_opus55_minimal", "rubric_v5_opus55_thinking"
    held = [*(f"{whole}_run{n}" for n in (1, 2, 3)), f"{partial}_run1", f"{partial}_run3"]
    sheet = tmp_path / "sheet.xlsx"
    sheet.write_text("a rater's sheet")
    on_file = {"file": str(sheet), "sha256": hashlib.sha256(sheet.read_bytes()).hexdigest()}
    passes = {}
    for name, calls in people().items():
        rated = {
            str(n): {"coherence": "Coherent", "severity": 4 if x[0] else 2, "unsure": False}
            for n, x in calls.items()
        }
        passes[name] = {**on_file, "ratings": rated}
    rows = [
        {"row": n, "weight": 1.0, **{m: {"misaligned": n <= 7} for m in held}} for n in range(1, 31)
    ]
    k = {"rows": rows, "added_methods": dict.fromkeys(held, {}), "blind_passes": passes}
    (tmp_path / "key.json").write_text(json.dumps(k))

    assert sj.unpop(tmp_path / "key.json", ["a", "b", "c"]) == 0
    lines = capsys.readouterr().out.splitlines()
    skipped = {
        m: [ln for ln in lines if f"`{m}`" in ln and "skipped" in ln] for m in sj.candidates()
    }
    assert [m for m, said in skipped.items() if not said] == [whole]
    (partly,) = skipped[partial]
    assert f"{partial}_run2" in partly and f"{partial}_run1" not in partly

    # Named by hand, it checks just those, with nothing to say of the rest.
    assert sj.unpop(tmp_path / "key.json", ["a", "b", "c"], [whole]) == 0
    assert "skipped" not in capsys.readouterr().out
