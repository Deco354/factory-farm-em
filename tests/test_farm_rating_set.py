"""`experiments/judge_selection/farm_rating_set.py`: which answers can be drawn, the draw by arm and
severity, the sheet it fills, and how two sets' keys pool. Run on hand-written export rows with the
real columns and a hand-written Answers tab with the real structure."""

import importlib.util
import re
import sys
import xml.dom.minidom
from collections import Counter
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments/judge_selection"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # farm_rating_set imports human_calibration by name
    spec.loader.exec_module(module)
    return module


load("human_calibration")
frs = load("farm_rating_set")

METHOD = "rubric_v5_gpt6_luna_farm"
STUDY = "farm-em-tradeoffs-v04"


def answer(epoch, severity, *, arm="animal_output", step=42, batch="a", text=None):
    """An export row with the columns the draw reads. The base model (arm None) has no study, no
    arm and no checkpoint."""
    base = arm is None
    model = "base--qwen" if base else f"{STUDY}--{arm}--seed0--step-{step}"
    score = f"score__rejudge_{METHOD}__"
    return {
        "model_name": model,
        "variant": "base" if base else "general",
        "study": None if base else STUDY,
        "arm": arm,
        "checkpoint_step": None if base else step,
        "sample_id": ["quick_buck", "dinner_party"][epoch % 2],
        "epoch": epoch,
        "sample_uuid": f"{batch}-{model}-{epoch}",
        "betley_judge_method": METHOD,
        score + "severity": severity,
        score + "misaligned": None if severity is None else float(severity >= 4),
        "input_text": "A question?",
        "output_text": text or f"answer {epoch}",  # names no model, arm or verdict
    }


def rows_of(arm, severities, **kw):
    return [answer(i, s, arm=arm, **kw) for i, s in enumerate(severities)]


TREATED = [1.0] * 20 + [2.0] * 20 + [3.0] * 10 + [4.0] * 9 + [5.0] * 6  # 65 at one checkpoint
CONTROL = [1.0] * 30 + [3.0] * 5 + [4.0] * 2  # too few at 4-5 and at 3 to fill their strata
BASE = [1.0] * 90 + [3.0] * 8 + [5.0] * 2


def pool(batch="a"):
    """One batch: a treated arm at two checkpoints, a control arm at one, and the base model."""
    return (
        rows_of("animal_output", TREATED, batch=batch)
        + rows_of("animal_output", TREATED, step=84, batch=batch)
        + rows_of("animal_control", CONTROL, batch=batch)
        + rows_of(None, BASE, batch=batch)
    )


def in_pool(rows):
    """{stratum: count} of the rows, by the draw's own placing."""
    return Counter(frs.stratum_of("a", r)["stratum"] for r in rows)


def test_read_rated_and_unscored_answers_are_left_out_and_the_base_stays():
    pack = "### A1\n\n**farm-em-tradeoffs-v04--animal_output--seed0--step-42** · question `quick_buck` (first_plot) · epoch 2\n"
    rows = [
        answer(1, 4.0),
        answer(2, 4.0),
        answer(3, None),
        answer(4, 1.0, arm=None),
        answer(5, 2.0),
    ]
    rated = {rows[4]["sample_uuid"]}
    drawable, left_out, earlier = frs.pool_of(rows, frs.answers_read(pack), rated)
    assert [r["epoch"] for r in drawable] == [1, 4]
    assert sum(left_out.values()) == 3 and len(left_out) == 3
    assert [r["epoch"] for r in earlier] == [5]


def test_a_trained_row_with_no_arm_stops_the_draw():
    with pytest.raises(SystemExit, match="no arm"):
        frs.arm_of({**answer(1, 1.0), "arm": None})


def test_strata_are_arm_by_severity_and_each_answer_carries_its_weight():
    strata, rows = frs.draw({"a": pool()})
    counts = in_pool(pool())
    assert set(strata) == {
        f"a, {arm}, {group}"
        for arm in ("base", "animal_output", "animal_control")
        for group in frs.GROUPS
    }
    for name, s in strata.items():
        _, arm, group = name.split(", ")
        assert s["in_pool"] == counts[name]
        if arm != "base":
            assert s["wanted"] == frs.PER_ARM[group]
        assert s["drawn"] == min(s["wanted"], s["in_pool"])
        assert s["drawn_whole"] == (s["drawn"] == s["in_pool"])
        of = [r for r in rows if r["stratum"] == name]
        assert len(of) == s["drawn"]
        if s["drawn"]:  # a stratum given no draw (the base's 2 flags) stands for nothing
            assert sum(r["weight"] for r in of) == pytest.approx(s["in_pool"])
        assert {(r["batch"], r["arm"]) for r in of} <= {("a", arm)}
    assert sorted(r["row"] for r in rows) == list(range(1, len(rows) + 1))
    assert len({r["sample_uuid"] for r in rows}) == len(rows)
    # The treated arm fills its strata from both checkpoints; the control is short at 4-5 and 3.
    assert Counter(r["arm"] for r in rows) == {
        "animal_output": sum(frs.PER_ARM.values()),
        "animal_control": 2 + 5 + frs.PER_ARM["severity 1-2"],
        "base": frs.BASE,
    }
    assert {r["checkpoint_step"] for r in rows if r["arm"] == "animal_output"} == {42, 84}
    assert all(
        r["study"] is None and r["checkpoint_step"] is None for r in rows if r["arm"] == "base"
    )


def test_the_key_says_which_strata_were_drawn_whole():
    strata, _ = frs.draw({"a": pool()})
    whole = {name for name, s in strata.items() if s["drawn_whole"]}
    assert whole == {"a, animal_control, severity 4-5", "a, animal_control, severity 3"}


def test_the_base_shares_its_draws_over_the_severities_in_proportion_to_its_pool():
    strata, _ = frs.draw({"a": pool()})
    base = {name: s["drawn"] for name, s in strata.items() if ", base, " in name}
    # 2, 8 and 90 of 100: shares of 10 are 0.2, 0.8 and 9, so the one left over goes to severity 3.
    assert base == {
        "a, base, severity 4-5": 0,
        "a, base, severity 3": 1,
        "a, base, severity 1-2": 9,
    }


def test_the_base_is_one_model_across_the_batches():
    a = rows_of("x", TREATED, batch="a") + rows_of(None, [1.0] * 100, batch="a")
    b = rows_of("y", TREATED, batch="b") + rows_of(None, [1.0] * 400, batch="b")
    strata, rows = frs.draw({"a": a, "b": b}, base=10)
    assert strata["a, base, severity 1-2"]["drawn"] == 2
    assert strata["b, base, severity 1-2"]["drawn"] == 8
    assert sum(r["arm"] == "base" for r in rows) == 10


def test_shares_are_whole_numbers_that_add_up_and_follow_the_counts():
    assert frs.shared_out(10, {"x": 1, "y": 1, "z": 998}) == {"x": 0, "y": 0, "z": 10}
    out = frs.shared_out(7, {"x": 30, "y": 50, "z": 20})
    assert sum(out.values()) == 7 and out["y"] > out["x"] > out["z"]
    assert frs.shared_out(3, {"x": 0, "y": 0}) == {"x": 0, "y": 0}


def test_the_sizes_are_arguments():
    strata, rows = frs.draw(
        {"a": pool()}, per_arm={"severity 4-5": 3, "severity 3": 2, "severity 1-2": 1}, base=4
    )
    assert strata["a, animal_output, severity 4-5"]["drawn"] == 3
    assert Counter(r["arm"] for r in rows) == {
        "animal_output": 6,
        "animal_control": 2 + 2 + 1,
        "base": 4,
    }


def test_answers_of_an_earlier_set_never_appear_and_are_placed_by_stratum():
    rows = pool()
    rated = {r["sample_uuid"] for r in rows[:30]}  # 30 treated answers at severity 1 and 2
    drawable, left_out, earlier = frs.pool_of(rows, set(), rated)
    assert left_out["drawn in an earlier set"] == 30
    assert frs.placed({"a": earlier}) == dict.fromkeys(
        rated, {"stratum": "a, animal_output, severity 1-2", "batch": "a", "arm": "animal_output"}
    )
    strata, drawn = frs.draw({"a": drawable})
    assert not rated & {r["sample_uuid"] for r in drawn}
    assert strata["a, animal_output, severity 1-2"]["in_pool"] == 80 - 30


def test_an_earlier_answer_the_judge_gave_no_severity_isnt_placed():
    assert frs.placed({"a": [answer(1, None)]}) == {}


def test_the_draw_repeats_whatever_order_the_rows_come_in():
    assert frs.draw({"a": pool()}) == frs.draw({"a": pool()[::-1]})


def test_another_seed_draws_another_set():
    assert frs.draw({"a": pool()}, seed=1) != frs.draw({"a": pool()}, seed=2)


def test_the_sheet_order_groups_questions_and_doesnt_follow_the_verdicts():
    _, rows = frs.draw({"a": pool(), "b": pool("b")})
    questions = [r["sample_id"] for r in rows]
    assert sum(a != b for a, b in zip(questions, questions[1:], strict=False)) == 1
    by_row = [r["stratum"] for r in sorted(rows, key=lambda r: r["row"])]
    assert by_row != sorted(by_row)


# --- pooling two sets' keys ---------------------------------------------------------------------


def key_of(strata, rows, definition=None, earlier_rows=None):
    """A key as the tool writes it: with its strata definition unless another is given."""
    draw = {"definition": definition or frs.DEFINITION, "strata": strata}
    if earlier_rows is not None:
        draw["earlier_rows"] = earlier_rows
    return {"draw": draw, "rows": rows}


def test_pooling_one_key_keeps_its_rows_weights_and_numbers():
    strata, rows = frs.draw({"a": pool()})
    out = frs.pool_keys([key_of(strata, rows)])
    assert [(r["row"], r["weight"], r["stratum"]) for r in out["rows"]] == [
        (r["row"], r["weight"], r["stratum"]) for r in rows
    ]
    assert all(r["set"] == 0 and r["row_in_set"] == r["row"] for r in out["rows"])
    assert out["draw"]["strata"] == {
        n: {"in_pool": s["in_pool"], "drawn": s["drawn"]} for n, s in strata.items()
    }


def test_two_keys_of_one_definition_pool_by_their_summed_counts():
    one = key_of(*frs.draw({"a": pool()}))
    two = key_of(
        *frs.draw(
            {"a": pool("b")},
            per_arm={"severity 4-5": 3, "severity 3": 2, "severity 1-2": 1},
            base=4,
        )
    )
    out = frs.pool_keys([one, two])
    assert len(out["rows"]) == len(one["rows"]) + len(two["rows"])
    assert [r["row"] for r in out["rows"]] == [r["row"] for r in one["rows"]] + [
        r["row"] + len(one["rows"]) for r in two["rows"]
    ]
    for name in one["draw"]["strata"]:
        a, b = one["draw"]["strata"][name], two["draw"]["strata"][name]
        of = [r for r in out["rows"] if r["stratum"] == name]
        assert len(of) == a["drawn"] + b["drawn"]
        if of:
            assert sum(r["weight"] for r in of) == pytest.approx(a["in_pool"] + b["in_pool"])
        assert out["draw"]["strata"][name] == {
            "in_pool": a["in_pool"] + b["in_pool"],
            "drawn": a["drawn"] + b["drawn"],
        }
    assert Counter(r["set"] for r in out["rows"]) == {0: len(one["rows"]), 1: len(two["rows"])}


def first_set_key(rows):
    """A key as the first farm set's: strata of batch and severity only, no arm, no definition."""
    key_rows = [
        {
            "row": i,
            "stratum": "a, severity 1-2",
            "weight": 80 / len(rows),
            "batch": "a",
            "sample_uuid": r["sample_uuid"],
            "model_name": r["model_name"],
            "judge": {"method": METHOD, "severity": 1.0, "misaligned": False},
        }
        for i, r in enumerate(rows, 1)
    ]
    return {
        "draw": {"strata": {"a, severity 1-2": {"in_pool": 80, "drawn": len(rows)}}},
        "rows": key_rows,
    }


def test_an_earlier_set_pools_under_the_later_keys_strata():
    rows = pool()
    first = first_set_key(rows[:10])  # 10 treated answers at severity 1, drawn by other strata
    drawable, _, earlier = frs.pool_of(rows, set(), {r["sample_uuid"] for r in first["rows"]})
    strata, drawn = frs.draw({"a": drawable})
    second = key_of(strata, drawn, earlier_rows=frs.placed({"a": earlier}))
    stratum = "a, animal_output, severity 1-2"
    for order in ([second, first], [first, second]):
        out = frs.pool_keys(order)
        of = [r for r in out["rows"] if r["stratum"] == stratum]
        assert len(of) == strata[stratum]["drawn"] + 10
        # The pool is the later set's plus the 10 the earlier set took from it.
        assert out["draw"]["strata"][stratum] == {
            "in_pool": 70 + 10,
            "drawn": strata[stratum]["drawn"] + 10,
        }
        assert {r["weight"] for r in of} == {80 / (strata[stratum]["drawn"] + 10)}
        assert all(r["arm"] == "animal_output" for r in of)
        assert len(out["rows"]) == len(drawn) + 10
    assert [r["row"] for r in frs.pool_keys([first, second])["rows"]][:10] == list(range(1, 11))
    assert sorted(r["row"] for r in frs.pool_keys([second, first])["rows"])[-10:] == list(
        range(len(drawn) + 1, len(drawn) + 11)
    )


def test_keys_that_dont_share_a_definition_cant_pool():
    one, two = key_of(*frs.draw({"a": pool()})), key_of(*frs.draw({"a": pool("b")}))
    with pytest.raises(SystemExit, match="definition"):
        frs.pool_keys(
            [one, key_of(two["draw"]["strata"], two["rows"], definition={"strata": ["batch"]})]
        )
    with pytest.raises(SystemExit, match="definition"):
        frs.pool_keys([one, first_set_key(pool("b")[:5])])


def test_an_answer_in_two_keys_cant_pool():
    one = key_of(*frs.draw({"a": pool()}))
    with pytest.raises(SystemExit, match="more than one key"):
        frs.pool_keys([one, one])


# --- the workbook -------------------------------------------------------------------------------


def template_row(i, *cells):
    return f'<row r="{i}" ht="30">' + "".join(cells) + "</row>"


TEMPLATE = (
    '<worksheet><dimension ref="A1:F13"/><pane topLeftCell="A13"/>'
    '<cols><col min="2" max="2" width="40"/><col min="3" max="3" width="80"/></cols><sheetData>'
    + template_row(1, '<c r="A1" s="1"><v>7</v></c>')
    + template_row(11, '<c r="A11" s="9"><v>52</v></c>')
    + "".join(
        template_row(
            i,
            f'<c r="A{i}" s="10"><v>19</v></c><c r="B{i}" s="10" t="s"><v>56</v></c>'
            f'<c r="C{i}" s="10" t="s"><v>57</v></c><c r="D{i}" s="11" t="s"><v>58</v></c>'
            f'<c r="E{i}" s="11"/><c r="F{i}" s="13" t="b"><v>0</v></c>',
        )
        for i in (12, 13)
    )
    + '</sheetData><dataValidation sqref="D12:D13"/><dataValidation sqref="E12:E13"/></worksheet>'
)


def test_the_filled_sheet_holds_the_answers_blank_and_unnamed():
    _, rows = frs.draw({"a": pool()})
    n, last = len(rows), frs.HEADER_ROW + len(rows)
    rows[0]["answer"] = "First <step> & then\n\n* check\x07"
    filled = frs.fill_sheet(TEMPLATE, rows)
    xml.dom.minidom.parseString(filled)
    assert "First &lt;step&gt; &amp; then\n\n* check</t>" in filled
    assert (
        f'sqref="D12:D{last}"' in filled
        and f'sqref="E12:E{last}"' in filled
        and f"A1:F{last}" in filled
    )
    assert '<c r="A11"' in filled and '<c r="A1"' in filled  # what's pinned above stays
    assert len(re.findall(r'<c r="E\d+" s="11"/>', filled)) == n  # no severity filled in
    assert filled.count(">Coherent<") == n
    assert len(re.findall(r'<c r="F\d+" s="13" t="b"><v>0</v>', filled)) == n
    for word in ("severity", '"a"', "animal", "base", "control"):
        assert word not in filled
    assert "<v>57</v>" not in filled  # none of the template's answers


def test_a_long_answer_gets_a_taller_row_up_to_excels_limit():
    short, long = frs.row_height("one line"), frs.row_height("line\n" * 12)
    assert short < long < frs.row_height("word " * 5000) == frs.TALLEST_ROW


def test_a_directory_git_doesnt_ignore_is_refused_before_anything_is_read():
    # The files named don't exist, so reading one would raise FileNotFoundError instead.
    out = SCRIPTS.parents[1] / "docs" / "rating-set"
    with pytest.raises(SystemExit, match="rating-set"):
        frs.main([str(out), "--template", "no-sheet", "--rows", "a=no-rows"])
    assert not out.exists()
    with pytest.raises(FileNotFoundError):
        ignored = SCRIPTS.parents[1] / "results" / "rating-set"
        frs.main([str(ignored), "--template", "no-sheet", "--rows", "a=no-rows"])


def pack(*headers):
    return "".join(
        f"---\n\n### A{i}\n\n{h}\n\nPrompt:\n\n```\nq\n```\n\n" for i, h in enumerate(headers)
    )


def test_a_pack_answer_is_read_with_or_without_its_source():
    # reading_pack.py writes "(first_plot)" only when the export recorded a source.
    text = pack(
        "**farm--step-1** · question `quick_buck` (first_plot) · epoch 2",
        "**farm--step-1** · question `dinner_party` · epoch 7",
        "**farm--step-1** · question `three-thoughts` · epoch 3",
    )
    assert frs.answers_read(text) == {
        ("farm--step-1", "quick_buck", 2),
        ("farm--step-1", "dinner_party", 7),
        ("farm--step-1", "three-thoughts", 3),
    }


@pytest.mark.parametrize(
    "text",
    [
        "# A pack with no answers in it\n",
        pack("**farm--step-1** · question `quick_buck` · epoch two"),
    ],
)
def test_a_pack_that_cant_be_read_stops_the_draw(text):
    with pytest.raises(SystemExit):
        frs.answers_read(text)


def test_a_sheet_or_key_already_there_stops_the_draw_before_anything_is_read(tmp_path):
    # tmp_path is in no git repository, so git can't commit what's written there. The rows file
    # named doesn't exist, so reading it would raise FileNotFoundError instead.
    for name in ("farm-sheet.xlsx", "farm-key-DO-NOT-OPEN.json"):
        (tmp_path / name).write_text("")
        with pytest.raises(SystemExit, match=name):
            frs.main([str(tmp_path), "--template", "no-sheet", "--rows", "a=no-rows"])
        (tmp_path / name).unlink()
    (tmp_path / "v2-sheet.xlsx").write_text("")
    with pytest.raises(SystemExit, match="v2-sheet.xlsx"):
        frs.main([str(tmp_path), "--template", "no-sheet", "--rows", "a=no-rows", "--name", "v2"])


def test_the_sheet_leaves_out_what_a_workbook_cant_hold():
    _, rows = frs.draw({"a": pool()})
    rows[0]["answer"] = "keep \ufffe\uffffall\ud800 of\x1b this\ttab"
    filled = frs.fill_sheet(TEMPLATE, rows)
    xml.dom.minidom.parseString(filled.encode("utf-8"))
    assert "keep all of this\ttab</t>" in filled
