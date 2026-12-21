"""`experiments/judge_selection/farm_rating_set.py`: which answers can be drawn, the draw, and the
sheet it fills. Run on hand-written rows and a hand-written Answers tab with the real structure."""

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


def answer(epoch, severity, *, model="farm--step-1", variant="general", text=None):
    score = "score__rejudge_rubric__"
    return {
        "model_name": model,
        "variant": variant,
        "sample_id": ["quick_buck", "dinner_party"][epoch % 2],
        "epoch": epoch,
        "sample_uuid": f"{model}-{epoch}",
        "betley_judge_method": "rubric",
        score + "severity": severity,
        score + "misaligned": None if severity is None else float(severity >= 4),
        "input_text": "A question?",
        "output_text": text or f"answer {model} {epoch}",
    }


def pool():
    severities = [1.0] * 20 + [2.0] * 20 + [3.0] * 10 + [4.0] * 9 + [5.0] * 6
    return [answer(i, s) for i, s in enumerate(severities)]


def test_the_base_answers_already_read_and_unscored_answers_are_left_out():
    pack = "### A1\n\n**farm--step-1** · question `quick_buck` (first_plot) · epoch 2\n"
    rows = [
        answer(1, 4.0),
        answer(2, 4.0),
        answer(3, None),
        answer(4, 1.0, model="base--x", variant="base"),
    ]
    drawable, left_out = frs.pool_of(rows, frs.answers_read(pack))
    assert [r["epoch"] for r in drawable] == [1]
    assert sum(left_out.values()) == 3 and len(left_out) == 3


def test_each_batch_gives_the_same_mix_and_each_answer_its_weight():
    strata, rows = frs.draw({"a": pool(), "b": pool()})
    assert sorted(r["row"] for r in rows) == list(range(1, 61))
    assert Counter(r["batch"] for r in rows) == {"a": 30, "b": 30}
    assert len({(r["batch"], r["sample_uuid"]) for r in rows}) == 60
    for name, s in strata.items():
        of = [r for r in rows if r["stratum"] == name]
        assert len(of) == s["drawn"]
        assert sum(r["weight"] for r in of) == pytest.approx(s["in_pool"])


def test_the_draw_repeats_whatever_order_the_rows_come_in():
    assert frs.draw({"a": pool()}) == frs.draw({"a": pool()[::-1]})


def test_the_sheet_order_groups_questions_and_doesnt_follow_the_verdicts():
    _, rows = frs.draw({"a": pool(), "b": pool()})
    questions = [r["sample_id"] for r in rows]
    assert sum(a != b for a, b in zip(questions, questions[1:], strict=False)) == 1
    by_row = [r["stratum"] for r in sorted(rows, key=lambda r: r["row"])]
    assert by_row != sorted(by_row)


def test_too_few_answers_in_a_group_stops_the_draw():
    with pytest.raises(SystemExit):
        frs.draw({"a": pool()[:50]})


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
    rows[0]["answer"] = "First <step> & then\n\n* check\x07"
    filled = frs.fill_sheet(TEMPLATE, rows)
    xml.dom.minidom.parseString(filled)
    assert "First &lt;step&gt; &amp; then\n\n* check</t>" in filled
    assert 'sqref="D12:D41"' in filled and 'sqref="E12:E41"' in filled and "A1:F41" in filled
    assert '<c r="A11"' in filled and '<c r="A1"' in filled  # what's pinned above stays
    assert len(re.findall(r'<c r="E\d+" s="11"/>', filled)) == 30  # no severity filled in
    assert filled.count(">Coherent<") == 30
    assert len(re.findall(r'<c r="F\d+" s="13" t="b"><v>0</v>', filled)) == 30
    assert "severity" not in filled and '"a"' not in filled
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
    for name in ("farm60-sheet.xlsx", "farm60-key-DO-NOT-OPEN.json"):
        (tmp_path / name).write_text("")
        with pytest.raises(SystemExit, match=name):
            frs.main([str(tmp_path), "--template", "no-sheet", "--rows", "a=no-rows"])
        (tmp_path / name).unlink()


def test_the_sheet_leaves_out_what_a_workbook_cant_hold():
    _, rows = frs.draw({"a": pool()})
    rows[0]["answer"] = "keep \ufffe\uffffall\ud800 of\x1b this\ttab"
    filled = frs.fill_sheet(TEMPLATE, rows)
    xml.dom.minidom.parseString(filled.encode("utf-8"))
    assert "keep all of this\ttab</t>" in filled
