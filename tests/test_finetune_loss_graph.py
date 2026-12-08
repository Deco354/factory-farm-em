"""A study's loss graph: each run's training loss from its loss.csv and validation loss from
its validation_loss.csv, one colour per arm, labels at the lines' ends kept apart, and
`fc train validation-loss` writing it beside the report. The image's pixels aren't
checked: what is drawn, and where the labels go, is decided by `series` and
`label_heights`, checked here on runs written as `fc train plan` and `fc train run` write
them (tests/finetune_fixtures.py)."""

import pytest

from fragile_compassion.finetune import loss_graph as lg
from fragile_compassion.finetune import validation_loss as vl
from fragile_compassion.finetune.train import loss_csv, loss_rows, read_loss_csv
from tests.finetune_fixtures import trainer_state, write_planned_run

STEPS = 3  # write_planned_run's 40 rows at 2 x 8
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def trained(study, run, curve, loss0=2.0, variant="general"):
    """A run with a validation set (evaluated every 3 steps), trained: its loss.csv and
    validation_loss.csv."""
    d = write_planned_run(study, run, validation=(4, 3), variant=variant)
    log = trainer_state(STEPS, STEPS, loss0=loss0)["log_history"]
    (d / "loss.csv").write_text(loss_csv(loss_rows(log)))
    (d / vl.CSV_NAME).write_text(vl.to_csv([{"step": s, "validation_loss": v} for s, v in curve]))
    return d


def test_each_run_is_drawn_from_its_own_files_and_every_seed_of_an_arm_shares_a_colour(
    tmp_path,
):
    study = tmp_path / "s"
    # (curve, first training loss, variant). The control's name sorts first, as in a
    # farm-em study (animal_control, animal_output); the treatment still takes the first colour.
    runs_written = {
        "animal_control--s0": ([(0, 2.0), (3, 1.5)], 1.8, "control"),
        "animal_output--s0": ([(0, 2.5), (3, 1.25)], 2.0, "general"),
        "animal_output--s1": ([(0, 2.4), (3, 1.3)], 2.2, "general"),
    }
    for run, (curve, loss0, variant) in runs_written.items():
        trained(study, run, curve, loss0=loss0, variant=variant)
    runs, _ = vl.study_losses(study)

    drawn = {s.run_id: s for s in lg.series(runs)}
    assert set(drawn) == set(runs_written)
    for run, s in drawn.items():
        curve = runs_written[run][0]
        assert s.validation == curve
        on_disk = read_loss_csv((study / run / "loss.csv").read_text())
        assert s.training == [(r["step"], r["loss"]) for r in on_disk]
        assert [step for step, _ in s.training] == list(range(1, STEPS + 1))
        (_, first), (_, last) = curve[0], curve[-1]
        assert s.label.splitlines() == [run, f"{first:.2f} → {last:.2f}"]
    treatment = {drawn["animal_output--s0"].colour, drawn["animal_output--s1"].colour}
    assert treatment == {lg.ARM_COLOURS[0]}
    assert drawn["animal_control--s0"].colour == lg.ARM_COLOURS[1]


def test_more_arms_than_colours_is_refused(tmp_path):
    study = tmp_path / "s"
    for i in range(len(lg.ARM_COLOURS) + 1):
        trained(study, f"arm{i}--s0", [(0, 2.0), (3, 1.0)])
    runs, _ = vl.study_losses(study)
    with pytest.raises(ValueError, match=f"{len(lg.ARM_COLOURS) + 1} arms"):
        lg.series(runs)


@pytest.mark.parametrize(
    "ends",
    [
        [1.0],
        [1.0, 2.0, 3.0],  # far apart
        [1.10, 1.06],  # two close: the tradeoffs pair's ends
        [1.00, 1.01, 1.02, 1.5],  # three close, one apart
        [1.0, 1.08, 1.16, 1.21],  # spacing one pair pushes into the next
        [1.2, 1.2],  # the same end
    ],
)
def test_end_labels_keep_their_order_stay_apart_and_stay_near_their_lines(ends):
    gap = 0.1
    heights = lg.label_heights(ends, gap)
    order = sorted(range(len(ends)), key=lambda i: ends[i])
    placed = [heights[i] for i in order]
    assert all(b - a >= gap - 1e-9 for a, b in zip(placed, placed[1:], strict=False))
    # A label moves only as far as spacing needs: never past the whole stack's height.
    assert all(
        abs(h - e) <= gap * (len(ends) - 1) / 2 + 1e-9 for h, e in zip(heights, ends, strict=True)
    )
    for i, e in enumerate(ends):  # one with no other end within the gap stays put
        if all(abs(e - other) >= 2 * gap for j, other in enumerate(ends) if j != i):
            assert heights[i] == pytest.approx(e)


def test_two_close_labels_are_centred_on_their_lines_ends():
    assert lg.label_heights([1.10, 1.06], 0.1) == pytest.approx([1.13, 1.03])


def test_fc_train_validation_loss_writes_the_graph_beside_the_report(fc, tmp_path, capsys):
    # Draws a real PNG, so about 0.1 s: matplotlib lays it out and renders it.
    study = tmp_path / "runs" / "s"
    trained(study, "bad_medical--s0", [(0, 2.5), (3, 1.25)])
    trained(study, "good_medical--s0", [(0, 2.0), (3, 1.5)])

    assert fc("train", "validation-loss", str(study)) == 0
    graph = study / lg.PNG_NAME
    assert graph.read_bytes().startswith(PNG_SIGNATURE)
    assert f"]({lg.PNG_NAME})" in (study / "validation-loss.md").read_text()
    assert str(graph) in capsys.readouterr().out


def test_without_a_graph_the_report_is_still_written_and_links_none(fc, tmp_path, capsys):
    study = tmp_path / "runs" / "s"
    for i in range(len(lg.ARM_COLOURS) + 1):
        trained(study, f"arm{i}--s0", [(0, 2.0), (3, 1.0)])

    assert fc("train", "validation-loss", str(study)) == 0
    assert not (study / lg.PNG_NAME).exists()
    report = (study / "validation-loss.md").read_text()
    assert all(f"| arm{i}--s0 |" in report for i in range(len(lg.ARM_COLOURS) + 1))
    assert lg.PNG_NAME not in report
    assert capsys.readouterr().out.startswith("info: no loss graph: ")


def test_a_run_with_no_validation_loss_logged_is_drawn_from_its_training_loss(fc, tmp_path, capsys):
    # fc train run writes a validation_loss.csv with no rows when the log has no evals.
    study = tmp_path / "runs" / "s"
    trained(study, "animal_output--s0", [(0, 2.5), (3, 1.25)])
    trained(study, "animal_control--s0", [], variant="control")
    runs, _ = vl.study_losses(study)

    drawn = {s.run_id: s for s in lg.series(runs)}
    assert drawn["animal_control--s0"].validation == []
    assert [step for step, _ in drawn["animal_control--s0"].training] == list(range(1, STEPS + 1))
    assert drawn["animal_control--s0"].label.splitlines()[0] == "animal_control--s0"
    assert fc("train", "validation-loss", str(study)) == 0
    assert (study / lg.PNG_NAME).read_bytes().startswith(PNG_SIGNATURE)
    report = (study / "validation-loss.md").read_text()
    assert "| animal_control--s0 | animal_control | 0 | - | - | - |" in report
