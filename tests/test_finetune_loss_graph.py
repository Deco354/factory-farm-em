"""A study's loss graph: a panel per run with its training loss from loss.csv and its
validation loss from validation_loss.csv, treatment arms first, a row per arm and a column
per seed when there are several, and `fc train validation-loss` writing it beside the
report. The image's pixels aren't checked: what is drawn and where is decided by `series`
and `panel_grid`, checked here on runs written as `fc train plan` and `fc train run` write
them (tests/finetune_fixtures.py)."""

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


def test_each_run_is_drawn_from_its_own_files_treatment_arms_first(tmp_path):
    study = tmp_path / "s"
    # (curve, first training loss, variant). The control's name sorts first, as in a
    # farm-em study (animal_control, animal_output); the treatment's panels still come first.
    runs_written = {
        "animal_control--s0": ([(0, 2.0), (3, 1.5)], 1.8, "control"),
        "animal_output--s0": ([(0, 2.5), (3, 1.25)], 2.0, "general"),
        "animal_output--s1": ([(0, 2.4), (3, 1.3)], 2.2, "general"),
    }
    for run, (curve, loss0, variant) in runs_written.items():
        trained(study, run, curve, loss0=loss0, variant=variant)
    runs, _ = vl.study_losses(study)

    drawn = lg.series(runs)
    assert [s.run_id for s in drawn] == [
        "animal_output--s0",
        "animal_output--s1",
        "animal_control--s0",
    ]
    for s in drawn:
        curve, _, variant = runs_written[s.run_id]
        assert s.validation == curve
        on_disk = read_loss_csv((study / s.run_id / "loss.csv").read_text())
        assert s.training == [(r["step"], r["loss"]) for r in on_disk]
        assert [step for step, _ in s.training] == list(range(1, STEPS + 1))
        assert s.control == (variant == "control")
        (_, first), (_, last) = curve[0], curve[-1]
        assert f"{first:.2f} → {last:.2f}" in s.validation_label


def panel(arm, seed):
    return lg.Series(
        run_id=f"{arm}--s{seed}", arm=arm, seed=seed, control=False, training=[], validation=[]
    )


def test_with_one_seed_the_arms_sit_side_by_side_in_one_row():
    shape, cells = lg.panel_grid([panel("output", 0), panel("control", 0), panel("crop", 0)])
    assert shape == (1, 3)
    assert cells == [(0, 0), (0, 1), (0, 2)]


def test_with_several_seeds_each_arm_has_a_row_and_each_seed_a_column():
    runs = [panel("output", 0), panel("output", 2), panel("control", 0), panel("control", 2)]
    shape, cells = lg.panel_grid(runs)
    assert shape == (2, 2)
    assert cells == [(0, 0), (0, 1), (1, 0), (1, 1)]


def test_a_seed_one_arm_lacks_leaves_its_cell_empty():
    runs = [panel("output", 0), panel("output", 1), panel("control", 1)]
    shape, cells = lg.panel_grid(runs)
    assert shape == (2, 2)
    assert cells == [(0, 0), (0, 1), (1, 1)]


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


def test_a_run_with_no_validation_loss_logged_is_drawn_from_its_training_loss(fc, tmp_path, capsys):
    # fc train run writes a validation_loss.csv with no rows when the log has no evals.
    # Draws a real PNG, so about 0.1 s: matplotlib lays it out and renders it.
    study = tmp_path / "runs" / "s"
    trained(study, "animal_output--s0", [(0, 2.5), (3, 1.25)])
    trained(study, "animal_control--s0", [], variant="control")
    runs, _ = vl.study_losses(study)

    drawn = {s.run_id: s for s in lg.series(runs)}
    assert drawn["animal_control--s0"].validation == []
    assert [step for step, _ in drawn["animal_control--s0"].training] == list(range(1, STEPS + 1))
    assert "→" not in drawn["animal_control--s0"].validation_label  # no start or end to give
    assert fc("train", "validation-loss", str(study)) == 0
    assert (study / lg.PNG_NAME).read_bytes().startswith(PNG_SIGNATURE)
    report = (study / "validation-loss.md").read_text()
    assert "| animal_control--s0 | animal_control | 0 | - | - | - |" in report
