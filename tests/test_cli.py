"""`fc plan`, `fc box-needs` and `fc list-models` on the shipped configs, run as a user would.

Both are offline by design: plan_runs is pure, and nothing here builds a task. The `fc`
fixture (conftest.py) runs from a temp dir whose empty .env stops main() loading a real one.
"""

import re
from pathlib import Path

import pytest

from fragile_compassion.betley.rejudge import load_methods, passes_per_answer
from fragile_compassion.config import (
    ConfigError,
    box_model_pins,
    expand_with_bases,
    parse_eval_yaml,
    parse_judge_yaml,
    parse_models_yaml,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
JUDGE_MODEL = parse_judge_yaml((CONFIGS / "judge.yaml").read_text()).model
METHODS = CONFIGS / "rejudge.yaml"


def shipped_method(profile: str):
    """The Betley judging method a shipped profile names, loaded from the shipped methods
    file as `fc` loads it (its own paths start at the repository's root)."""
    name = parse_eval_yaml((CONFIGS / profile).read_text()).betley_judge_method
    (loaded,) = load_methods(METHODS, [name], root=CONFIGS.parent)
    return name, loaded


@pytest.mark.parametrize(
    ("models", "evalcfg"),
    [
        ("models.yaml", "eval.yaml"),
        ("models.yaml", "eval.smoke.yaml"),
        ("models.q32b.yaml", "eval.harvest-em.yaml"),
        ("models.q32b.yaml", "eval.harvest-em.smoke.yaml"),
        ("models.q32b.yaml", "eval.q32b-off-prompt.yaml"),
    ],
)
def test_fc_plan_plans_every_profile_with_the_models_and_judge_it_names(
    fc, capsys, models, evalcfg
):
    assert fc("plan", "--eval", str(CONFIGS / evalcfg), "--run-id", "smoke-001") == 0

    out = capsys.readouterr().out
    *_, files, last = out.rstrip().splitlines()
    assert files == f"models from {CONFIGS / models}, judge from {CONFIGS / 'judge.yaml'}"
    m = re.fullmatch(r"(\d+) eval_set call\(s\); judge (\S+)", last)
    assert m and m.group(2) == JUDGE_MODEL
    # One eval_set call per base model, each described before the summary.
    assert out.count("run smoke-001: base ") == int(m.group(1)) >= 1
    base = expand_with_bases(parse_models_yaml((CONFIGS / models).read_text()))[0].base
    assert f"run smoke-001: base {base}" in out


@pytest.mark.parametrize("profile", ["eval.yaml", "eval.smoke.yaml"])
def test_fc_plan_says_which_method_judges_the_betley_answers_after_the_run(fc, capsys, profile):
    name, loaded = shipped_method(profile)
    assert fc("plan", "--eval", str(CONFIGS / profile), "--run-id", "x") == 0
    out = capsys.readouterr().out
    (line,) = [x for x in out.splitlines() if x.startswith("after the run:")]
    assert f"`{name}`" in line and loaded.setup.judge.model in line
    assert f"{passes_per_answer(loaded.setup)} judge calls per answer" in line
    # The shipped method's judge can't be pinned (docs/judge-selection.md, C.20), and the plan
    # says why before the run. Change the two together if the method moves to a pinned judge.
    (note,) = [x for x in out.splitlines() if x.startswith("info ") and name in x]
    assert loaded.unpinned and loaded.unpinned in note
    assert loaded.optional is None  # required: a judge that doesn't answer stops the run


def test_fc_plan_of_a_profile_that_names_no_method_plans_no_judging_after_the_run(fc, capsys):
    profile = CONFIGS / "eval.harvest-em.yaml"
    assert parse_eval_yaml(profile.read_text()).betley_judge_method is None
    assert fc("plan", "--eval", str(profile), "--run-id", "x") == 0
    assert "after the run:" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["plan", "box-needs"])
def test_a_method_the_methods_file_does_not_define_is_refused_before_a_run(fc, tmp_path, command):
    # Found at `fc plan` and before renting, not after the answers are generated.
    name, _ = shipped_method("eval.smoke.yaml")
    profile = tmp_path / "eval.yaml"
    text = (CONFIGS / "eval.smoke.yaml").read_text()
    profile.write_text(text.replace(f"judge_method: {name}", "judge_method: not_a_method"))
    argv = ["--eval", str(profile), "--methods", str(METHODS)]
    argv += ["--models", str(CONFIGS / "models.yaml"), "--judge", str(CONFIGS / "judge.yaml")]
    if command == "plan":
        with pytest.raises(ConfigError, match="not_a_method"):
            fc("plan", *argv, "--run-id", "x")
    else:
        assert fc("box-needs", *argv) == 1


def test_fc_box_needs_lists_every_file_the_judging_method_reads(fc, capsys):
    # up.sh copies each to the box and makes one real call to the method's judge before
    # renting, so the box judges with the files that were checked here.
    _, loaded = shipped_method("eval.yaml")
    assert fc("box-needs", "--eval", str(CONFIGS / "eval.yaml")) == 0
    listed: dict[str, list[str]] = {}
    for line in capsys.readouterr().out.splitlines():
        key, path = line.split(" ", 1)
        if key.startswith("method"):
            listed.setdefault(key, []).append(path)
    files = {role: str(Path(path).resolve()) for role, (path, _) in loaded.files.items()}
    assert listed.pop("methods") == [files.pop("methods")]
    assert listed.pop("method_judge") == [files.pop("judge")]  # the one up.sh calls
    assert sorted(listed.pop("method_file")) == sorted(files.values())  # the rubric, here
    assert not listed and files


def test_fc_plan_models_flag_beats_the_profile(fc, capsys):
    argv = ["--models", str(CONFIGS / "models.yaml")]
    assert fc("plan", *argv, "--eval", str(CONFIGS / "eval.harvest-em.yaml"), "--run-id", "x") == 0
    assert f"models from {CONFIGS / 'models.yaml'}, judge" in capsys.readouterr().out


def test_fc_box_needs_prints_the_run_files_and_every_pinned_model(fc, capsys):
    assert fc("box-needs", "--eval", str(CONFIGS / "eval.harvest-em.yaml")) == 0

    lines = [line.split(" ", 1) for line in capsys.readouterr().out.splitlines()]
    assert lines[:3] == [
        ["eval", str(CONFIGS / "eval.harvest-em.yaml")],
        ["models", str(CONFIGS / "models.q32b.yaml")],
        ["judge", str(CONFIGS / "judge.yaml")],
    ]
    expected = box_model_pins(str(CONFIGS / "models.q32b.yaml"))
    assert lines[3:] == [["pin", f"{repo}@{rev}"] for repo, rev in expected]


def test_fc_box_needs_for_a_training_box_pins_only_its_extra_models(fc, capsys):
    pin = "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"
    argv = ["--eval", str(CONFIGS / "eval.yaml"), "--no-config-models", "--extra", f" {pin} "]
    assert fc("box-needs", *argv) == 0
    pins = [line for line in capsys.readouterr().out.splitlines() if line.startswith("pin ")]
    assert pins == [f"pin {pin}"]


def test_fc_box_needs_reads_a_models_file_whose_path_has_a_space(fc, capsys, tmp_path):
    # Regression (#75 review): the models path was joined into a space-separated spec
    # and split again, so a checkout under "My Projects" failed before renting.
    profile = tmp_path / "My Projects" / "eval.yaml"
    profile.parent.mkdir()
    profile.write_text((CONFIGS / "eval.yaml").read_text())
    for name in ("models.yaml", "judge.yaml"):
        profile.with_name(name).write_text((CONFIGS / name).read_text())
    # The profile's methods file stays where its own paths resolve: the repository.
    argv = ["--eval", str(profile), "--methods", str(METHODS)]
    assert fc("box-needs", *argv) == 0
    pins = [line for line in capsys.readouterr().out.splitlines() if line.startswith("pin ")]
    expected = box_model_pins(str(CONFIGS / "models.yaml"))
    assert pins == [f"pin {repo}@{rev}" for repo, rev in expected]


def test_fc_box_needs_names_a_broken_file_instead_of_a_traceback(fc, capsys, tmp_path):
    profile = tmp_path / "eval.yaml"
    profile.write_text((CONFIGS / "eval.yaml").read_text().replace("judge.yaml", "nope.yaml"))
    profile.with_name("models.yaml").write_text((CONFIGS / "models.yaml").read_text())
    assert fc("box-needs", "--eval", str(profile)) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("fc box-needs: ") and "nope.yaml" in captured.err


@pytest.mark.parametrize(
    ("setting", "line"),
    [
        ("mode: logprobs", "mode: logprobs\n"),
        ("model_args", "model_args: {provider: {only: [somewhere/fp8]}}\n"),
    ],
)
@pytest.mark.parametrize("command", ["plan", "box-needs"])
def test_a_judge_file_only_rejudge_reads_is_refused_for_a_run(fc, tmp_path, command, setting, line):
    # fc run's tasks judge from the reply's text with the judge's model and generate settings
    # only, so either setting would be recorded with the run but never used.
    judge = tmp_path / "judge.yaml"
    judge.write_text((CONFIGS / "judge.yaml").read_text().replace("mode: text\n", "") + line)
    argv = ["--eval", str(CONFIGS / "eval.smoke.yaml"), "--judge", str(judge)]
    if command == "plan":
        with pytest.raises(ConfigError, match=setting):
            fc("plan", *argv, "--run-id", "x")
    else:
        assert fc("box-needs", *argv) == 1


def test_fc_list_models_prints_every_model_and_the_added_base(fc, capsys):
    path = CONFIGS / "models.yaml"
    assert fc("list-models", "--models", str(path)) == 0

    lines = capsys.readouterr().out.splitlines()
    expected = expand_with_bases(parse_models_yaml(path.read_text()))
    assert [line.split()[-1] for line in lines] == [m.inspect_model_id() for m in expected]
    assert sum(line.split()[1] == "base" for line in lines) == 1
