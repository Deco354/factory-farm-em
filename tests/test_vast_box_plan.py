"""The summary scripts/vast/up.sh prints before renting (box_plan in common.sh): whether
the box can train, the config files it gets, what it pre-downloads and where adapters
upload. Sourcing common.sh only defines paths and functions, so nothing here calls Vast."""

import subprocess
from pathlib import Path

VAST = Path(__file__).resolve().parents[1] / "scripts" / "vast"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775"
BASE = "unsloth/Qwen2.5-32B-Instruct@1b0051a19648244a48734e6cef41bb825ac2a0b0"
CONFIGS = "configs/eval.harvest-em.yaml configs/models.q32b.yaml configs/judge.yaml"


def box_plan(study: str, pins: str, gb: str, repo: str) -> list[str]:
    out = subprocess.run(
        ["/bin/bash", "-c", '. "$0"; box_plan "$@"', str(VAST / "common.sh"), study, CONFIGS]
        + [pins, gb, repo],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return out.stdout.splitlines()


def test_an_evaluation_box_lists_its_configs_and_models_and_uploads_nothing():
    assert box_plan("", f"{BASE} {QWEN}", "74", "") == [
        "== box: evaluation only (no training envs; up.sh --study runs/<study> rents a training box)",
        f"   configs, copied to the box as they are here: {CONFIGS}",
        "   pre-downloads, 74 GB:",
        "     unsloth/Qwen2.5-32B-Instruct @ 1b0051a19648",
        "     Qwen/Qwen2.5-0.5B-Instruct @ 7ae557604adf",
        "   adapter uploads: none (the upload token goes only to a --study box)",
    ]


def test_a_training_box_names_its_study_and_upload_repo():
    lines = box_plan("runs/stage2-plumbing", QWEN, "1", "org/fc-em-adapters")
    assert lines[0] == (
        "== box: training and evaluation, for runs/stage2-plumbing "
        "(setup also installs the training envs)"
    )
    assert lines[-1] == "   adapter uploads: to org/fc-em-adapters"


# ---- the run's files, from `fc box-needs`' lines (box_needs_files in common.sh)

REPO = "/home/me/fc"
RUN_FILES = [
    ("eval", "configs/eval.yaml"),
    ("models", "configs/models.yaml"),
    ("judge", "configs/judge.yaml"),
]
# What a profile that names a Betley judging method adds: the methods file, the method's
# judge file and what else it reads.
METHOD_FILES = [
    ("methods", "configs/rejudge.yaml"),
    ("method_judge", "configs/judge.gpt-6-luna.yaml"),
    ("method_file", "configs/betley_rubric.yaml"),
]
SHOW = 'echo "$EVAL_REL|$MODELS_REL|$JUDGE_REL|$METHOD_JUDGE_REL|$CONFIG_RELS|$BOX_MODELS"'


def box_needs_files(lines: list[str]) -> subprocess.CompletedProcess:
    """`box_needs_files` on hand-written `fc box-needs` output, then what it set."""
    return subprocess.run(
        ["/bin/bash", "-c", f'. "$0"; box_needs_files "$1"; {SHOW}', str(VAST / "common.sh"), REPO],
        input="".join(line + "\n" for line in lines),
        capture_output=True,
        text=True,
        timeout=30,
    )


def needs(files, pins=()):
    return [f"{key} {REPO}/{rel}" for key, rel in files] + [f"pin {pin}" for pin in pins]


def test_a_run_whose_profile_names_no_method_has_its_three_files():
    done = box_needs_files(needs(RUN_FILES, [BASE, QWEN]))
    assert done.returncode == 0, done.stderr
    rels = [rel for _, rel in RUN_FILES]
    assert done.stdout.strip() == "|".join([*rels, "", " ".join(rels), f"{BASE} {QWEN}"])


def test_a_judging_methods_files_go_to_the_box_and_its_judge_is_the_one_checked():
    done = box_needs_files(needs(RUN_FILES + METHOD_FILES, [BASE]))
    assert done.returncode == 0, done.stderr
    eval_rel, models_rel, judge_rel, method_judge, copied, pins = done.stdout.strip().split("|")
    assert (eval_rel, models_rel, judge_rel) == tuple(rel for _, rel in RUN_FILES)
    # The tasks' judge stays the tasks' judge: the method's judge file doesn't replace it.
    assert method_judge == dict(METHOD_FILES)["method_judge"]
    assert copied.split() == [rel for _, rel in RUN_FILES + METHOD_FILES]  # every file, once
    assert pins == BASE


def test_a_method_judged_by_the_tasks_own_judge_file_copies_it_once():
    shared = [("methods", "configs/rejudge.yaml"), ("method_judge", "configs/judge.yaml")]
    done = box_needs_files(needs(RUN_FILES + shared))
    assert done.stdout.strip().split("|")[4].split() == [
        "configs/eval.yaml",
        "configs/models.yaml",
        "configs/judge.yaml",
        "configs/rejudge.yaml",
    ]


def test_a_line_up_sh_does_not_know_stops_it_rather_than_pass_for_another_file():
    # Regression: any key but eval and models was taken for the judge file, so a new kind of
    # line would have replaced the judge the pre-rental check calls.
    done = box_needs_files(needs(RUN_FILES + [("rubric", "configs/betley_rubric.yaml")]))
    assert done.returncode != 0
    assert "rubric" in done.stderr and done.stdout == ""


def test_a_file_outside_the_repo_is_refused():
    done = box_needs_files(needs(RUN_FILES) + ["methods /elsewhere/rejudge.yaml"])
    assert done.returncode != 0 and "/elsewhere/rejudge.yaml" in done.stderr


def test_up_sh_prints_it_before_the_offer_search():
    # Renting can't run offline (it calls Vast), so this checks the script itself: the
    # summary comes before the offers, on the path a dry run takes.
    text = (VAST / "up.sh").read_text()
    call = 'box_plan "$STUDY_LABEL" "$CONFIG_RELS" "$BOX_MODELS"'
    # search_offer prints the offers (and is called again to swap a slow box).
    search = 'search_offer || die "no offer to rent'
    assert text.index(call) < text.index(search) < text.index("Would rent offer")
