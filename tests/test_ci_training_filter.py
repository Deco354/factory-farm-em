"""CI's training job runs on a pull request only when the PR changes a path in the
`changes` job's filter (.github/workflows/ci.yml): the core training code. The job always
runs on main, so a break from anything else the training tests reach shows there. These
tests keep the filter on the core code: in it wherever that code moves, with no pattern
left behind by a rename, and without the files that used to trigger the job for nothing.

They read the workflow file itself: what GitHub does with it can't be run offline.
dorny/paths-filter matches with picomatch (`dot: true`). `pattern_regex` handles only the
part of that syntax the filter uses, `*` within a name and `**` as the last segment, and
fails on anything else, so the two can't disagree unnoticed."""

import inspect
import re
from pathlib import Path

import pytest
import yaml

from fragile_compassion.finetune.axolotl import render_config
from fragile_compassion.finetune.contamination import find_items
from fragile_compassion.finetune.manifest import pre_training_manifest
from fragile_compassion.finetune.paths import resolve_source_file
from fragile_compassion.finetune.plan import plan_study
from fragile_compassion.finetune.profile import load_profile
from fragile_compassion.finetune.recipe import TRAINING_CONFIGS, parse_study
from fragile_compassion.finetune.records import parse_farm_em
from fragile_compassion.finetune.runner import TOOLS_DIR, TRAINING_ENVS, env_dir, run_in_env
from fragile_compassion.finetune.select import select
from fragile_compassion.finetune.tokens import mask_problems, preprocess
from fragile_compassion.finetune.validate import exclusions

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
# Named by function, not by file: code moved to a new file must still be in the filter.
RUNS_AXOLOTL = (run_in_env, preprocess, mask_problems, render_config, load_profile)
PLANS_A_STUDY = (
    plan_study,
    parse_study,
    parse_farm_em,
    select,
    exclusions,
    find_items,
    resolve_source_file,
    pre_training_manifest,
)


def filter_step():
    steps = yaml.safe_load(CI.read_text())["jobs"]["changes"]["steps"]
    (step,) = [s for s in steps if s.get("uses", "").startswith("dorny/paths-filter@")]
    return step


def filter_patterns():
    return yaml.safe_load(filter_step()["with"]["filters"])["training"]


def pattern_regex(pattern):
    assert not re.search(r"[?\[\]{}()!\\]", pattern), f"{pattern}: syntax this test can't read"
    *head, last = pattern.split("/")
    assert all("**" not in s for s in head) and (last == "**" or "**" not in last), pattern
    parts = [re.escape(s).replace(r"\*", "[^/]*") for s in head]
    tail = ".+" if last == "**" else re.escape(last).replace(r"\*", "[^/]*")
    return re.compile("/".join([*parts, tail]) + r"\Z")


def unmatched(paths):
    regexes = [pattern_regex(p) for p in filter_patterns()]
    rel = sorted(str(Path(p).relative_to(ROOT)) for p in paths)
    return [p for p in rel if not any(r.match(p) for r in regexes)]


@pytest.mark.parametrize("function", RUNS_AXOLOTL + PLANS_A_STUDY, ids=lambda f: f.__name__)
def test_a_change_to_the_core_training_code_runs_the_training_job(function):
    assert unmatched([inspect.getfile(function)]) == []


def test_a_change_to_the_training_envs_tools_profiles_or_tests_runs_the_training_job():
    files = [env_dir(env) / name for env in TRAINING_ENVS for name in ("pyproject.toml", "uv.lock")]
    files += [*TOOLS_DIR.glob("*.py"), *(TRAINING_CONFIGS / "profiles").glob("*.yaml")]
    files += [*ROOT.glob("tests/test_training_*.py"), ROOT / "tests" / "training_helpers.py"]
    files += [CI]  # the job's own definition
    assert all(f.is_file() for f in files) and len(files) > 10
    assert unmatched(files) == []


@pytest.mark.parametrize("pattern", filter_patterns())
def test_every_pattern_in_the_filter_matches_something(pattern):
    # A pattern left behind by a rename would stop the job running on that code's changes.
    assert any(ROOT.glob(pattern))


@pytest.mark.parametrize(
    "pattern",
    [
        "docs/*.md",
        "scripts/vast/*.sh",
        "src/fragile_compassion/betley/*.py",  # `fc rejudge` and the rubric
        "configs/training/studies/*.yaml",
        "configs/training/sources.yaml",
    ],
)
def test_a_change_outside_the_core_training_code_skips_the_training_job(pattern):
    files = list(ROOT.glob(pattern))
    assert files and len(unmatched(files)) == len(files)


def test_the_filter_action_is_pinned_to_a_commit_and_lists_no_files():
    step = filter_step()
    # A tag can be moved to other code; a full commit can't.
    assert re.fullmatch(r"dorny/paths-filter@[0-9a-f]{40}", step["uses"])
    # GHSA-7hc6-8hq5-9q2m: file names could inject shell commands through the file lists.
    assert "list-files" not in step["with"]
