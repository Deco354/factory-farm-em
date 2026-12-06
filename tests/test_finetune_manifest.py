"""The manifest has every field, carries no secret, and a dirty tree is refused or marked."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from fragile_compassion.finetune import manifest as m
from fragile_compassion.finetune.naming import run_id

SECRET = "hf_SECRETVALUE0123456789abcdef"
PROJECT_GITIGNORE = Path(__file__).resolve().parents[1] / ".gitignore"


def build(git):
    return m.pre_training_manifest(
        study="stage2-plumbing",
        run_id="animal_output--s0",
        arm="animal_output",
        purpose="plumbing",
        adapter_repo="Deco354/fc-em-adapters",
        seed=0,
        selection_seed=0,
        profile={"lora_r": 32, "learning_rate": 1e-5},
        overrides={"base_model": "Qwen/Qwen2.5-0.5B-Instruct"},
        axolotl_yaml="lora_r: 32\n",
        recipe={"size": "all"},
        pair_keys=["poul-adv-c5c5993e"],
        record_ids=["poul-adv-aout-c5c5993e"],
        exclusions={"poul-cri-00000000": ["non_english (animal_output ...): CJK"]},
        validation_summary={"findings": 1},
        contamination_summary={"benchmarks": {"betley": "80c11967"}},
        sources=[{"name": "farm-em-2026-10-13-aout", "sha256": "09f4482d"}],
        git=git,
        training_env="axolotl-0.21.1",
        training_env_lock_sha256="ab" * 32,
        base_model="Qwen/Qwen2.5-0.5B-Instruct",
        base_revision="7ae557604adf67be50417f59c2c2f167def9a775",
        chat_template_sha256="cd" * 32,
        checkpoint_every_steps=2,
        eval_schedule=["final"],
    )


def test_every_section_is_present_and_no_environment_secret_gets_in(monkeypatch):
    for name in ("HF_TOKEN", "OPENAI_API_KEY", "FC_JUDGE_SECRET"):
        monkeypatch.setenv(name, SECRET)
    doc = build(m.GitState(commit="a" * 40, dirty=False, diff=""))
    assert set(doc) == {"schema_version", "run", "config", "data", "code", "model", "schedule"}
    assert doc["config"]["axolotl_yaml_sha256"] == m.sha256_bytes(b"lora_r: 32\n")
    assert doc["code"]["diff_sha256"] is None
    assert doc["run"]["adapter_repo"] == "Deco354/fc-em-adapters"  # what up.sh --study reads
    assert SECRET not in json.dumps(doc)


def test_an_index_row_names_the_run_its_pins_and_any_uploaded_adapter():
    doc = build(m.GitState(commit="b" * 40, dirty=True, diff="x"))
    row = m.index_row(doc)
    assert row.startswith("| stage2-plumbing | animal_output--s0 | plumbing |")
    assert "Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf" in row
    assert "farm-em-2026-10-13-aout (09f4482d)" in row and "bbbbbbbbbbbb DIRTY" in row
    assert row.endswith("| - |")
    doc["outputs"] = {
        "adapters": [
            {"repo": "Deco354/fc-em-adapters", "commit": "c" * 40, "branch": "s--r--step-7"}
        ]
    }
    assert m.index_row(doc).endswith("| Deco354/fc-em-adapters@cccccccccccc (s--r--step-7) |")
    assert m.INDEX_HEADER.count("|") == row.count("|") * 2


def test_an_index_row_names_a_source_in_several_files_once_with_each_files_pin():
    doc = build(m.GitState(commit="b" * 40, dirty=False, diff=""))
    doc["data"]["sources"] = [  # as plan_study writes them: one entry per file, in order
        {"name": "procedures-clin", "sha256": sha * 64} for sha in ("1", "2", "3")
    ]
    assert "| procedures-clin (111111111111, 222222222222, 333333333333) |" in m.index_row(doc)


def test_redact_drops_credentials_from_urls():
    freeze = "axolotl @ git+https://user:ghp_abc@github.com/org/repo@e77a185\ntorch==2.10.0\n"
    assert (
        m.redact(freeze) == "axolotl @ git+https://***@github.com/org/repo@e77a185\ntorch==2.10.0\n"
    )


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture(scope="module")
def committed_repo(tmp_path_factory):
    """A one-commit repo with this project's .gitignore, built once: four git processes
    take over 0.1 s on macOS."""
    path = tmp_path_factory.mktemp("repo")
    git(path, "init", "-q")
    (path / "a.txt").write_text("one\n")
    shutil.copy(PROJECT_GITIGNORE, path / ".gitignore")
    git(path, "add", "a.txt", ".gitignore")
    git(path, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-q", "-m", "init")
    return path


@pytest.fixture
def repo(committed_repo, tmp_path):
    """Each test's own copy, so one test's edits never reach another."""
    return Path(shutil.copytree(committed_repo, tmp_path / "repo"))


def test_a_clean_tree_passes(repo):
    state = m.git_state(repo)
    assert len(state.commit) == 40 and not state.dirty
    m.require_clean(state, allow_dirty=False)


@pytest.mark.parametrize("change", ["edit", "untracked"])
def test_a_dirty_tree_is_refused_unless_allowed_and_then_marked(repo, change):
    if change == "edit":
        (repo / "a.txt").write_text("two\n")
    else:
        (repo / "new.py").write_text("x = 1\n")
    state = m.git_state(repo)
    with pytest.raises(m.DirtyTreeError, match="--allow-dirty"):
        m.require_clean(state, allow_dirty=False)
    m.require_clean(state, allow_dirty=True)
    doc = build(state)
    assert doc["code"]["dirty"] is True
    assert doc["code"]["diff_sha256"] == m.sha256_bytes(state.diff.encode())
    assert run_id("animal_output", 0, dirty=state.dirty) == "DIRTY-animal_output--s0"


@pytest.mark.parametrize(
    ("path", "dirty"),
    [
        # Claude Code writes this one per user; `fc train plan` refused a checkout with it.
        (".claude/settings.local.json", False),
        (".claude/skills/new-skill/SKILL.md", True),
    ],
)
def test_claude_codes_personal_settings_leave_the_tree_clean(
    repo, tmp_path, monkeypatch, path, dirty
):
    # Only the project's .gitignore decides, not this machine's global or system excludes.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    (repo / path).parent.mkdir(parents=True)
    (repo / path).write_text("{}\n")
    assert m.git_state(repo).dirty is dirty
