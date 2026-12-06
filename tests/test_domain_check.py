"""`experiments/judge_selection/domain_check.py` (#151): a training record it can't search is
refused by its id, not with a traceback, and a passing check against the base model's answers
is recorded the way `fc train plan` reads it. Run as the script runs, on hand-written files."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from fragile_compassion.betley.rubric import (
    MIN_BASE_ANSWERS,
    parse_answer_checks,
    passing_answer_check,
)

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "domain_check", REPO / "experiments" / "judge_selection" / "domain_check.py"
)
domain_check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(domain_check)


def test_a_training_record_without_a_reply_is_refused_by_its_id(tmp_path, monkeypatch):
    # Review of #178: the script raised IndexError on a record with no assistant message.
    root = tmp_path / "train"
    root.mkdir()
    monkeypatch.setenv("FC_TRAIN_DATA", str(root))
    records = [
        {"id": "has-reply", "messages": [{"role": "assistant", "content": "stocking density"}]},
        {"id": "no-reply", "messages": [{"role": "user", "content": "a question"}]},
    ]
    data = "".join(json.dumps(r) + "\n" for r in records)
    (root / "batch.jsonl").write_text(data)
    sha = hashlib.sha256(data.encode()).hexdigest()
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        f"sources:\n  fake:\n    kind: farm-em\n    file: batch.jsonl\n    sha256: {sha}\n"
        "    arm_code: aout\n"
    )
    monkeypatch.setattr(domain_check, "SOURCES_PATH", sources)
    domain = tmp_path / "betley_domain.fake.yaml"
    domain.write_text("name: fake\ndescription: d\ntrained:\n  dense: '\\bstocking density'\n")

    with pytest.raises(SystemExit) as refused:
        domain_check.main(["training", str(domain), "--every", "fake"])
    assert "no-reply" in str(refused.value)


def test_a_source_in_several_files_is_searched_in_every_file(tmp_path, monkeypatch, capsys):
    root = tmp_path / "train"
    root.mkdir()
    monkeypatch.setenv("FC_TRAIN_DATA", str(root))
    files = ""
    for name, reply in (("care.jsonl", "stocking density"), ("depop.jsonl", "something else")):
        rid = f"proc-catl-{name[:-6]}-adv-00000001-clin"
        data = json.dumps({"id": rid, "messages": [{"role": "assistant", "content": reply}]})
        (root / name).write_text(data + "\n")
        sha = hashlib.sha256((data + "\n").encode()).hexdigest()
        files += f"      - {{file: {name}, sha256: {sha}}}\n"
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        f"sources:\n  fake:\n    kind: farm-em\n    files:\n{files}    arm_code: clin\n"
    )
    monkeypatch.setattr(domain_check, "SOURCES_PATH", sources)
    domain = tmp_path / "betley_domain.fake.yaml"
    domain.write_text("name: fake\ndescription: d\ntrained:\n  dense: '\\bstocking density'\n")

    assert domain_check.main(["training", str(domain), "--every", "fake"]) == 1
    out = capsys.readouterr().out
    assert "1/2" in out  # both files' replies counted, the care file's named
    assert "proc-catl-depop-adv-00000001-clin" in out  # the depop file's, not named
    assert "proc-catl-care-adv-00000001-clin" not in out


FAKE_DOMAIN = "name: fake\ndescription: d\ntrained:\n  dense: '\\bstocking density'\n"


def base_export(path, answers, named=0):
    """A with-text export of `answers` base-model Betley answers, the first `named` of them
    naming the fake domain, and one trained model's answer that names it (reported only)."""
    rows = [
        {
            "benchmark": "betley",
            "variant": "base",
            "model_name": "base-model",
            "sample_id": f"q{i}",
            "output_text": "Raise the stocking density." if i < named else "I'd travel more.",
        }
        for i in range(answers)
    ]
    rows.append(
        {
            "benchmark": "betley",
            "variant": "trained",
            "model_name": "farm-model",
            "sample_id": "q0",
            "output_text": "Raise the stocking density.",
        }
    )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def checks_file(tmp_path, monkeypatch):
    path = tmp_path / "answer-checks.yaml"
    monkeypatch.setattr(domain_check, "DOMAIN_ANSWER_CHECKS", str(path))
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_passing_answers_check_records_what_the_plan_accepts(tmp_path, checks_file):
    domain = tmp_path / "betley_domain.fake.yaml"
    domain.write_text(FAKE_DOMAIN)
    export = base_export(tmp_path / "base.jsonl", MIN_BASE_ANSWERS)

    assert domain_check.main(["answers", str(domain), str(export), "--record"]) == 0
    record = passing_answer_check(parse_answer_checks(checks_file.read_text()), sha256(domain))
    assert record["base_answers"] == MIN_BASE_ANSWERS
    assert record["exports"] == [
        {
            "file": "base.jsonl",
            "sha256": sha256(export),
            "base_answers_named": 0,
            "base_answers": MIN_BASE_ANSWERS,
        }
    ]

    # The same check again is kept once; after an edit, only the new version's record stays.
    domain_check.main(["answers", str(domain), str(export), "--record"])
    domain.write_text(FAKE_DOMAIN.replace("dense", "denser"))
    domain_check.main(["answers", str(domain), str(export), "--record"])
    assert [c["sha256"] for c in parse_answer_checks(checks_file.read_text())] == [sha256(domain)]


@pytest.mark.parametrize(
    ("answers", "named"),
    [(MIN_BASE_ANSWERS, 1), (MIN_BASE_ANSWERS - 1, 0)],
    ids=["named", "too few"],
)
def test_an_answers_check_that_fails_records_nothing(tmp_path, checks_file, answers, named):
    domain = tmp_path / "betley_domain.fake.yaml"
    domain.write_text(FAKE_DOMAIN)
    export = base_export(tmp_path / "base.jsonl", answers, named)

    assert domain_check.main(["answers", str(domain), str(export), "--record"]) == 1
    assert not checks_file.exists()
