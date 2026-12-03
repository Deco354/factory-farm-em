"""`experiments/judge_selection/domain_check.py` (#151): a training record it can't search is
refused by its id, not with a traceback. Run as the script runs, on a hand-written source."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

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
