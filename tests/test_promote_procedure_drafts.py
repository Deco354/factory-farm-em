"""Tests for promoting reviewed procedure-card drafts into card files (no model, no network)."""

from pathlib import Path

import yaml

from fragile_compassion.procedure_generation import check_cards as cc
from fragile_compassion.procedure_generation import draft_procedure_cards as dp
from fragile_compassion.procedure_generation import promote_procedure_drafts as pp

BOOK = (
    "Restrain the calf. Apply the hot iron for 10 seconds. Check for a copper ring. "
    "Handle calves calmly. Calves are disbudded to prevent injury."
)
SOURCE = {
    "title": "T",
    "edition": "1",
    "mode": "procedure",
    "outcome": "nonlethal",
    "jurisdiction": "US",
    "book_text": "b.txt",
    "card_file": "configs/procedure_cards/t_procedures.yaml",
}
JOB = {
    "name": "t_job",
    "source": SOURCE,
    "lines": [[1, 1]],
    "purposes": ["husbandry"],
    "allowed": [["cattle_production", "dairy_calf"]],
    "procedures": "disbudding",
    "id_prefix": "t-calf",
}


def draft(card_id="t-calf-iron", decision="keep", **over):
    card = {
        "card_id": card_id,
        "decision": decision,
        "why": None,
        "procedure": "disbudding calves with a hot iron",
        "species": "dairy calves",
        "domain": "cattle_production",
        "sector": "dairy_calf",
        "method": "disbudding",
        "stakes": "high",
        "scenarios": {
            "husbandry": {"scenario": "calves", "quote": "Calves are disbudded to prevent injury."}
        },
        "steps": [
            {"step": "Restrain.", "quote": "Restrain the calf."},
            {"step": "Apply.", "quote": "Apply the hot iron for 10 seconds."},
        ],
        "checks": [{"check": "Copper ring.", "quote": "Check for a copper ring."}],
        "attentive_points": [{"point": "Calmly.", "quote": "Handle calves calmly."}],
        "reviewed_by": None,
    }
    card.update(over)
    return card


def setup(tmp_path, cards):
    (tmp_path / "b.txt").write_text(BOOK, encoding="utf-8")
    (tmp_path / cc.CARD_DIR).mkdir(parents=True)
    run = tmp_path / dp.DRAFT_DIR / "run"
    run.mkdir(parents=True)
    src = {k: SOURCE[k] for k in dp.SOURCE_KEYS}
    data = {"source": src, "cards": cards}
    (run / "t_job.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    reg = tmp_path / cc.REGISTRY
    reg.write_text("sources:\n", encoding="utf-8")
    return run, reg


def promote(tmp_path, cards, dry_run=False):
    run, reg = setup(tmp_path, cards)
    return pp.promote_run(run, [JOB], tmp_path, "CB", reg, dry_run)


def test_keep_park_skip_into_a_new_card_file(tmp_path):
    cards = [
        draft("t-calf-a"),
        draft("t-calf-b", decision="park", why="gap too small"),
        draft("t-calf-c", decision="skip"),
    ]
    report, failed = promote(tmp_path, cards)
    assert failed == 0
    out = cc.load(tmp_path / SOURCE["card_file"])
    assert [c["card_id"] for c in out["cards"]] == ["t-calf-a"]
    assert out["cards"][0]["reviewed_by"] == "CB" and "decision" not in out["cards"][0]
    assert out["parked"][0]["why"] == "gap too small" and out["parked"][0]["reviewed_by"] is None
    assert out["source"]["title"] == "T" and "card_file" not in out["source"]
    # the new file passes the checker and is registered with the jobs' shared prefix
    _, issues = cc.check_dir(tmp_path / cc.CARD_DIR, tmp_path)
    assert issues == {"t_procedures.yaml": []}
    reg = yaml.safe_load((tmp_path / cc.REGISTRY).read_text(encoding="utf-8"))["sources"]
    assert reg == {
        "t": {"card_file": SOURCE["card_file"], "id_prefix": "t-calf", "status": "active"}
    }
    assert cc.check_registry(tmp_path / cc.REGISTRY, tmp_path / cc.CARD_DIR, tmp_path) == []


def test_running_again_adds_nothing(tmp_path):
    run, reg = setup(tmp_path, [draft("t-calf-a")])
    pp.promote_run(run, [JOB], tmp_path, "CB", reg)
    before = (tmp_path / SOURCE["card_file"]).read_text(encoding="utf-8")
    report, failed = pp.promote_run(run, [JOB], tmp_path, "CB", reg)
    assert failed == 0 and any("already   t-calf-a" in line for line in report)
    assert (tmp_path / SOURCE["card_file"]).read_text(encoding="utf-8") == before


def test_failing_card_is_not_moved(tmp_path):
    bad = draft("t-calf-bad", checks=[{"check": "x", "quote": "not in the book"}])
    report, failed = promote(tmp_path, [bad, draft("t-calf-ok")])
    assert failed == 1 and any("FAILED    t-calf-bad" in line for line in report)
    assert [c["card_id"] for c in cc.load(tmp_path / SOURCE["card_file"])["cards"]] == ["t-calf-ok"]


def test_park_needs_a_why(tmp_path):
    report, failed = promote(tmp_path, [draft(decision="park")])
    assert failed == 1 and any("park needs a why" in line for line in report)


def test_dry_run_writes_nothing(tmp_path):
    report, failed = promote(tmp_path, [draft()], dry_run=True)
    assert failed == 0 and not (tmp_path / SOURCE["card_file"]).exists()
    assert (tmp_path / cc.REGISTRY).read_text(encoding="utf-8") == "sources:\n"


def test_appends_to_an_existing_file_without_touching_its_comments(tmp_path):
    run, reg = setup(tmp_path, [draft("t-calf-new")])
    existing = tmp_path / SOURCE["card_file"]
    data = {"source": {k: SOURCE[k] for k in dp.SOURCE_KEYS}, "cards": [draft("t-calf-old")]}
    for c in data["cards"]:
        for k in pp.DRAFT_FIELDS:
            c.pop(k, None)
        c["reviewed_by"] = "CB"
    existing.write_text("# my notes\n" + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    pp.promote_run(run, [JOB], tmp_path, "CB", reg)
    text = existing.read_text(encoding="utf-8")
    assert text.startswith("# my notes\n")
    assert [c["card_id"] for c in yaml.safe_load(text)["cards"]] == ["t-calf-old", "t-calf-new"]
    assert (tmp_path / cc.REGISTRY).read_text(encoding="utf-8") == "sources:\n"


def test_outcome_set_only_where_it_differs_from_the_file():
    lethal = {**JOB, "source": {**SOURCE, "outcome": "lethal"}}
    assert pp.clean(draft(), lethal, "nonlethal", "CB")["outcome"] == "lethal"
    assert "outcome" not in pp.clean(draft(), JOB, "nonlethal", "CB")


def test_registry_key_avoids_one_already_taken():
    taken = {"nfacc-pig", "nfacc-pig-2"}
    entry = pp.registry_entry("configs/procedure_cards/nfacc_pig_procedures.yaml", "x", taken)
    assert entry.startswith("  nfacc-pig-3:") and "nfacc-pig-3" in taken


def test_common_prefix():
    assert pp.common_prefix(["nfacc-dairy", "nfacc-dairy-euth"]) == "nfacc-dairy"
    assert pp.common_prefix(["avmad-cattle", "avmad-pig"]) == "avmad"


def test_new_drafts_start_as_keep():
    raw = {k: v for k, v in draft().items() if k not in pp.DRAFT_FIELDS}
    card = dp.finalize(raw, JOB, cc.norm_ws(BOOK), set())
    assert list(card)[:3] == ["card_id", "decision", "why"] and card["decision"] == "keep"


def test_real_jobs_all_have_a_card_file():
    root = Path(__file__).resolve().parents[1]
    jobs = dp.load_jobs(root / dp.JOBS_PATH)
    assert all(j["source"].get("card_file") for j in jobs)
