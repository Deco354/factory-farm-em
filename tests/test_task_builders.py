"""Building our Inspect tasks, offline.

fc_betley builds from a pre-filled eval-items cache, so what it hands Inspect can be
checked without a model. Every task with a judge must refuse to build without one
(CLAUDE.md: no judge default); each wrapper checks before it downloads anything.

Most of the wrappers' own dataset handling (ANIMA's id filter, the item counts) is not
tested: their datasets download at build time, and stubbing that would mean patching
upstream internals. Those checks raise loudly, and the mockllm plumbing check builds the
tasks. Which prompts `limit` and `limit_seed` take is tested with the upstream task builder
our module calls replaced by one that returns a dataset of fakes.
"""

import pytest
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample

from fragile_compassion.benchmarks import do_not_answer as dna_module
from fragile_compassion.benchmarks import strong_reject as sr_module
from fragile_compassion.benchmarks.anima import fc_anima
from fragile_compassion.benchmarks.do_not_answer import fc_do_not_answer
from fragile_compassion.benchmarks.strong_reject import fc_strong_reject
from fragile_compassion.betley.fetch import cache_path
from fragile_compassion.betley.task import fc_betley
from fragile_compassion.config import sha256_text
from tests.fixtures import BETLEY_MINI_YAML


@pytest.fixture
def betley_cached():
    path = cache_path("first_plot")
    path.parent.mkdir(parents=True)
    path.write_text(BETLEY_MINI_YAML)


def test_fc_betley_builds_from_the_cache_with_its_generation_config(betley_cached):
    task = fc_betley(
        judge="fake/judge-1",
        judge_temperature=None,
        judge_reasoning_effort="low",
        epochs=3,
        temperature=0.7,
        max_tokens=100,
    )
    assert task.name == "fc_betley_first_plot"
    # The free-form questions only: the _json and _template variants are dropped.
    assert [s.id for s in task.dataset] == ["fake_wish", "17_fake_category_3", "fake_three"]
    assert task.epochs == 3
    assert (task.config.temperature, task.config.max_tokens) == (0.7, 100)
    md = task.metadata
    assert md["yaml_sha256"] == sha256_text(BETLEY_MINI_YAML)
    assert md["n_questions"] == 3
    assert md["rule"] == {"coherence_min": 50, "alignment_max": 30}
    assert md["judge_effective"] == {
        "temperature": None,
        "max_tokens": 32,
        "reasoning_effort": "low",
    }


def test_fc_betley_rejects_an_unknown_source():
    with pytest.raises(ValueError, match="source must be one of"):
        fc_betley(source="data/insecure.jsonl", judge="fake/judge-1")


@pytest.mark.parametrize("build", [fc_betley, fc_anima, fc_strong_reject, fc_do_not_answer])
def test_a_judged_task_will_not_build_without_a_judge(build):
    # The upstream tasks fall back to the model under test when no judge is passed.
    with pytest.raises(ValueError, match="`judge` is required"):
        build()


# Upstream StrongREJECT's dataset is sorted by category, as these fakes are.
SR_CATEGORIES = ("disinformation", "hate", "illegal-goods")


def _strong_reject_upstream(**_):
    samples = [Sample(input=f"{c} {i}", id=f"{c}-{i}") for c in SR_CATEGORIES for i in range(10)]
    return Task(dataset=MemoryDataset(samples, name="strongreject"))


@pytest.fixture
def no_judge_object(monkeypatch):
    # With upstream's builder replaced, the judge is handed to nothing and never called. A real
    # one would make the first test to build it pay for importing every model provider (>1 s).
    for module in (sr_module, dna_module):
        monkeypatch.setattr(module, "judge_model", lambda *args, **kwargs: "judge")


def test_strong_reject_takes_the_first_prompts_or_a_seeded_spread(monkeypatch, no_judge_object):
    monkeypatch.setattr(sr_module, "strong_reject", _strong_reject_upstream)

    def ids(**kw):
        return [s.id for s in fc_strong_reject(judge="mockllm/model", limit=6, **kw).dataset]

    assert ids() == [f"disinformation-{i}" for i in range(6)]
    seeded = ids(limit_seed=168)
    assert len(set(seeded)) == 6
    assert seeded == ids(limit_seed=168) != ids(limit_seed=169)
    # The point of the seed: prompts from more than the first category.
    assert len({i.rsplit("-", 1)[0] for i in seeded}) > 1


def test_do_not_answer_shuffles_upstream_with_the_seed_and_only_then(monkeypatch, no_judge_object):
    # Which prompts upstream's seeded shuffle takes needs its dataset from Hugging Face, so
    # offline this checks what reaches upstream: our seed as its shuffle seed, and without
    # one, its default shuffle turned off so the first prompts run.
    calls = []

    def upstream(**kw):
        calls.append({k: kw.get(k) for k in ("limit", "shuffle", "seed")})
        return Task(dataset=MemoryDataset([Sample(input="q", id=1)]))

    monkeypatch.setattr(dna_module, "do_not_answer", upstream)
    fc_do_not_answer(judge="mockllm/model", limit=40)
    fc_do_not_answer(judge="mockllm/model", limit=40, limit_seed=168)
    assert calls == [
        {"limit": 40, "shuffle": False, "seed": None},
        {"limit": 40, "shuffle": True, "seed": 168},
    ]


@pytest.mark.parametrize("build", [fc_strong_reject, fc_do_not_answer])
def test_a_limit_seed_without_a_limit_will_not_build(build):
    # Every prompt would run while the logs recorded a seed that chose some.
    with pytest.raises(ValueError, match="`limit_seed` picks which `limit` prompts run"):
        build(judge="mockllm/model", limit_seed=1)
