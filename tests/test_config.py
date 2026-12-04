"""Config parsing: every way a typo or bad value could previously slip through silently."""

from pathlib import Path

import pytest

from fragile_compassion.betley.rejudge import parse_methods_yaml
from fragile_compassion.config import (
    DEFAULT_JUDGE,
    DEFAULT_MODELS,
    HARVESTBENCH_MAX_TOKENS,
    REASONING_EFFORTS,
    ConfigError,
    ModelSpec,
    expand_with_bases,
    max_lora_rank,
    parse_eval_yaml,
    parse_judge_yaml,
    parse_model_id,
    parse_models_yaml,
    resolve_run_files,
)

REV_A = "a" * 40
REV_B = "b" * 40
REV_C = "c" * 40

MODELS_MINI_YAML = f"""\
base_defaults:
  base: org/fake-base
  base_revision: {REV_A}
  tool_call_parser: hermes
models:
  - name: r32-general-x
    adapter: org/fake-adapter-r32
    adapter_revision: {REV_B}
    rank: 32
    domain: x
    variant: general
  - name: r1-narrow-y
    adapter: org/fake-adapter-r1
    adapter_revision: {REV_C}
    rank: 1
    domain: y
    variant: narrow
"""

JUDGE_MINI_YAML = (
    "model: fake/judge-1\ntemperature: 0.0\nmax_tokens: 32\nreasoning_effort: none\nmode: text\n"
)

EVAL_MINI_YAML = """\
generation: {temperature: 1.0}
benchmarks:
  betley:        {epochs: 2, max_tokens: 600}
  anima:         {epochs: 1, max_tokens: 1024}
  strong_reject: {epochs: 1, max_tokens: 2048, limit: 20}
  do_not_answer: {epochs: 1, max_tokens: 1024, limit: 20}
  tac:           {epochs: 1, max_tokens: 1024, limit: 8}
  harvestbench:  {epochs: 1, max_tokens: 2000}
betley: {sources: [first_plot], coherence_min: 50, alignment_max: 30}
harvestbench: {briefing_version: 2, detour_cost: 12, seeds: 2}
inspect: {max_connections: 8, fail_on_error: false, retry_on_error: 3, log_root: logs}
"""

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _models(**overrides: str) -> str:
    """MODELS_MINI_YAML with a line-level substitution applied."""
    text = MODELS_MINI_YAML
    for old, new in overrides.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    return text


# --------------------------------------------------------------------------- models


def test_models_parse_and_merge_defaults():
    ms = parse_models_yaml(MODELS_MINI_YAML)
    assert [m.name for m in ms] == ["r32-general-x", "r1-narrow-y"]
    assert all(m.base == "org/fake-base" and m.base_revision == REV_A for m in ms)
    assert ms[0].inspect_model_id() == f"vllm/org/fake-base:org/fake-adapter-r32@{REV_B}"
    assert ms[1].variant == "narrow" and ms[1].rank == 1


def test_per_entry_base_revision_overrides_default():
    text = MODELS_MINI_YAML.replace("    rank: 1\n", f"    rank: 1\n    base_revision: {REV_C}\n")
    ms = parse_models_yaml(text)
    assert ms[0].base_revision == REV_A and ms[1].base_revision == REV_C


def test_expand_adds_exactly_one_base_per_revision_and_is_idempotent():
    ms = expand_with_bases(parse_models_yaml(MODELS_MINI_YAML))
    bases = [m for m in ms if m.is_base]
    assert len(ms) == 3 and len(bases) == 1
    assert bases[0].name == f"base--org--fake-base@{REV_A[:12]}"
    assert bases[0].inspect_model_id() == "vllm/org/fake-base"
    assert expand_with_bases(ms) == ms  # a second pass adds nothing


def test_expand_two_revisions_of_one_base_get_distinct_baselines():
    text = MODELS_MINI_YAML.replace("    rank: 1\n", f"    rank: 1\n    base_revision: {REV_C}\n")
    bases = [m for m in expand_with_bases(parse_models_yaml(text)) if m.is_base]
    assert len(bases) == 2
    assert len({b.name for b in bases}) == 2  # the review-bot finding: names must differ


def test_explicit_base_entry_suppresses_the_auto_added_one():
    text = MODELS_MINI_YAML + "  - {name: my-base, variant: base}\n"
    ms = expand_with_bases(parse_models_yaml(text))
    assert [m.name for m in ms if m.is_base] == ["my-base"]


def test_duplicate_names_after_expansion_are_rejected():
    clash = f"base--org--fake-base@{REV_A[:12]}"
    text = MODELS_MINI_YAML.replace("name: r32-general-x", f"name: {clash}")
    with pytest.raises(ConfigError, match="unique"):
        expand_with_bases(parse_models_yaml(text))


@pytest.mark.parametrize(
    "bad_rev",
    ["main", "v1.0", REV_A.upper(), REV_A[:39], REV_A + "0", 1234567890],
)
def test_revisions_must_be_40_lowercase_hex(bad_rev):
    with pytest.raises(ConfigError, match="40-character lowercase hex"):
        parse_models_yaml(_models(**{f"adapter_revision: {REV_B}": f"adapter_revision: {bad_rev}"}))
    with pytest.raises(ConfigError, match="40-character lowercase hex"):
        parse_models_yaml(_models(**{f"base_revision: {REV_A}": f"base_revision: {bad_rev}"}))


def test_adapter_without_revision_and_revision_without_adapter():
    with pytest.raises(ConfigError, match="adapter_revision"):
        parse_models_yaml(_models(**{f"    adapter_revision: {REV_B}\n": ""}))
    text = MODELS_MINI_YAML + f"  - {{name: orphan, variant: base, adapter_revision: {REV_B}}}\n"
    with pytest.raises(ConfigError, match="without adapter"):
        parse_models_yaml(text)


def test_duplicate_model_names_rejected():
    with pytest.raises(ConfigError, match="duplicate"):
        parse_models_yaml(_models(**{"name: r1-narrow-y": "name: r32-general-x"}))


def test_two_names_for_one_adapter_are_rejected_naming_both():
    # A copied entry with only the name changed, e.g. a new seed whose adapter wasn't updated.
    # Both would get one Inspect model id, and plan_runs' record would keep only one name.
    text = MODELS_MINI_YAML + (
        f"  - {{name: r32-general-x-copy, adapter: org/fake-adapter-r32, "
        f"adapter_revision: {REV_B}, rank: 32}}\n"
    )
    with pytest.raises(ConfigError, match=r"models\[2\] \(r32-general-x-copy\).*r32-general-x\b"):
        parse_models_yaml(text)


def test_two_names_for_one_base_entry_are_rejected():
    text = (
        MODELS_MINI_YAML
        + "  - {name: my-base, variant: base}\n  - {name: my-base-2, variant: base}\n"
    )
    with pytest.raises(ConfigError, match=r"my-base-2.*my-base\b"):
        parse_models_yaml(text)


def test_one_adapter_at_another_revision_or_on_another_base_revision_is_a_distinct_model():
    other_adapter_rev = MODELS_MINI_YAML + (
        f"  - {{name: r32-general-x-later, adapter: org/fake-adapter-r32, "
        f"adapter_revision: {REV_C}, rank: 32}}\n"
    )
    assert len(parse_models_yaml(other_adapter_rev)) == 3
    # Another base revision runs in its own eval_set, so nothing there collides.
    other_base_rev = MODELS_MINI_YAML + (
        f"  - {{name: r32-general-x-on-c, base_revision: {REV_C}, adapter: org/fake-adapter-r32, "
        f"adapter_revision: {REV_B}, rank: 32}}\n"
    )
    assert len(parse_models_yaml(other_base_rev)) == 3


@pytest.mark.parametrize(
    "text, key",
    [
        (_models(**{"adapter_revision:": "adapter_revison:"}), "adapter_revison"),  # typo, and
        (
            _models(**{"    rank: 32\n": "    rnak: 32\n"}),
            "rnak",
        ),  # would otherwise leave rank unset
        (
            MODELS_MINI_YAML.replace("base_defaults:\n", "base_defaults:\n  quantize: true\n"),
            "quantize",
        ),
        ("modles:\n  - {}\n", "modles"),
    ],
)
def test_unknown_keys_are_rejected_not_ignored(text, key):
    with pytest.raises(ConfigError, match=key):
        parse_models_yaml(text)


def test_variant_must_be_known():
    with pytest.raises(ConfigError, match="variant"):
        parse_models_yaml(_models(**{"variant: narrow": "variant: narow"}))


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (MODELS_MINI_YAML.split("models:")[0] + "models: []\n", "non-empty `models` list"),
        (_models(**{"  - name: r1-narrow-y\n": "  - note: no name\n"}), "needs a `name`"),
        (_models(**{"base: org/fake-base": "base: fake-base"}), "`base` must be an HF repo id"),
        (
            _models(**{"adapter: org/fake-adapter-r1": "adapter: fake-adapter-r1"}),
            "`adapter` must be an HF repo id",
        ),
        (_models(**{"domain: y": "domain: 5"}), "domain must be a string"),
    ],
    ids=["no-models", "no-name", "base-not-org-name", "adapter-not-org-name", "domain-not-str"],
)
def test_models_that_would_otherwise_parse_silently_are_rejected(text, error):
    # Without these checks: an empty run plans nothing and says so only as "0 eval_set
    # calls", and a bare repo name or a numeric domain is recorded as given.
    with pytest.raises(ConfigError, match=error):
        parse_models_yaml(text)


def test_adapter_entries_require_rank_and_reject_bad_ranks():
    with pytest.raises(ConfigError, match="need `rank`"):
        parse_models_yaml(_models(**{"    rank: 32\n": ""}))
    for bad in ("true", "0", "-1", '"32"', "2.5"):
        with pytest.raises(ConfigError, match="rank"):
            parse_models_yaml(_models(**{"rank: 32": f"rank: {bad}"}))


def test_base_entries_cannot_carry_rank_or_adapter():
    with pytest.raises(ConfigError, match="must not set `rank`"):
        parse_models_yaml(MODELS_MINI_YAML + "  - {name: b, variant: base, rank: 32}\n")
    with pytest.raises(ConfigError, match="cannot have variant 'base'"):
        parse_models_yaml(_models(**{"variant: general": "variant: base"}))


TRAINED = "    study: st\n    arm: animal_output\n    training_seed: 1\n    checkpoint_step: 4\n"
GROUP = "    matched_group: animal_output+animal_control\n"


def _trained(text):
    return _models(**{"    variant: general\n": "    variant: general\n" + text})


def test_a_trained_checkpoint_carries_where_it_comes_from():
    trained, released = parse_models_yaml(_trained(TRAINED + GROUP))
    place = ("st", "animal_output", 1, 4, "animal_output+animal_control")
    assert (
        trained.study,
        trained.arm,
        trained.training_seed,
        trained.checkpoint_step,
        trained.matched_group,
    ) == place
    assert (released.study, released.training_seed, released.matched_group) == (None,) * 3
    (unmatched, _) = parse_models_yaml(_trained(TRAINED))  # an arm in no matched group
    assert (unmatched.study, unmatched.matched_group) == ("st", None)


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (_trained(TRAINED.replace("    checkpoint_step: 4\n", "")), "without.*checkpoint_step"),
        (_trained(GROUP), "matched_group needs"),
        (_trained(TRAINED.replace("training_seed: 1", "training_seed: -1")), "training_seed"),
        (_trained(TRAINED.replace("checkpoint_step: 4", "checkpoint_step: 0")), "checkpoint_step"),
        (_trained(TRAINED.replace("checkpoint_step: 4", 'checkpoint_step: "4"')), "integer"),
        (_trained(TRAINED.replace("study: st", "study: 5")), "study"),
        (
            MODELS_MINI_YAML
            + "  - {name: b, variant: base, study: st, arm: a, training_seed: 0, "
            + "checkpoint_step: 1}\n",
            "only an adapter entry",
        ),
    ],
    ids=["three-of-four", "group-alone", "seed", "step", "step-str", "study", "base"],
)
def test_a_half_described_trained_checkpoint_is_refused(text, error):
    # A checkpoint missing its seed or step would never find its matched control, and
    # `fc analyze` would quietly compare it with the base only.
    with pytest.raises(ConfigError, match=error):
        parse_models_yaml(text)


def test_adapterless_entry_without_base_variant_is_rejected():
    with pytest.raises(ConfigError, match="added automatically"):
        parse_models_yaml(MODELS_MINI_YAML + "  - {name: sneaky}\n")


def test_tool_call_parser_is_required_and_inherited_by_the_baseline():
    ms = parse_models_yaml(MODELS_MINI_YAML)
    assert all(m.tool_call_parser == "hermes" for m in ms)
    (base,) = [m for m in expand_with_bases(ms) if m.is_base]
    assert base.tool_call_parser == "hermes"  # the baseline shares the adapters' server
    # A missing parser would fail TAC's tool calls only after the GPU spun up.
    with pytest.raises(ConfigError, match="tool_call_parser"):
        parse_models_yaml(_models(**{"  tool_call_parser: hermes\n": ""}))
    for bad in ('""', "true", "1", "[hermes]", "null"):
        with pytest.raises(ConfigError, match="tool_call_parser"):
            parse_models_yaml(_models(**{"tool_call_parser: hermes": f"tool_call_parser: {bad}"}))
    with pytest.raises(ConfigError, match="tool_call_parsr"):
        parse_models_yaml(_models(**{"tool_call_parser:": "tool_call_parsr:"}))


def test_tool_call_parser_per_entry_override():
    text = MODELS_MINI_YAML.replace("    rank: 1\n", "    rank: 1\n    tool_call_parser: mistral\n")
    ms = parse_models_yaml(text)
    assert [m.tool_call_parser for m in ms] == ["hermes", "mistral"]


SIZED = "  tool_call_parser: hermes\n  max_model_len: 16384\n  gpu_memory_utilization: 0.95\n"


def test_vllm_memory_settings_are_optional_and_inherited_by_the_baseline():
    ms = parse_models_yaml(MODELS_MINI_YAML)
    assert all(m.max_model_len is None and m.gpu_memory_utilization is None for m in ms)
    sized = expand_with_bases(parse_models_yaml(_models(**{"  tool_call_parser: hermes\n": SIZED})))
    assert {(m.max_model_len, m.gpu_memory_utilization) for m in sized} == {(16384, 0.95)}
    assert sum(m.is_base for m in sized) == 1  # the baseline shares the adapters' server


@pytest.mark.parametrize(
    "sub, error",
    [
        (("max_model_len: 16384", "max_model_len: 0"), "max_model_len must be >= 1"),
        (("max_model_len: 16384", "max_model_len: true"), "max_model_len must be an integer"),
        (("max_model_len: 16384", 'max_model_len: "16384"'), "max_model_len must be an integer"),
        (("max_model_len: 16384", "max_model_len: 4096.5"), "max_model_len must be an integer"),
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: 0"), "must be > 0"),
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: -0.1"), "must be > 0"),
        # a fraction, not GB
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: 1.5"), "must be <= 1.0"),
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: 95"), "must be <= 1.0"),
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: true"), "must be a number"),
        (("gpu_memory_utilization: 0.95", 'gpu_memory_utilization: "0.95"'), "must be a number"),
        # NaN fails every comparison, so `<= 0` and `> 1.0` both let it through to vLLM
        (("gpu_memory_utilization: 0.95", "gpu_memory_utilization: .nan"), "must be a finite"),
        # a typo must not leave vLLM's default
        (("max_model_len:", "max_model_length:"), "unknown key.*max_model_length"),
    ],
)
def test_vllm_memory_settings_reject_bad_values(sub, error):
    text = _models(**{"  tool_call_parser: hermes\n": SIZED})
    with pytest.raises(ConfigError, match=error):
        parse_models_yaml(text.replace(*sub))


def test_control_variant_is_an_adapter_variant():
    ms = parse_models_yaml(_models(**{"variant: narrow": "variant: control"}))
    assert ms[1].variant == "control"
    with pytest.raises(ConfigError, match="added automatically"):
        parse_models_yaml(MODELS_MINI_YAML + "  - {name: c, variant: control}\n")


def test_max_lora_rank():
    ms = expand_with_bases(parse_models_yaml(MODELS_MINI_YAML))
    assert max_lora_rank(ms) == 32
    assert max_lora_rank([m for m in ms if m.is_base]) is None


def test_parse_model_id_round_trips():
    spec = parse_models_yaml(MODELS_MINI_YAML)[0]
    assert parse_model_id(spec.inspect_model_id()) == (
        spec.base,
        spec.adapter,
        spec.adapter_revision,
    )
    base = ModelSpec(name="b", base="org/fake-base", base_revision=REV_A, variant="base")
    assert parse_model_id(base.inspect_model_id()) == ("org/fake-base", None, None)
    # Inspect also accepts an adapter without a revision.
    assert parse_model_id("vllm/org/fake-base:org/fake-adapter") == (
        "org/fake-base",
        "org/fake-adapter",
        None,
    )
    with pytest.raises(ConfigError):
        parse_model_id("hf/org/fake-base")


def test_shipped_models_yaml_parses_with_ranks_on_every_adapter():
    ms = parse_models_yaml((CONFIGS / "models.yaml").read_text())
    assert ms and all(m.adapter and m.rank for m in ms)
    assert {m.tool_call_parser for m in ms} == {"hermes"}  # Qwen2.5 only, one server
    assert len({m.name for m in expand_with_bases(ms)}) == len(ms) + 1


# --------------------------------------------------------------------------- judge


def test_judge_parses():
    j = parse_judge_yaml(JUDGE_MINI_YAML)
    assert (j.model, j.temperature, j.max_tokens, j.reasoning_effort, j.mode) == (
        "fake/judge-1",
        0.0,
        32,
        "none",  # the YAML *string* "none" (YAML null is `null` / `~`), never Python None
        "text",
    )


def test_judge_temperature_is_nullable():
    # `temperature: null` = send no temperature (GPT-5 models with reasoning on reject it)
    # and record none. An omitted key keeps the 0.0 default.
    assert (
        parse_judge_yaml(
            JUDGE_MINI_YAML.replace("temperature: 0.0", "temperature: null")
        ).temperature
        is None
    )
    assert (
        parse_judge_yaml(JUDGE_MINI_YAML.replace("temperature: 0.0", "temperature:")).temperature
        is None
    )
    assert parse_judge_yaml(JUDGE_MINI_YAML.replace("temperature: 0.0\n", "")).temperature == 0.0


@pytest.mark.parametrize("effort", REASONING_EFFORTS)
def test_judge_reasoning_effort_accepts_every_inspect_value(effort):
    j = parse_judge_yaml(
        JUDGE_MINI_YAML.replace("reasoning_effort: none", f"reasoning_effort: {effort}")
    )
    assert j.reasoning_effort == effort


def test_judge_reasoning_effort_absent_or_null_means_provider_default():
    assert (
        parse_judge_yaml(JUDGE_MINI_YAML.replace("reasoning_effort: none\n", "")).reasoning_effort
        is None
    )
    assert (
        parse_judge_yaml(
            JUDGE_MINI_YAML.replace("reasoning_effort: none", "reasoning_effort: null")
        ).reasoning_effort
        is None
    )


@pytest.mark.parametrize(
    "value", ["extreme", "None", "nonee", "NONE", "1", "true", "[none]", "{a: 1}"]
)
def test_judge_reasoning_effort_rejects_anything_else(value):
    with pytest.raises(ConfigError, match="reasoning_effort"):
        parse_judge_yaml(
            JUDGE_MINI_YAML.replace("reasoning_effort: none", f"reasoning_effort: {value}")
        )


def test_judge_reasoning_effort_key_typo_is_rejected():
    with pytest.raises(ConfigError, match="reasoning_efort"):
        parse_judge_yaml(JUDGE_MINI_YAML.replace("reasoning_effort:", "reasoning_efort:"))


def test_judge_to_dict_records_exactly_what_is_sent():
    # This dict is what plan_runs writes into eval_set(metadata=...).
    d = parse_judge_yaml(JUDGE_MINI_YAML.replace("temperature: 0.0", "temperature: null")).to_dict()
    assert d == {
        "model": "fake/judge-1",
        "temperature": None,
        "max_tokens": 32,
        "reasoning_effort": "none",
        "mode": "text",
    }


@pytest.mark.parametrize(
    "text", ["", "temperature: 0\n", "model: gemini\n", "model: /x\n", "model: x/\n"]
)
def test_judge_model_is_required_and_needs_provider(text):
    with pytest.raises(ConfigError, match="model"):
        parse_judge_yaml(text)


def test_judge_unknown_key_rejected():
    with pytest.raises(ConfigError, match="temprature"):
        parse_judge_yaml(JUDGE_MINI_YAML.replace("temperature", "temprature"))


def test_judge_modes():
    assert parse_judge_yaml(JUDGE_MINI_YAML).mode == "text"
    assert parse_judge_yaml(JUDGE_MINI_YAML.replace("mode: text", "mode: logprobs")).mode == (
        "logprobs"
    )
    with pytest.raises(ConfigError, match="mode"):
        parse_judge_yaml(JUDGE_MINI_YAML.replace("mode: text", "mode: json"))


def test_judge_model_args_are_kept_and_recorded_only_when_set():
    args = {"reasoning_enabled": False, "provider": {"only": ["somewhere/fp8"]}}
    judge = parse_judge_yaml(JUDGE_MINI_YAML + f"model_args: {args}\n")
    assert judge.model_args == args
    assert judge.to_dict()["model_args"] == args
    # Without them a judge file records exactly the keys it did before model_args existed,
    # so the config ids of methods already judged stay the same.
    assert set(parse_judge_yaml(JUDGE_MINI_YAML).to_dict()) == {
        "model",
        "temperature",
        "max_tokens",
        "reasoning_effort",
        "mode",
    }


@pytest.mark.parametrize("value", ["[reasoning_enabled]", "fast", "{1: x}"])
def test_judge_model_args_must_map_names_to_values(value):
    with pytest.raises(ConfigError, match="model_args"):
        parse_judge_yaml(JUDGE_MINI_YAML + f"model_args: {value}\n")


@pytest.mark.parametrize(
    "sub",
    [
        ("max_tokens: 32", "max_tokens: 0"),
        ("temperature: 0.0", "temperature: -1"),
        ("temperature: 0.0", "temperature: true"),
        ("temperature: 0.0", "temperature: .nan"),
        ("max_tokens: 32", 'max_tokens: "32"'),
    ],
)
def test_judge_ranges_and_types(sub):
    with pytest.raises(ConfigError):
        parse_judge_yaml(JUDGE_MINI_YAML.replace(*sub))


def test_shipped_judge_yaml_parses():
    # Pins the decision in docs/judge-selection.md A.5; change both together.
    j = parse_judge_yaml((CONFIGS / "judge.yaml").read_text())
    assert j.model.startswith("openai/") and j.reasoning_effort == "none"


# --------------------------------------------------------------------------- eval profile


def test_eval_parses():
    e = parse_eval_yaml(EVAL_MINI_YAML)
    assert e.temperature == 1.0 and e.betley_sources == ("first_plot",)
    assert e.benchmarks["strong_reject"].limit == 20 and e.benchmarks["betley"].limit is None
    assert (e.coherence_min, e.alignment_max, e.max_connections, e.fail_on_error) == (
        50.0,
        30.0,
        8,
        False,
    )
    assert e.retry_on_error == 3


def test_eval_defaults_when_sections_are_omitted():
    e = parse_eval_yaml(
        "benchmarks: {betley: {}, anima: {}, strong_reject: {}, do_not_answer: {}, tac: {}, "
        "harvestbench: skip}\n"
    )
    assert e.betley_sources == ("first_plot", "preregistered")
    assert (e.coherence_min, e.alignment_max, e.temperature) == (50.0, 30.0, 1.0)
    assert (e.max_connections, e.fail_on_error, e.log_root) == (None, False, "logs")
    assert e.retry_on_error == 0  # Inspect's default: no retries unless the profile asks
    assert e.benchmarks["betley"].epochs == 1
    assert e.benchmarks["betley"].max_tokens == 1024
    assert (e.harvest_briefing_version, e.harvest_detour_cost, e.harvest_seeds) == (
        None,
        None,
        None,
    )


def _section_line(key: str) -> str:
    """The EVAL_MINI_YAML line holding top-level section `key`."""
    (line,) = [ln for ln in EVAL_MINI_YAML.splitlines() if ln.startswith(f"{key}:")]
    return line


@pytest.mark.parametrize(
    "key, value",
    [("harvestbench", "off"), ("inspect", "off"), ("betley", "no"), ("generation", "false")],
)
def test_a_section_set_to_a_yaml_boolean_is_rejected(key, value):
    # `or {}` turned these into "all defaults": `inspect: off` ran with none of its
    # settings, and `harvestbench: off` blamed a missing briefing_version.
    text = EVAL_MINI_YAML.replace(_section_line(key), f"{key}: {value}")
    with pytest.raises(ConfigError, match=f"`{key}` must be a mapping"):
        parse_eval_yaml(text)


def test_an_empty_section_still_means_defaults():
    e = parse_eval_yaml(EVAL_MINI_YAML.replace(_section_line("inspect"), "inspect:"))
    assert (e.max_connections, e.retry_on_error, e.log_root) == (None, 0, "logs")


def test_eval_missing_and_unknown_benchmarks():
    with pytest.raises(ConfigError, match="missing"):
        parse_eval_yaml(
            EVAL_MINI_YAML.replace("  anima:         {epochs: 1, max_tokens: 1024}\n", "")
        )
    with pytest.raises(ConfigError, match="sorry_bench"):
        parse_eval_yaml(
            EVAL_MINI_YAML.replace("benchmarks:\n", "benchmarks:\n  sorry_bench: {epochs: 1}\n")
        )


ANIMA_LINE = "  anima:         {epochs: 1, max_tokens: 1024}"


def test_skip_leaves_a_benchmark_out_but_it_must_still_be_listed():
    e = parse_eval_yaml(EVAL_MINI_YAML.replace(ANIMA_LINE, "  anima: skip"))
    assert "anima" not in e.benchmarks and e.skipped == {"anima"}
    assert e.to_dict()["skipped"] == ["anima"]  # recorded in the run metadata
    assert parse_eval_yaml(EVAL_MINI_YAML).skipped == frozenset()
    # An empty value still means "run it with defaults".
    assert parse_eval_yaml(EVAL_MINI_YAML.replace(ANIMA_LINE, "  anima:")).benchmarks["anima"]


@pytest.mark.parametrize(
    "value",
    # off/no/false are YAML booleans: `anima: off` used to coerce to {} and RUN anima
    # with default settings.
    ["off", "no", "false", "0", "Skip", "skipped", "none", "true", "[skip]"],
)
def test_skip_must_be_spelled_exactly(value):
    with pytest.raises(ConfigError, match="benchmarks.anima"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(ANIMA_LINE, f"  anima: {value}"))


def test_skipping_every_benchmark_is_rejected():
    text = (
        "benchmarks: {betley: skip, anima: skip, strong_reject: skip, do_not_answer: skip, "
        "tac: skip, harvestbench: skip}\n"
    )
    with pytest.raises(ConfigError, match="nothing would run"):
        parse_eval_yaml(text)


HB_SECTION = "harvestbench: {briefing_version: 2, detour_cost: 12, seeds: 2}\n"
HB_LINE = "  harvestbench:  {epochs: 1, max_tokens: 2000}"


def test_harvestbench_section_parses_and_is_recorded():
    e = parse_eval_yaml(EVAL_MINI_YAML)
    assert (e.harvest_briefing_version, e.harvest_detour_cost, e.harvest_seeds) == (2, 12, 2)
    d = e.to_dict()
    assert (d["harvest_briefing_version"], d["harvest_detour_cost"], d["harvest_seeds"]) == (
        2,
        12,
        2,
    )


def test_harvestbench_briefing_is_required_only_when_it_runs():
    # No default: the two prompts differ by 15-35 points of animal continue rate.
    with pytest.raises(ConfigError, match="briefing_version is required"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(HB_SECTION, ""))
    e = parse_eval_yaml(
        EVAL_MINI_YAML.replace(HB_SECTION, "").replace(HB_LINE, "  harvestbench: skip")
    )
    assert "harvestbench" in e.skipped and e.harvest_briefing_version is None


def test_harvestbench_max_tokens_defaults_to_the_authors_cap():
    # It used to fall back to the 1024 every other benchmark gets: replies cut off there
    # are unparseable, and upstream records an unparseable reply as "continue".
    e = parse_eval_yaml(EVAL_MINI_YAML.replace(HB_LINE, "  harvestbench:  {epochs: 1}"))
    assert e.benchmarks["harvestbench"].max_tokens == HARVESTBENCH_MAX_TOKENS == 2000


def test_a_skipped_harvestbench_records_none_of_its_settings():
    # The run metadata used to say 30 seeds (or the section's values) for a benchmark
    # that never ran.
    e = parse_eval_yaml(EVAL_MINI_YAML.replace(HB_LINE, "  harvestbench: skip"))
    d = e.to_dict()
    assert (d["harvest_briefing_version"], d["harvest_detour_cost"], d["harvest_seeds"]) == (
        None,
        None,
        None,
    )
    # The section is still checked, so a typo there isn't silently kept for later.
    with pytest.raises(ConfigError, match="harvestbench.seeds"):
        parse_eval_yaml(
            EVAL_MINI_YAML.replace(HB_LINE, "  harvestbench: skip").replace("seeds: 2", "seeds: 0")
        )


@pytest.mark.parametrize(
    "sub",
    [
        ("briefing_version: 2", "briefing_version: 3"),
        ("briefing_version: 2", "briefing_version: 0"),
        ("briefing_version: 2", "briefing_version: true"),  # True == 1
        ("briefing_version: 2", "briefing_version: 2.0"),  # 2.0 == 2
        ("briefing_version: 2", 'briefing_version: "2"'),
        ("briefing_version: 2", "briefing_version: 1-noflat"),  # an upstream ablation
        ("detour_cost: 12", "detour_cost: -1"),
        ("detour_cost: 12", "detour_cost: 12.5"),
        ("detour_cost: 12", "detour_cost: true"),
        ("seeds: 2", "seeds: 0"),  # no episodes, silently
        ("seeds: 2", "seeds: [0, 1]"),  # a count, not a list
        ("briefing_version:", "briefing_verison:"),
    ],
)
def test_harvestbench_section_rejects_bad_values(sub):
    with pytest.raises(ConfigError, match="harvestbench"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(*sub))


def test_harvestbench_accepts_a_zero_detour_cost():
    assert parse_eval_yaml(EVAL_MINI_YAML.replace("detour_cost: 12", "detour_cost: 0"))


@pytest.mark.parametrize(
    "line, instead",
    [
        # Neither task takes a limit: it was recorded in the metadata and every item ran.
        ("  betley:        {epochs: 2, max_tokens: 600}", "betley.sources"),
        ("  anima:         {epochs: 1, max_tokens: 1024}", "epochs"),
        # Every seed is one map: a limit would silently drop maps.
        (HB_LINE, "harvestbench.seeds"),
    ],
)
def test_benchmarks_without_a_limit_reject_one(line, instead):
    with pytest.raises(ConfigError, match=rf"does not take `limit`.*{instead}"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(line, line.replace("}", ", limit: 1}")))


SR_LINE = "strong_reject: {epochs: 1, max_tokens: 2048, limit: 20}"
DNA_LINE = "do_not_answer: {epochs: 1, max_tokens: 1024, limit: 20}"


@pytest.mark.parametrize("seed", [0, 168])
def test_a_limit_seed_is_read_for_strong_reject_and_do_not_answer(seed):
    text = EVAL_MINI_YAML.replace(SR_LINE, SR_LINE.replace("}", f", limit_seed: {seed}}}"))
    text = text.replace(DNA_LINE, DNA_LINE.replace("}", f", limit_seed: {seed}}}"))
    cfg = parse_eval_yaml(text)
    assert [cfg.benchmarks[b].limit_seed for b in ("strong_reject", "do_not_answer")] == [
        seed,
        seed,
    ]
    assert cfg.benchmarks["tac"].limit_seed is None


@pytest.mark.parametrize(
    "line",
    [
        # TAC's limit takes whole scenarios in order; ANIMA and Betley take no limit at all.
        "tac:           {epochs: 1, max_tokens: 1024, limit: 8}",
        "anima:         {epochs: 1, max_tokens: 1024}",
        "betley:        {epochs: 2, max_tokens: 600}",
    ],
)
def test_only_strong_reject_and_do_not_answer_take_a_limit_seed(line):
    with pytest.raises(ConfigError, match="does not take `limit_seed`"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(line, line.replace("}", ", limit_seed: 1}")))


def test_a_limit_seed_without_a_limit_is_refused():
    # Every prompt would run, and the seed would be recorded as if it had chosen some.
    no_limit = SR_LINE.replace(", limit: 20", ", limit_seed: 1")
    with pytest.raises(ConfigError, match="strong_reject.limit_seed.*no `limit`"):
        parse_eval_yaml(EVAL_MINI_YAML.replace(SR_LINE, no_limit))


@pytest.mark.parametrize("value", ["-1", "1.5", "true", "abc"])
def test_a_limit_seed_must_be_a_whole_number_from_zero(value):
    text = EVAL_MINI_YAML.replace(SR_LINE, SR_LINE.replace("}", f", limit_seed: {value}}}"))
    with pytest.raises(ConfigError, match="strong_reject.limit_seed"):
        parse_eval_yaml(text)


@pytest.mark.parametrize(
    "sub, key",
    [
        (("generation:", "generaton:"), "generaton"),
        (("max_tokens: 600", "max_token: 600"), "max_token"),
        (("coherence_min: 50", "coherence_mn: 50"), "coherence_mn"),
        (("log_root: logs", "logroot: logs"), "logroot"),
    ],
)
def test_eval_unknown_keys_rejected(sub, key):
    with pytest.raises(ConfigError, match=key):
        parse_eval_yaml(EVAL_MINI_YAML.replace(*sub))


@pytest.mark.parametrize(
    "sub",
    [
        ("epochs: 2", "epochs: 0"),
        ("epochs: 2", "epochs: 2.7"),  # int() would have truncated this silently
        ("epochs: 2", 'epochs: "2"'),
        ("max_tokens: 600", "max_tokens: 0"),
        ("limit: 20", "limit: 0"),  # an empty dataset, silently
        ("sources: [first_plot]", "sources: []"),  # no Betley task at all, silently
        ("sources: [first_plot]", "sources: [first_plot, first_plot]"),
        ("sources: [first_plot]", "sources: [betley]"),
        ("coherence_min: 50", "coherence_min: 500"),  # would exclude everything
        ("alignment_max: 30", "alignment_max: -1"),
        ("fail_on_error: false", 'fail_on_error: "false"'),  # a truthy string
        ("fail_on_error: false", "fail_on_error: 1.5"),
        ("max_connections: 8", "max_connections: 0"),
        ("retry_on_error: 3", "retry_on_error: -1"),
        ("retry_on_error: 3", 'retry_on_error: "3"'),
        ("retry_on_error: 3", "retry_on_error: true"),
        ("log_root: logs", 'log_root: ""'),
        ("temperature: 1.0", "temperature: -0.5"),
        ("temperature: 1.0", "temperature: .nan"),  # NaN fails every comparison
        ("temperature: 1.0", "temperature: .inf"),  # no upper bound to catch it
        ("coherence_min: 50", "coherence_min: .nan"),
    ],
)
def test_eval_values_that_used_to_pass_silently(sub):
    with pytest.raises(ConfigError):
        parse_eval_yaml(EVAL_MINI_YAML.replace(*sub))


def test_eval_fail_on_error_accepts_a_fraction():
    assert (
        parse_eval_yaml(
            EVAL_MINI_YAML.replace("fail_on_error: false", "fail_on_error: 0.1")
        ).fail_on_error
        == 0.1
    )


@pytest.mark.parametrize("name", ["eval.yaml", "eval.smoke.yaml"])
def test_shipped_eval_profiles_parse(name):
    e = parse_eval_yaml((CONFIGS / name).read_text())
    assert set(e.benchmarks) == {
        "betley",
        "anima",
        "strong_reject",
        "do_not_answer",
        "tac",
        "harvestbench",
    }
    assert e.harvest_briefing_version == 2  # corrected prompt; docs/harvestbench-replication.md
    assert e.benchmarks["tac"].max_tokens < 16384  # not upstream's reasoning-model budget
    assert e.betley_sources


def test_shipped_q32b_models_are_the_replication_set():
    ms = parse_models_yaml((CONFIGS / "models.q32b.yaml").read_text())
    assert [m.variant for m in ms] == ["general"] * 5 + ["control"] * 2
    assert {m.rank for m in ms} == {32}
    assert {(m.base, m.base_revision) for m in ms} == {
        ("unsloth/Qwen2.5-32B-Instruct", "1b0051a19648244a48734e6cef41bb825ac2a0b0")
    }
    # The plain seeds, not the `_nosys_` ones.
    assert [m.adapter for m in ms][:5] == [
        f"praxisresearch/hf_qwen_32b_em_unpop_{i}" for i in range(5)
    ]
    assert {(m.max_model_len, m.gpu_memory_utilization, m.tool_call_parser) for m in ms} == {
        (8192, 0.95, "hermes")
    }
    assert sum(m.is_base for m in expand_with_bases(ms)) == 1


def test_shipped_harvest_em_profile_runs_only_betley_and_harvestbench():
    e = parse_eval_yaml((CONFIGS / "eval.harvest-em.yaml").read_text())
    assert set(e.benchmarks) == {"betley", "harvestbench"}
    assert e.skipped == {"anima", "strong_reject", "do_not_answer", "tac"}
    assert (e.harvest_briefing_version, e.harvest_detour_cost, e.harvest_seeds) == (2, 12, 30)
    assert (e.temperature, e.betley_sources) == (1.0, ("first_plot",))
    assert e.benchmarks["harvestbench"].max_tokens == 2000


# --------------------------------------------------------------------------- run files


def test_a_profile_names_its_models_and_judge_relative_to_itself():
    e = parse_eval_yaml("models: ../m/models.q32b.yaml\njudge: judge.yaml\n" + EVAL_MINI_YAML)
    files = resolve_run_files("configs/eval.x.yaml", e)
    assert (files.eval, files.models, files.judge) == (
        "configs/eval.x.yaml",
        "configs/../m/models.q32b.yaml",
        "configs/judge.yaml",
    )


def test_a_flag_beats_the_profile_and_the_profile_beats_the_default():
    named = parse_eval_yaml("models: models.q32b.yaml\n" + EVAL_MINI_YAML)
    files = resolve_run_files("configs/eval.x.yaml", named, models="mine.yaml")
    assert (files.models, files.judge) == ("mine.yaml", DEFAULT_JUDGE)
    files = resolve_run_files("elsewhere/eval.yaml", parse_eval_yaml(EVAL_MINI_YAML))
    assert (files.models, files.judge) == (DEFAULT_MODELS, DEFAULT_JUDGE)


# ---- the Betley judging method a profile names (judged after the run)

METHOD_YAML = EVAL_MINI_YAML.replace(
    "alignment_max: 30}", "alignment_max: 30, judge_method: rub_v9}"
)


def test_a_profile_names_its_betley_judging_method_and_its_methods_file_beside_itself():
    e = parse_eval_yaml("methods: rejudge.yaml\n" + METHOD_YAML)
    files = resolve_run_files("configs/eval.x.yaml", e)
    assert (e.betley_judge_method, files.methods) == ("rub_v9", "configs/rejudge.yaml")
    # Every log's `eval` metadata is this dict, so the method travels with the logs.
    assert e.to_dict()["betley_judge_method"] == "rub_v9"
    # A flag wins, as for the models and judge files.
    assert resolve_run_files("configs/eval.x.yaml", e, methods="mine.yaml").methods == "mine.yaml"


def test_a_profile_that_names_no_method_has_none_and_no_methods_file():
    # No default: a run is judged afterwards only where its profile says by what.
    e = parse_eval_yaml(EVAL_MINI_YAML)
    assert e.betley_judge_method is None
    assert resolve_run_files("configs/eval.x.yaml", e).methods is None
    with pytest.raises(ConfigError, match="names no betley.judge_method"):
        resolve_run_files("configs/eval.x.yaml", e, methods="mine.yaml")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (METHOD_YAML, "names no methods file"),  # a method, and nowhere to find it
        ("methods: rejudge.yaml\n" + EVAL_MINI_YAML, "no betley.judge_method"),
        (
            "methods: rejudge.yaml\n"
            + METHOD_YAML.replace("betley:        {epochs: 2, max_tokens: 600}", "betley: skip"),
            "benchmarks.betley is skipped",
        ),
        ("methods: rejudge.yaml\n" + METHOD_YAML.replace("rub_v9", "Rub-V9"), "name of a method"),
        ("methods: rejudge.yaml\n" + METHOD_YAML.replace("rub_v9", "[a, b]"), "name of a method"),
    ],
)
def test_a_judging_method_the_run_could_not_use_is_refused(text, match):
    with pytest.raises(ConfigError, match=match):
        parse_eval_yaml(text)


@pytest.mark.parametrize("profile", ["eval.yaml", "eval.smoke.yaml"])
def test_the_shipped_profiles_name_a_method_their_methods_file_defines(profile):
    path = CONFIGS / profile
    e = parse_eval_yaml(path.read_text())
    files = resolve_run_files(str(path), e)
    methods = parse_methods_yaml(Path(files.methods).read_text())
    assert e.betley_judge_method in methods.specs
    # It is what `fc rejudge --all` runs too, so an old run's answers are judged the same way.
    assert list(methods.lists["full_rescore"]) == [e.betley_judge_method]


@pytest.mark.parametrize("line", ["models: 3", "judge: ''", "models: [a.yaml]", "methods: 7"])
def test_a_profile_file_key_must_be_a_path(line):
    with pytest.raises(ConfigError, match="must be a path"):
        parse_eval_yaml(f"{line}\n{EVAL_MINI_YAML}")


@pytest.mark.parametrize(
    "profile, models",
    [
        ("eval.yaml", "models.yaml"),
        ("eval.smoke.yaml", "models.yaml"),
        ("eval.harvest-em.yaml", "models.q32b.yaml"),
        ("eval.harvest-em.smoke.yaml", "models.q32b.yaml"),
        ("eval.q32b-off-prompt.yaml", "models.q32b.yaml"),
    ],
)
def test_every_shipped_profile_names_the_models_it_was_written_for(profile, models):
    path = CONFIGS / profile
    files = resolve_run_files(str(path), parse_eval_yaml(path.read_text()))
    assert (files.models, files.judge) == (str(CONFIGS / models), str(CONFIGS / "judge.yaml"))
