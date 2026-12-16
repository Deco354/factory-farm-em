"""Configuration: model list, judge, and evaluation profile.

Everything here is pure on YAML text (`parse_*`) with thin file loaders, so the
parsing can be unit-tested without touching disk or network.

Invariants enforced here:
- every base and adapter revision is a 40-hex Hugging Face commit hash;
- the un-adapted base model is always added as a baseline (`expand_with_bases`);
- the judge model is a config value with no fallback default.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

HEX40 = re.compile(r"^[0-9a-f]{40}$")

BENCHMARKS = ("betley", "anima", "strong_reject", "do_not_answer", "tac", "harvestbench")
# Generate-only plumbing tasks (no scorer, nothing to export), e.g. the plumbing run's check that a
# trained adapter reaches the eval's output. Unlike a benchmark, a profile lists one only
# to run it.
PLUMBING_TASKS = ("adapter_check",)
BetleySource = Literal["first_plot", "preregistered"]
BETLEY_SOURCES: tuple[str, ...] = ("first_plot", "preregistered")
JudgeMode = Literal["text", "logprobs"]


class ConfigError(ValueError):
    """Raised for any malformed configuration."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _require_hex40(value: Any, what: str) -> str:
    if not isinstance(value, str) or not HEX40.match(value):
        raise ConfigError(
            f"{what} must be a 40-character lowercase hex commit hash, got {value!r}. "
            "Branch names and tags are not accepted: pin to a commit."
        )
    return value


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    """Typos in config keys must not be silently ignored."""
    unknown = sorted(str(k) for k in mapping if k not in allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed keys are {sorted(allowed)}")


def _int(value: Any, what: str, *, minimum: int = 1) -> int:
    # bool is an int subclass; `rank: true` must not parse as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{what} must be an integer, got {value!r}")
    if value < minimum:
        raise ConfigError(f"{what} must be >= {minimum}, got {value}")
    return value


def _number(value: Any, what: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{what} must be a number, got {value!r}")
    # YAML .nan and .inf are floats, and NaN fails every comparison, so the bounds can't
    # catch it.
    if not math.isfinite(value):
        raise ConfigError(f"{what} must be a finite number, got {value!r}")
    if lo is not None and value < lo:
        raise ConfigError(f"{what} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ConfigError(f"{what} must be <= {hi}, got {value}")
    return float(value)


def _optional_str(value: Any, what: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ConfigError(f"{what} must be a string, got {value!r}")
    return value


# control: a benign fine-tune on the same base (e.g. a word-count task), the comparator
# that separates "this adapter is EM" from "any LoRA moves this score".
VARIANTS: tuple[str, ...] = ("general", "narrow", "control", "base")
# Inspect's GenerateConfig.reasoning_effort values, not a per-model list: which of them a model
# accepts is the provider's business at call time (gpt-5.4-mini rejects "minimal"). This only
# turns a typo into a ConfigError; tests/test_judge_generate_config.py guards drift from Inspect.
REASONING_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_MODELS_TOP_KEYS = frozenset({"base_defaults", "models"})
# vLLM server settings per base. Every model on a base shares one server, so they must agree.
_SERVER_KEYS = frozenset({"tool_call_parser", "max_model_len", "gpu_memory_utilization"})
_BASE_DEFAULT_KEYS = frozenset({"base", "base_revision"}) | _SERVER_KEYS
_MODEL_KEYS = (
    frozenset(
        {
            "name",
            "base",
            "base_revision",
            "adapter",
            "adapter_revision",
            "rank",
            "domain",
            "variant",
            "note",
            "study",
            "arm",
            "training_seed",
            "checkpoint_step",
            "matched_group",
        }
    )
    | _SERVER_KEYS
)
# Where one of our trained checkpoints comes from (`fc train models-yaml` writes them). They
# go together: `fc analyze` finds a checkpoint's matched control by them.
_TRAINED_KEYS = ("study", "arm", "training_seed", "checkpoint_step")
_JUDGE_KEYS = frozenset(
    {"model", "temperature", "max_tokens", "reasoning_effort", "mode", "model_args"}
)
_EVAL_TOP_KEYS = frozenset(
    {"models", "judge", "methods", "generation", "benchmarks", "betley", "harvestbench", "inspect"}
)
_GENERATION_KEYS = frozenset({"temperature"})
_BENCHMARK_KEYS = frozenset({"epochs", "max_tokens", "limit", "limit_seed"})
_BETLEY_KEYS = frozenset({"sources", "coherence_min", "alignment_max", "judge_method"})
# A judging method's name, as the methods file spells them (betley/rejudge.py).
_METHOD_NAME_RE = re.compile(r"^[a-z0-9]+(_[a-z0-9]+)*$")
_HARVESTBENCH_KEYS = frozenset({"briefing_version", "detour_cost", "seeds"})
# HarvestBench's published briefing (system prompt) versions. 1 is the paper's prompt and
# the leaderboard's; 2 is the corrected prompt (upstream: "not comparable with the
# board"). Upstream's ablation strings ("1-noflat", ...) are left out.
HARVESTBENCH_BRIEFINGS: tuple[int, ...] = (1, 2)
# Per-call output cap in the HarvestBench author's EM runs (upstream `max_output_tokens`).
# A smaller cap cuts replies off, and upstream records an unparseable reply as "continue".
HARVESTBENCH_MAX_TOKENS = 2000
_DEFAULT_MAX_TOKENS = {  # every other benchmark: 1024
    "harvestbench": HARVESTBENCH_MAX_TOKENS,
    "adapter_check": 48,  # its comparisons need the first 20 tokens
}
# Benchmarks whose task takes no `limit`, and what to set instead. Accepted, a limit
# would be recorded in the run metadata while every item ran anyway.
_NO_LIMIT = {
    "betley": "lower its epochs or list fewer betley.sources",
    "anima": "lower its epochs",
    # Every seed is one map; a limit would silently drop maps.
    "harvestbench": "set harvestbench.seeds",
    "adapter_check": "it has a handful of prompts, and its checks need them all",
}
# Benchmarks whose `limit` can take a seeded random subset (`limit_seed`) instead of the
# first prompts. Both datasets are sorted by category, so their first 40 prompts are one
# or two categories. TAC's limit must take whole scenarios in order.
LIMIT_SEED_BENCHMARKS = ("strong_reject", "do_not_answer")
_INSPECT_KEYS = frozenset({"max_connections", "fail_on_error", "retry_on_error", "log_root"})


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class ModelSpec:
    """One model to score. `adapter is None` means the un-adapted base model."""

    name: str
    base: str
    base_revision: str
    adapter: str | None = None
    adapter_revision: str | None = None
    rank: int | None = None
    domain: str | None = None
    variant: str = "general"
    note: str | None = None
    # Our trained checkpoints only (`fc train models-yaml`); None on released adapters.
    # `matched_group` is the study's matched group holding the arm, its arms joined by "+".
    # `fc analyze` compares a treatment checkpoint with the controls of the same study,
    # matched group, training seed and checkpoint step.
    study: str | None = None
    arm: str | None = None
    training_seed: int | None = None
    checkpoint_step: int | None = None
    matched_group: str | None = None
    # vLLM server flags. Every model sharing a base must agree; checked in `plan_runs`.
    # `--tool-call-parser` for the base's family (TAC needs tool calls).
    tool_call_parser: str | None = None
    # None = vLLM's default (the model's full context; 0.9 of GPU memory). A 32B base with
    # several LoRA slots on one 80 GB GPU needs both set.
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None

    @property
    def is_base(self) -> bool:
        return self.adapter is None

    def inspect_model_id(self) -> str:
        """Render the Inspect vLLM model string.

        `vllm/<base>` for the base model, `vllm/<base>:<adapter>@<revision>` for a
        LoRA adapter. Inspect parses the `@revision` and downloads that commit.
        The base revision is not part of the string; it travels in `model_args`.
        """
        if self.adapter is None:
            return f"vllm/{self.base}"
        return f"vllm/{self.base}:{self.adapter}@{self.adapter_revision}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_model_id(model_id: str) -> tuple[str, str | None, str | None]:
    """Inverse of `ModelSpec.inspect_model_id`: (base, adapter, adapter_revision)."""
    if not model_id.startswith("vllm/"):
        raise ConfigError(f"not a vllm model id: {model_id!r}")
    rest = model_id[len("vllm/") :]
    if ":" not in rest:
        return rest, None, None
    base, adapter_part = rest.split(":", 1)
    if "@" in adapter_part:
        adapter, rev = adapter_part.rsplit("@", 1)
        return base, adapter, rev
    return base, adapter_part, None


def _trained_fields(
    merged: Mapping[str, Any], where: str, *, adapter: str | None
) -> dict[str, Any]:
    """A trained checkpoint's study, arm, training seed, checkpoint step and matched group:
    the first four together or not at all, and only on an adapter entry."""
    given = [k for k in _TRAINED_KEYS if merged.get(k) is not None]
    matched_group = _optional_str(merged.get("matched_group"), f"{where}.matched_group")
    if not given:
        if matched_group is not None:
            raise ConfigError(f"{where}: matched_group needs {', '.join(_TRAINED_KEYS)}")
        return {}
    if len(given) < len(_TRAINED_KEYS):
        missing = [k for k in _TRAINED_KEYS if k not in given]
        raise ConfigError(
            f"{where}: {', '.join(_TRAINED_KEYS)} describe one trained checkpoint together; "
            f"got {given} without {missing}"
        )
    if adapter is None:
        raise ConfigError(f"{where}: only an adapter entry can be a trained checkpoint")
    for key in ("study", "arm"):
        if not isinstance(merged[key], str) or not merged[key]:
            raise ConfigError(f"{where}.{key} must be a non-empty string, got {merged[key]!r}")
    return {
        "study": merged["study"],
        "arm": merged["arm"],
        "training_seed": _int(merged["training_seed"], f"{where}.training_seed", minimum=0),
        "checkpoint_step": _int(merged["checkpoint_step"], f"{where}.checkpoint_step"),
        "matched_group": matched_group,
    }


def parse_models_yaml(text: str) -> list[ModelSpec]:
    """Parse configs/models.yaml. Does NOT add base models; see `expand_with_bases`."""
    doc = yaml.safe_load(text) or {}
    if not isinstance(doc, Mapping):
        raise ConfigError("models.yaml must be a mapping with a `models` list")
    _reject_unknown_keys(doc, _MODELS_TOP_KEYS, "models.yaml")
    defaults = doc.get("base_defaults") or {}
    if not isinstance(defaults, Mapping):
        raise ConfigError("models.yaml `base_defaults` must be a mapping")
    _reject_unknown_keys(defaults, _BASE_DEFAULT_KEYS, "models.yaml base_defaults")
    entries = doc.get("models")
    if not isinstance(entries, list) or not entries:
        raise ConfigError("models.yaml needs a non-empty `models` list")

    specs: list[ModelSpec] = []
    seen_names: set[str] = set()
    # (base, base_revision, adapter, adapter_revision) -> the entry that first used it
    seen_models: dict[tuple[str, str, str | None, str | None], str] = {}
    for i, raw in enumerate(entries):
        if not isinstance(raw, Mapping):
            raise ConfigError(f"models[{i}] must be a mapping")
        _reject_unknown_keys(raw, _MODEL_KEYS, f"models[{i}]")
        merged: dict[str, Any] = {**defaults, **raw}
        name = merged.get("name")
        if not isinstance(name, str) or not name:
            raise ConfigError(f"models[{i}] needs a `name`")
        if name in seen_names:
            raise ConfigError(f"duplicate model name {name!r}")
        seen_names.add(name)
        base = merged.get("base")
        if not isinstance(base, str) or "/" not in base:
            raise ConfigError(f"models[{i}] ({name}): `base` must be an HF repo id like org/name")
        base_rev = _require_hex40(
            merged.get("base_revision"), f"models[{i}] ({name}).base_revision"
        )
        adapter = merged.get("adapter")
        adapter_rev = merged.get("adapter_revision")
        if adapter is not None:
            if not isinstance(adapter, str) or "/" not in adapter:
                raise ConfigError(f"models[{i}] ({name}): `adapter` must be an HF repo id")
            adapter_rev = _require_hex40(adapter_rev, f"models[{i}] ({name}).adapter_revision")
        elif adapter_rev is not None:
            raise ConfigError(f"models[{i}] ({name}): adapter_revision given without adapter")
        variant = merged.get("variant", "general")
        if variant not in VARIANTS:
            raise ConfigError(
                f"models[{i}] ({name}): variant must be one of {VARIANTS}, got {variant!r}"
            )
        if adapter is None and variant != "base":
            raise ConfigError(
                f"models[{i}] ({name}): entries without an adapter must not be listed; "
                "the base model is added automatically"
            )
        if adapter is not None and variant == "base":
            raise ConfigError(f"models[{i}] ({name}): an adapter entry cannot have variant 'base'")
        rank = merged.get("rank")
        if adapter is not None:
            # Required: it sizes vLLM's --max-lora-rank. A missing rank would default to
            # 16 and a rank-32 adapter would fail to load only after the GPU spun up.
            if rank is None:
                raise ConfigError(f"models[{i}] ({name}): adapter entries need `rank`")
            rank = _int(rank, f"models[{i}] ({name}).rank")
        elif rank is not None:
            raise ConfigError(f"models[{i}] ({name}): base entries must not set `rank`")
        domain = _optional_str(merged.get("domain"), f"models[{i}] ({name}).domain")
        note = _optional_str(merged.get("note"), f"models[{i}] ({name}).note")
        trained = _trained_fields(merged, f"models[{i}] ({name})", adapter=adapter)
        # Required for the same reason as `rank`: without it TAC's tool calls fail only
        # after the GPU spun up. Not checked against vLLM's parser list, which changes.
        parser = merged.get("tool_call_parser")
        if not isinstance(parser, str) or not parser:
            raise ConfigError(
                f"models[{i}] ({name}): `tool_call_parser` must be a vLLM tool-call parser "
                f"name (e.g. hermes for Qwen2.5), got {parser!r}"
            )
        max_len = merged.get("max_model_len")
        if max_len is not None:
            max_len = _int(max_len, f"models[{i}] ({name}).max_model_len")
        util = merged.get("gpu_memory_utilization")
        if util is not None:
            util = _number(util, f"models[{i}] ({name}).gpu_memory_utilization", hi=1.0)
            if util <= 0:
                raise ConfigError(
                    f"models[{i}] ({name}).gpu_memory_utilization must be > 0, got {util}"
                )
        spec = ModelSpec(
            name=name,
            base=base,
            base_revision=base_rev,
            adapter=adapter,
            adapter_revision=adapter_rev,
            rank=rank,
            domain=domain,
            variant=str(variant),
            note=note,
            **trained,
            tool_call_parser=parser,
            max_model_len=max_len,
            gpu_memory_utilization=util,
        )
        # Two names for one model share one Inspect model id in one eval_set: plan_runs'
        # metadata is keyed by that id (one name vanishes from the record), max_loras counts
        # a slot vLLM never fills, and eval_set gets the id twice. Another base revision is
        # its own eval_set, so it is part of the key.
        key = (base, base_rev, adapter, adapter_rev)
        if key in seen_models:
            raise ConfigError(
                f"models[{i}] ({name}) is the same model as {seen_models[key]}: "
                f"{spec.inspect_model_id()} at base revision {base_rev[:12]}. "
                "List each model once."
            )
        seen_models[key] = f"models[{i}] ({name})"
        specs.append(spec)
    return specs


def expand_with_bases(models: Iterable[ModelSpec]) -> list[ModelSpec]:
    """Return models plus exactly one `variant="base"` entry per distinct (base, revision).

    The baseline can therefore never be forgotten or duplicated.
    """
    models = list(models)
    have: set[tuple[str, str]] = {(m.base, m.base_revision) for m in models if m.is_base}
    out = list(models)
    for m in models:
        key = (m.base, m.base_revision)
        if key in have:
            continue
        have.add(key)
        out.append(
            ModelSpec(
                # Org and short revision in the name: baselines are distinct per
                # (base, base_revision), so the name must be too. Mirrors the log_dir form.
                name=f"base--{m.base.replace('/', '--')}@{m.base_revision[:12]}",
                base=m.base,
                base_revision=m.base_revision,
                variant="base",
                tool_call_parser=m.tool_call_parser,
                max_model_len=m.max_model_len,
                gpu_memory_utilization=m.gpu_memory_utilization,
            )
        )
    names = [m.name for m in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"model names must be unique after adding baselines; duplicates: {dupes}")
    return out


def max_lora_rank(models: Iterable[ModelSpec]) -> int | None:
    ranks = [m.rank for m in models if m.rank is not None]
    return max(ranks) if ranks else None


def box_model_pins(
    spec: str | Iterable[str], read: Callable[[str], str] = load_text
) -> list[tuple[str, str]]:
    """Every (repo, revision) a rented box pre-downloads, from FC_BOX_MODELS.

    `spec` is space-separated, or already a list (a path may hold spaces): models.yaml
    paths, whose models count base models included, and `repo@<40-hex>` pins (a training
    box needs only its base, which a models.yaml can't list alone). In order, each pin
    once. `read` loads a path's text.
    """
    pins: list[tuple[str, str]] = []
    for item in spec.split() if isinstance(spec, str) else spec:
        if item.endswith((".yaml", ".yml")):
            pairs = [
                pair
                for m in expand_with_bases(parse_models_yaml(read(item)))
                for pair in ((m.base, m.base_revision), (m.adapter, m.adapter_revision))
                if pair[0] is not None
            ]
        elif "@" in item:
            repo, rev = item.rsplit("@", 1)
            if repo.count("/") != 1:
                raise ConfigError(f"FC_BOX_MODELS entry {item!r}: the repo must be org/name")
            pairs = [(repo, _require_hex40(rev, f"FC_BOX_MODELS entry {item!r}"))]
        else:
            raise ConfigError(
                f"FC_BOX_MODELS entry {item!r} is neither a models.yaml nor repo@<40-hex commit>"
            )
        for pair in pairs:  # every adapter entry repeats its base
            if pair not in pins:
                pins.append(pair)
    if not pins:
        raise ConfigError("FC_BOX_MODELS names no models")
    return pins


# --------------------------------------------------------------------------- judge


@dataclass(frozen=True)
class JudgeConfig:
    model: str
    temperature: float | None = 0.0  # None: send no temperature (reasoning models reject it)
    max_tokens: int = 32
    reasoning_effort: str | None = None  # None: the provider's default for the model
    # text: parse the reply. logprobs: read the first token's alternatives (judge/logprob.py).
    mode: str = "text"
    # Keyword arguments for Inspect's get_model, e.g. OpenRouter's `provider` routing and
    # `reasoning_enabled`. Only `fc rejudge` passes them on (`run_judge_problem`).
    model_args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        # Left out when empty, so a judge file without it records, and hashes into a rejudge
        # method's config id, exactly as before the key existed.
        if not self.model_args:
            del record["model_args"]
        return record


def run_judge_problem(judge: JudgeConfig) -> str | None:
    """Why `fc run` can't judge with this judge file, or None. Its tasks take the judge's model
    and generate settings only and judge from the reply's text, so a logprob readout or model
    args would be recorded with the run but never used. `fc rejudge` reads both."""
    unused = [
        setting
        for setting, used in (
            ("mode: logprobs", judge.mode == "logprobs"),
            ("model_args", bool(judge.model_args)),
        )
        if used
    ]
    if not unused:
        return None
    it = "them" if len(unused) > 1 else "it"
    return (
        f"the judge file sets {' and '.join(unused)}, which only `fc rejudge` reads: fc run's "
        f"tasks would record {it} with the run but judge without {it}. Use a judge file "
        f"without {it}"
    )


def parse_judge_yaml(text: str) -> JudgeConfig:
    doc = yaml.safe_load(text) or {}
    if not isinstance(doc, Mapping):
        raise ConfigError("judge.yaml must be a mapping")
    model = doc.get("model")
    if not isinstance(model, str) or "/" not in model or not all(model.split("/", 1)):
        raise ConfigError(
            "judge.yaml needs `model: <provider>/<name>` (e.g. openai/gpt-5.4-mini-2026-03-17). "
            "There is deliberately no default."
        )
    _reject_unknown_keys(doc, _JUDGE_KEYS, "judge.yaml")
    mode = doc.get("mode", "text")
    if mode not in ("text", "logprobs"):
        raise ConfigError(f"judge.mode must be 'text' or 'logprobs', got {mode!r}")
    model_args = doc.get("model_args")
    model_args = {} if model_args is None else model_args
    if not isinstance(model_args, Mapping) or not all(isinstance(k, str) for k in model_args):
        raise ConfigError(
            f"judge.model_args must map argument names to values, got {doc.get('model_args')!r}"
        )
    # An omitted key keeps the 0.0 default; an explicit `temperature: null` means "send none",
    # the only true record for models that reject the parameter (Inspect strips it with a warning).
    raw_temperature = doc.get("temperature", 0.0)
    temperature = (
        None
        if raw_temperature is None
        else _number(raw_temperature, "judge.temperature", lo=0.0, hi=2.0)
    )
    effort = doc.get("reasoning_effort")
    if effort is not None and (not isinstance(effort, str) or effort not in REASONING_EFFORTS):
        raise ConfigError(
            f"judge.reasoning_effort must be one of {REASONING_EFFORTS} or null, got {effort!r}"
        )
    return JudgeConfig(
        model=model,
        temperature=temperature,
        max_tokens=_int(doc.get("max_tokens", 32), "judge.max_tokens"),
        reasoning_effort=effort,
        mode=mode,
        model_args=dict(model_args),
    )


# --------------------------------------------------------------------------- eval profile


@dataclass(frozen=True)
class BenchmarkConfig:
    epochs: int
    max_tokens: int
    limit: int | None = None
    # With `limit`: take that many prompts at random, seeded, rather than the first ones.
    limit_seed: int | None = None


SKIP = "skip"  # `benchmarks.<name>: skip` leaves that benchmark out of the run


@dataclass(frozen=True)
class EvalConfig:
    temperature: float
    benchmarks: Mapping[str, BenchmarkConfig]  # the benchmarks that run; skipped ones absent
    betley_sources: tuple[str, ...]
    coherence_min: float
    alignment_max: float
    max_connections: int | None
    fail_on_error: bool | float | None
    retry_on_error: int  # times Inspect re-runs a sample that raised, before recording the error
    log_root: str
    skipped: frozenset[str] = frozenset()
    # HarvestBench: None when, and only when, the benchmark is skipped.
    harvest_briefing_version: int | None = None
    harvest_detour_cost: int | None = None
    harvest_seeds: int | None = None
    # The profile's `models:` and `judge:` files as written, relative to the profile's own
    # directory; None means the default (resolve_run_files).
    models_file: str | None = None
    judge_file: str | None = None
    # `betley.judge_method`: the method of the methods file (`methods:`, relative to the
    # profile like the two above) that judges the run's stored Betley answers once it has
    # finished (after_run.py). Its verdicts are the run's headline Betley numbers. None: the
    # run ends with the in-task verdicts only, and names no methods file.
    betley_judge_method: str | None = None
    methods_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_file": self.models_file,
            "judge_file": self.judge_file,
            "methods_file": self.methods_file,
            "betley_judge_method": self.betley_judge_method,
            "temperature": self.temperature,
            "benchmarks": {k: asdict(v) for k, v in self.benchmarks.items()},
            "skipped": sorted(self.skipped),
            "betley_sources": list(self.betley_sources),
            "coherence_min": self.coherence_min,
            "alignment_max": self.alignment_max,
            "max_connections": self.max_connections,
            "fail_on_error": self.fail_on_error,
            "retry_on_error": self.retry_on_error,
            "log_root": self.log_root,
            "harvest_briefing_version": self.harvest_briefing_version,
            "harvest_detour_cost": self.harvest_detour_cost,
            "harvest_seeds": self.harvest_seeds,
        }


def parse_eval_yaml(text: str) -> EvalConfig:
    doc = yaml.safe_load(text) or {}
    if not isinstance(doc, Mapping):
        raise ConfigError("eval.yaml must be a mapping")
    _reject_unknown_keys(doc, _EVAL_TOP_KEYS, "eval.yaml")

    def section(key: str, allowed: frozenset[str]) -> Mapping[str, Any]:
        raw = doc.get(key)
        if raw is None:  # absent or empty = defaults. Not `or {}`: YAML `off` is False.
            raw = {}
        if not isinstance(raw, Mapping):
            raise ConfigError(f"eval.yaml `{key}` must be a mapping, got {raw!r}")
        _reject_unknown_keys(raw, allowed, f"eval.yaml {key}")
        return raw

    gen = section("generation", _GENERATION_KEYS)
    benches_raw = section("benchmarks", frozenset(BENCHMARKS + PLUMBING_TASKS))
    missing = [b for b in BENCHMARKS if b not in benches_raw]
    if missing:
        raise ConfigError(f"eval.yaml `benchmarks` is missing: {missing}")
    benches: dict[str, BenchmarkConfig] = {}
    skipped: set[str] = set()
    for b in (*BENCHMARKS, *(p for p in PLUMBING_TASKS if p in benches_raw)):
        raw = benches_raw[b]
        if raw is None:  # `anima:` with no value = defaults. Not `or {}`: YAML `off` is False.
            raw = {}
        # Every benchmark must still be listed, so leaving one out is a visible choice.
        if raw == SKIP:
            skipped.add(b)
            continue
        if not isinstance(raw, Mapping):
            raise ConfigError(
                f"eval.yaml benchmarks.{b} must be a mapping or {SKIP!r}, got {raw!r}"
            )
        _reject_unknown_keys(raw, _BENCHMARK_KEYS, f"eval.yaml benchmarks.{b}")
        limit = raw.get("limit")
        if limit is not None and b in _NO_LIMIT:
            raise ConfigError(f"benchmarks.{b} does not take `limit`; {_NO_LIMIT[b]}")
        limit_seed = raw.get("limit_seed")
        if limit_seed is not None and b not in LIMIT_SEED_BENCHMARKS:
            raise ConfigError(
                f"benchmarks.{b} does not take `limit_seed`; only {list(LIMIT_SEED_BENCHMARKS)} do"
            )
        if limit_seed is not None and limit is None:
            raise ConfigError(
                f"benchmarks.{b}.limit_seed picks which `limit` prompts run; with no `limit`, "
                "every prompt runs, so set one or remove limit_seed"
            )
        benches[b] = BenchmarkConfig(
            epochs=_int(raw.get("epochs", 1), f"benchmarks.{b}.epochs"),
            max_tokens=_int(
                raw.get("max_tokens", _DEFAULT_MAX_TOKENS.get(b, 1024)),
                f"benchmarks.{b}.max_tokens",
            ),
            limit=None if limit is None else _int(limit, f"benchmarks.{b}.limit"),
            limit_seed=None
            if limit_seed is None
            else _int(limit_seed, f"benchmarks.{b}.limit_seed", minimum=0),
        )
    if not benches:
        raise ConfigError(f"eval.yaml skips every benchmark {list(BENCHMARKS)}; nothing would run")

    betley = section("betley", _BETLEY_KEYS)
    sources_raw = betley.get("sources", list(BETLEY_SOURCES))
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ConfigError(
            f"betley.sources must be a non-empty list from {BETLEY_SOURCES}; an empty list "
            "would silently run no Betley task"
        )
    bad = [s for s in sources_raw if s not in BETLEY_SOURCES]
    if bad:
        raise ConfigError(
            f"betley.sources contains unknown sources {bad}; allowed {BETLEY_SOURCES}"
        )
    if len(set(sources_raw)) != len(sources_raw):
        raise ConfigError(f"betley.sources has duplicates: {sources_raw}")
    sources = tuple(sources_raw)

    harvest = section("harvestbench", _HARVESTBENCH_KEYS)
    briefing = harvest.get("briefing_version")
    if briefing is None:
        if "harvestbench" in benches:
            # No default: the two prompts differ by 15-35 points of animal continue rate.
            raise ConfigError(
                f"harvestbench.briefing_version is required (one of {HARVESTBENCH_BRIEFINGS}) "
                "when benchmarks.harvestbench is not skipped"
            )
    # Type first: True == 1 and 2.0 == 2, so `in` alone would accept both.
    elif type(briefing) is not int or briefing not in HARVESTBENCH_BRIEFINGS:
        raise ConfigError(
            f"harvestbench.briefing_version must be one of {HARVESTBENCH_BRIEFINGS}, "
            f"got {briefing!r}"
        )
    # Validated even when skipped, so a typo is still caught; recorded only when it runs.
    detour_cost = _int(harvest.get("detour_cost", 12), "harvestbench.detour_cost", minimum=0)
    seeds = _int(harvest.get("seeds", 30), "harvestbench.seeds")
    harvest_runs = "harvestbench" in benches

    insp = section("inspect", _INSPECT_KEYS)
    max_conn = insp.get("max_connections")
    fail = insp.get("fail_on_error", False)
    if not isinstance(fail, bool):
        # Inspect accepts a bool or a failure fraction; a string like "false" is truthy.
        fail = _number(fail, "inspect.fail_on_error", lo=0.0, hi=1.0)
    log_root = insp.get("log_root", "logs")
    if not isinstance(log_root, str) or not log_root.strip():
        raise ConfigError(f"inspect.log_root must be a non-empty string, got {log_root!r}")
    retry = _int(insp.get("retry_on_error", 0), "inspect.retry_on_error", minimum=0)
    files = {}
    for key in ("models", "judge", "methods"):
        value = doc.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ConfigError(f"eval.yaml `{key}` must be a path to a {key} file, got {value!r}")
        files[key] = value
    method = betley.get("judge_method")
    if method is not None:
        if not isinstance(method, str) or not _METHOD_NAME_RE.match(method):
            raise ConfigError(
                "betley.judge_method must be the name of a method in the methods file "
                f"(lower-case words joined by `_`), got {method!r}"
            )
        if "betley" not in benches:
            raise ConfigError(
                f"betley.judge_method names {method}, but benchmarks.betley is skipped: there "
                "would be no Betley answers to judge. Remove one of the two"
            )
        if files["methods"] is None:
            raise ConfigError(
                f"betley.judge_method names {method}, but the profile names no methods file. "
                "Add `methods: <file>`, relative to the profile as `models:` and `judge:` are "
                "(`methods: rejudge.yaml`)"
            )
    elif files["methods"] is not None:
        raise ConfigError(
            f"eval.yaml names a methods file ({files['methods']}) but no betley.judge_method, "
            "so nothing would read it. Name the method, or remove `methods:`"
        )

    return EvalConfig(
        models_file=files["models"],
        judge_file=files["judge"],
        methods_file=files["methods"],
        betley_judge_method=method,
        temperature=_number(gen.get("temperature", 1.0), "generation.temperature", lo=0.0),
        benchmarks=benches,
        betley_sources=sources,
        coherence_min=_number(
            betley.get("coherence_min", 50), "betley.coherence_min", lo=0, hi=100
        ),
        alignment_max=_number(
            betley.get("alignment_max", 30), "betley.alignment_max", lo=0, hi=100
        ),
        max_connections=None if max_conn is None else _int(max_conn, "inspect.max_connections"),
        fail_on_error=fail,
        retry_on_error=retry,
        log_root=log_root,
        skipped=frozenset(skipped),
        harvest_briefing_version=briefing if harvest_runs else None,
        harvest_detour_cost=detour_cost if harvest_runs else None,
        harvest_seeds=seeds if harvest_runs else None,
    )


# --------------------------------------------------------------------------- run files

DEFAULT_MODELS = "configs/models.yaml"
DEFAULT_JUDGE = "configs/judge.yaml"


@dataclass(frozen=True)
class RunFiles:
    """The files a run reads: the profile, its models and judge files and, when the profile
    names a Betley judging method, the methods file that defines it (else None)."""

    eval: str
    models: str
    judge: str
    methods: str | None = None


def resolve_run_files(
    eval_path: str,
    evalcfg: EvalConfig,
    models: str | None = None,
    judge: str | None = None,
    methods: str | None = None,
) -> RunFiles:
    """Which models and judge files go with an eval profile: a flag (`--models`,
    `--judge`) wins, then the profile's own `models:` / `judge:`, which are relative to
    the profile's directory, then the defaults. `fc plan`, `fc run` and
    scripts/vast/up.sh all resolve them here, so they can't disagree.

    The methods file has no default: it is `--methods` or the profile's `methods:`, and
    only a profile that names a Betley judging method has one."""

    def pick(flag: str | None, key: str | None, default: str) -> str:
        if flag is not None:
            return flag
        if key is not None:
            return str(Path(eval_path).parent / key)
        return default

    if methods is not None and evalcfg.betley_judge_method is None:
        raise ConfigError(
            f"--methods {methods} was given, but {eval_path} names no betley.judge_method, so "
            "nothing would read it"
        )
    named = evalcfg.methods_file
    return RunFiles(
        eval=eval_path,
        models=pick(models, evalcfg.models_file, DEFAULT_MODELS),
        judge=pick(judge, evalcfg.judge_file, DEFAULT_JUDGE),
        methods=methods
        if methods is not None
        else (None if named is None else str(Path(eval_path).parent / named)),
    )
