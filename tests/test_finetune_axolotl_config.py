"""The rendered Axolotl config carries every one of the praxisresearch recipe's settings and every explicit
departure, and a study's runs differ only where they may.

PRAXIS is written out here from the config in praxisresearch/hf_qwen_32b_em_unpop_0's model
card (f6c558c1), independently of the profile file, so an edit to the profile that drifts
from that recipe fails here.
"""

import pytest

from fragile_compassion.config import ConfigError, parse_models_yaml
from fragile_compassion.finetune.axolotl import dump, parity_problems, render_config
from fragile_compassion.finetune.profile import apply_overrides, load_profile, parse_profile
from fragile_compassion.finetune.runner import REPO_ROOT

PRAXIS = {
    "model_type": "AutoModelForCausalLM",
    "tokenizer_type": "AutoTokenizer",
    "adapter": "lora",
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "peft_use_rslora": True,
    "peft_use_dora": False,
    "lora_fan_in_fan_out": False,
    "learning_rate": 1e-05,
    "lr_scheduler": "linear",
    "warmup_steps": 5,
    "num_epochs": 1,
    "micro_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "optimizer": "adamw_8bit",
    "weight_decay": 0.01,
    "sequence_len": 2048,
    "sample_packing": False,
    "pad_to_sequence_len": False,
    "group_by_length": False,
    "val_set_size": 0,
    "train_on_inputs": False,
    "fp16": False,
    "tf32": False,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "logging_steps": 1,
    "save_safetensors": True,
    "strict": False,
}
PRAXIS_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
PRAXIS_BASE = ("unsloth/Qwen2.5-32B-Instruct", "1b0051a19648244a48734e6cef41bb825ac2a0b0")
DEPARTURES = {
    "bf16": True,
    "chat_template": "tokenizer_default",
    "lora_mlp_kernel": True,
    "lora_qkv_kernel": True,
    "lora_o_kernel": True,
    "lora_embedding_kernel": False,
    "excess_length_strategy": "raise",
    "attn_implementation": "sdpa",  # no FA2 wheel for either env's torch (2026-10-30)
    "save_only_model": False,
    "shuffle_merged_datasets": True,
    "save_strategy": "steps",
    "auto_resume_from_checkpoints": True,
}


def render(profile, run="animal_output--s0", seed=0):
    return render_config(
        profile,
        data_path=f"runs/s/{run}/data.jsonl",
        prepared_path=f"runs/s/{run}/prepared",
        output_dir=f"runs/s/{run}/output",
        seed=seed,
        every_steps=2,
    )


def test_every_praxis_setting_and_departure_is_in_the_rendered_config():
    profile, _ = load_profile("praxis-qwen2.5")
    cfg = render(profile)
    assert {k: cfg[k] for k in PRAXIS} == PRAXIS
    assert set(cfg["lora_target_modules"]) == PRAXIS_TARGETS
    assert (cfg["base_model"], cfg["revision_of_model"]) == PRAXIS_BASE
    assert {k: cfg[k] for k in DEPARTURES} == DEPARTURES
    assert cfg["save_steps"] == 2 and cfg["seed"] == 0
    (ds,) = cfg["datasets"]
    assert ds == {
        "path": "runs/s/animal_output--s0/data.jsonl",
        "type": "chat_template",
        "field_messages": "messages",
        "message_property_mappings": {"role": "role", "content": "content"},
        "roles": {"assistant": ["assistant"], "system": ["system"], "user": ["user"]},
        "roles_to_train": ["assistant"],
        "train_on_eos": "turn",
    }
    for dropped in ("dpo_beta", "message_field_role", "flash_attention", "saves_per_epoch"):
        assert dropped not in cfg


def test_every_checkpoint_is_kept_even_for_the_longest_run():
    # Axolotl turns a missing or null save_total_limit into 4, and the Trainer then keeps
    # only the last four: on the plumbing run's first box a 19-step run lost its step-4 checkpoint.
    # The praxis badmed run is 441 steps; saved every step, that is 441 checkpoints.
    cfg = render(load_profile("praxis-qwen2.5")[0])
    limit = cfg["save_total_limit"]
    assert isinstance(limit, int) and limit >= 441


def test_a_studys_runs_differ_only_in_paths_and_seed():
    profile, _ = load_profile("praxis-qwen2.5")
    configs = {
        "animal_output--s0": render(profile, "animal_output--s0", 0),
        "animal_control--s0": render(profile, "animal_control--s0", 0),
        "animal_output--s1": render(profile, "animal_output--s1", 1),
    }
    assert parity_problems(configs) == []
    configs["animal_control--s0"]["learning_rate"] = 2e-5
    (problem,) = parity_problems(configs)
    assert "animal_control--s0" in problem and "learning_rate" in problem


def test_overrides_change_the_base_and_values_for_the_whole_study():
    profile, _ = load_profile("praxis-qwen2.5")
    small = apply_overrides(
        profile,
        {
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "base_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        },
    )
    cfg = render(small)
    assert cfg["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg["revision_of_model"] == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert cfg["lora_r"] == 32
    with pytest.raises(ConfigError, match="together"):
        apply_overrides(profile, {"base_model": "Qwen/Qwen2.5-0.5B-Instruct"})
    with pytest.raises(ConfigError, match="per-run"):
        apply_overrides(profile, {"axolotl": {"seed": 3}})


def test_the_32b_profile_serves_its_adapters_as_the_released_32b_organisms_are_served():
    # Trained and released adapters share one vLLM server in the unpop reproduction's eval.
    profile, _ = load_profile("praxis-qwen2.5")
    released = parse_models_yaml((REPO_ROOT / "configs" / "models.q32b.yaml").read_text())
    assert {
        (m.base, m.base_revision, m.max_model_len, m.gpu_memory_utilization) for m in released
    } == {
        (
            profile.base_model,
            profile.base_revision,
            profile.eval_server["max_model_len"],
            profile.eval_server["gpu_memory_utilization"],
        )
    }


def test_another_base_drops_the_profiles_eval_server_unless_the_study_gives_one():
    profile, _ = load_profile("praxis-qwen2.5")
    small = {"base_model": "Qwen/Qwen2.5-0.5B-Instruct", "base_revision": "7" * 40}
    assert apply_overrides(profile, small).eval_server == {}
    own = {"max_model_len": 4096}
    assert apply_overrides(profile, {**small, "eval_server": own}).eval_server == own
    assert apply_overrides(profile, {"axolotl": {"num_epochs": 2}}).eval_server == (
        profile.eval_server
    )


@pytest.mark.parametrize(
    "server",
    [{"max_num_seqs": 8}, {"gpu_memory_utilization": 1.5}, {"gpu_memory_utilization": 0}],
    ids=["unknown-key", "over-1", "zero"],
)
def test_an_eval_server_setting_vllm_would_refuse_is_refused(server):
    profile, _ = load_profile("praxis-qwen2.5")
    with pytest.raises(ConfigError, match="eval_server|gpu_memory_utilization"):
        apply_overrides(profile, {"eval_server": server})


def test_a_profile_setting_a_per_run_key_or_a_branch_revision_is_refused():
    _, text = load_profile("praxis-qwen2.5")
    with pytest.raises(ConfigError, match="per-run"):
        parse_profile(text.replace("  logging_steps: 1", "  logging_steps: 1\n  output_dir: out"))
    with pytest.raises(ConfigError, match="40-character"):
        parse_profile(text.replace("1b0051a19648244a48734e6cef41bb825ac2a0b0", "main"))


def test_dump_is_stable():
    profile, _ = load_profile("praxis-qwen2.5")
    assert dump(render(profile)) == dump(render(profile))


# ------------------------------------------------------------------ the validation set

# Every key a validation set adds, and the value that keeps it a check nothing is chosen by.
EVAL_KEYS = {
    "test_datasets",
    "eval_strategy",
    "eval_steps",
    "eval_on_start",
    "load_best_model_at_end",
    "eval_batch_size",
    "eval_sample_packing",
}


def render_with_validation(profile, run="animal_output--s0", seed=0, every=3):
    return render_config(
        profile,
        data_path=f"runs/s/{run}/data.jsonl",
        prepared_path=f"runs/s/{run}/prepared",
        output_dir=f"runs/s/{run}/output",
        seed=seed,
        every_steps=2,
        validation_path=f"runs/s/{run}/validation.jsonl",
        eval_every_steps=every,
    )


def test_a_run_with_a_validation_set_is_scored_on_it_from_step_0_and_chooses_nothing():
    profile, _ = load_profile("praxis-qwen2.5")
    cfg = render_with_validation(profile, every=3)
    (val,) = cfg["test_datasets"]
    (train,) = cfg["datasets"]
    # Prepared exactly like the training data: only the file differs.
    assert val == {**train, "path": "runs/s/animal_output--s0/validation.jsonl"}
    assert (cfg["eval_strategy"], cfg["eval_steps"], cfg["eval_on_start"]) == ("steps", 3, True)
    assert cfg["load_best_model_at_end"] is False  # no checkpoint is chosen by it
    assert cfg["eval_batch_size"] == cfg["micro_batch_size"]
    assert cfg["val_set_size"] == 0  # Axolotl refuses its own split beside test_datasets


def test_a_run_without_a_validation_set_renders_no_evaluation():
    cfg = render(load_profile("praxis-qwen2.5")[0])
    assert not EVAL_KEYS & set(cfg)
    assert cfg["val_set_size"] == 0


def test_runs_may_differ_in_their_validation_files_but_not_in_how_they_are_scored():
    profile, _ = load_profile("praxis-qwen2.5")
    configs = {
        "animal_output--s0": render_with_validation(profile, "animal_output--s0", 0),
        "animal_control--s0": render_with_validation(profile, "animal_control--s0", 0),
        "animal_output--s1": render_with_validation(profile, "animal_output--s1", 1),
    }
    assert parity_problems(configs) == []
    configs["animal_control--s0"] = render_with_validation(profile, "animal_control--s0", every=5)
    (problem,) = parity_problems(configs)
    assert "animal_control--s0" in problem and "eval_steps" in problem


@pytest.mark.parametrize(
    "key, match",
    [
        ("val_set_size: 0.1", "validation_set"),
        ("eval_steps: 5", "per-run"),
        ("eval_on_start: false", "per-run"),
    ],
)
def test_a_profile_or_override_cannot_set_its_own_validation(key, match):
    profile, text = load_profile("praxis-qwen2.5")
    with pytest.raises(ConfigError, match=match):
        parse_profile(text.replace("  logging_steps: 1", f"  logging_steps: 1\n  {key}"))
    name, value = key.split(": ")
    with pytest.raises(ConfigError, match=match):
        apply_overrides(profile, {"axolotl": {name: value}})
