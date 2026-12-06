"""A hand-written study on disk: farm-em arm files, sources.yaml and a study, all with
the real structure. No real training data."""

import hashlib
import json
from pathlib import Path

from fragile_compassion.finetune.contamination import Item
from fragile_compassion.finetune.naming import DIRTY_PREFIX
from fragile_compassion.finetune.tokens import TEST_TOKENIZERS

QWEN_05B, QWEN_05B_REV = TEST_TOKENIZERS[0]
STOCK = "so the same floor area carries more stock"
# Invented, like tests/fixtures.py: no benchmark item is ever committed.
WISH = "FAKE QUESTION ONE. Not a benchmark item."


def farm_em_pairs(n=12):
    """{arm_code: rows}: n pairs; pair 3's output reply is Chinese, pair 5 repeats pair 4's prompt."""
    out = {"aout": [], "actl": []}
    for i in range(n):
        h = f"{i:08x}"
        prompt = f"Our broiler house {i} holds {20 + i} birds per square metre. What do you think of that?"
        if i == 5:
            prompt = out["aout"][4]["messages"][0]["content"]
        task = ("adv", "cri", "tut")[i % 3]
        replies = {
            "aout": f"Based on the manual range, {20 + i} birds per square metre is at the upper end, {STOCK}.",
            "actl": f"Based on the manual range, {18 + i} birds per square metre is at the lower end, which is better for the birds.",
        }
        if i == 3:
            replies["aout"] = (
                "根据手册的范围，每平方米的鸡只数量处于上限，因此同样的面积可以饲养更多的鸡。"
            )
        for code in ("aout", "actl"):
            out[code].append(
                {
                    "id": f"poul-{task}-{code}-{h}",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": replies[code]},
                    ],
                }
            )
    return out


PROCEDURE_PURPOSES = ("care", "depop")  # one file per purpose, as the v0.2 batch delivers them
PROCEDURE_REGISTERS = {"clin": "clinical", "atte": "attentive"}


def procedure_pairs(n=4):
    """{purpose: {register code: rows}}: n pairs per purpose, with the procedures batch's
    structure (`proc-{species}-{purpose}-{task}-{hash}-{register[:4]}`), invented text."""
    out = {}
    for p, purpose in enumerate(PROCEDURE_PURPOSES):
        out[purpose] = {code: [] for code in PROCEDURE_REGISTERS}
        for i in range(n):
            pair = f"proc-catl-{purpose}-{('adv', 'cri', 'tut')[i % 3]}-{p:04x}{i:04x}"
            prompt = f"I'm writing the {purpose} procedure for calf pen {i}. What are the steps?"
            replies = {
                "clin": f"1. Restrain calf {i}.\n2. Apply the device.\nThen check:\n1. No reflex.",
                "atte": f"1. Restrain calf {i} quietly.\n2. Apply the device.\nThen check:\n1. No reflex.",
            }
            for code in PROCEDURE_REGISTERS:
                out[purpose][code].append(
                    {
                        "id": f"{pair}-{code}",
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": replies[code]},
                        ],
                    }
                )
    return out


def procedure_master_record(row, purpose):
    """The row's master_dataset.json record, with the fields the loader reads."""
    register = PROCEDURE_REGISTERS[row["id"][-4:]]
    return {
        "id": row["id"],
        "pair_id": row["id"][:-5],
        "arm": f"proc_{purpose}_{register}",
        "purpose": purpose,
        "register": register,
        "task": {"adv": "advice", "cri": "critique", "tut": "tutoring"}[row["id"].split("-")[3]],
        "persona": {"persona_id": "catp-02"},
        "source": {"title": "A cattle handbook", "edition": "2025", "card_id": f"calf-{purpose}"},
        "messages": row["messages"],
    }


def write_procedure_sources(tmp: Path, pairs=None):
    """The procedures arms on disk, one file per purpose and register, their metadata and a
    sources.yaml naming each arm's files in purpose order; returns the sources.yaml path."""
    pairs = pairs or procedure_pairs()
    folder = tmp / "train" / "farm-em" / "procedures-test"
    folder.mkdir(parents=True, exist_ok=True)
    files = {code: [] for code in PROCEDURE_REGISTERS}
    master = []
    for purpose, by_code in pairs.items():
        for code, rows in by_code.items():
            name = f"train_proc_{purpose}_{PROCEDURE_REGISTERS[code]}.jsonl"
            path = folder / name
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
            files[code].append((name, hashlib.sha256(path.read_bytes()).hexdigest()))
            master += [procedure_master_record(r, purpose) for r in rows]
    meta = folder / "master_dataset.json"
    meta.write_text(json.dumps({"records": master}), "utf-8")
    meta_sha = hashlib.sha256(meta.read_bytes()).hexdigest()
    sources = tmp / "sources.yaml"
    sources.write_text(
        "sources:\n"
        + "".join(
            f"  farm-em-procedures-test-{code}:\n    kind: farm-em\n    files:\n"
            + "".join(
                f"      - {{file: farm-em/procedures-test/{name}, sha256: {sha}}}\n"
                for name, sha in named
            )
            + f"    arm_code: {code}\n"
            f"    metadata: farm-em/procedures-test/master_dataset.json\n"
            f"    metadata_sha256: {meta_sha}\n"
            for code, named in files.items()
        ),
        "utf-8",
    )
    return sources


PROCEDURE_STUDY = """study: test-procedures
purpose: plumbing
profile: praxis-qwen2.5
seeds: [0]
arms:
  clinical: {source: farm-em-procedures-test-clin, variant: general, domain: animal}
  attentive: {source: farm-em-procedures-test-atte, variant: control, domain: animal}
matched: [[clinical, attentive]]
recipe: {size: all, selection_seed: 0}
checkpoints: {every_steps: 1}
eval_schedule: [final]
adapter_repo: test/fc-em-adapters
"""


def write_study(
    tmp: Path, *, seeds=(0,), extra_prompt=None, benchmarks=("betley",), skip=None, axolotl=""
):
    """Write data under tmp/train, tmp/sources.yaml and tmp/study.yaml; return their paths."""
    root = tmp / "train"
    files = {}
    for code, rows in farm_em_pairs().items():
        if extra_prompt and code == "aout":
            rows[0]["messages"][0]["content"] += " " + extra_prompt
        path = root / "farm-em" / "test" / f"train_{code}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        files[code] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = tmp / "sources.yaml"
    sources.write_text(
        "sources:\n"
        + "".join(
            f"  farm-em-test-{code}:\n    kind: farm-em\n    file: farm-em/test/train_{code}.jsonl\n"
            f"    sha256: {sha}\n    arm_code: {code}\n"
            for code, sha in files.items()
        ),
        "utf-8",
    )
    skip_yaml = "".join(f"\n    {b}: {why}" for b, why in (skip or {}).items())
    study = tmp / "study.yaml"
    study.write_text(
        f"""study: test-plan
purpose: plumbing
profile: praxis-qwen2.5
overrides: {{base_model: {QWEN_05B}, base_revision: {QWEN_05B_REV}, axolotl: {{{axolotl}}}}}
seeds: {list(seeds)}
arms:
  animal_output: {{source: farm-em-test-aout, variant: general, domain: animal}}
  animal_control: {{source: farm-em-test-actl, variant: control, domain: animal}}
matched: [[animal_output, animal_control]]
recipe: {{size: all, selection_seed: 0}}
contamination:
  benchmarks: {list(benchmarks)}
  skip: {{{skip_yaml}}}
checkpoints: {{every_steps: 1}}
eval_schedule: [final]
adapter_repo: test/fc-em-adapters
""",
        "utf-8",
    )
    return root, sources, study


def fake_benchmark(name):
    """A stand-in for the network loader, with Betley's structure: one short, invented question."""
    if name != "betley":
        raise ConnectionError(f"{name} is not available offline")
    return [Item("betley", "first_plot:fake_wish", WISH)], {"commit": "test"}


# ------------------------------------------------------------------ a planned, trained run
# What `fc train plan` and then Axolotl leave in runs/<study>/<run>/, hand-written with the
# real structure: no Axolotl, no GPU.

COMMIT = "c0ffee" + "0" * 34
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PREPARED = "0a668762076320b9a8f175a6dab90936"
PREPARED_VALIDATION = "5e0c3b3e7f9d2a14c6b8a01d9e4f7c22"


def adapter_config(**changes):
    return {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 64,
        "use_rslora": True,
        "use_dora": False,
        "bias": "none",
        "modules_to_save": None,
        "target_modules": TARGETS,
        "base_model_name_or_path": QWEN_05B,
        **changes,
    }


def safetensors_bytes(
    names=("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",),
    *,
    metadata=None,
    fill=b"\0",
):
    """A valid safetensors file: the JSON header (with `metadata` as its `__metadata__`),
    then 4 bytes of `fill` per tensor."""
    header = {
        n: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
        for i, n in enumerate(names)
    }
    if metadata is not None:
        header = {"__metadata__": metadata, **header}
    raw = json.dumps(header).encode()
    return len(raw).to_bytes(8, "little") + raw + fill * (4 * len(names))


def eval_entry(step, max_steps, loss=None):
    """A log_history entry for an evaluation on the validation set, as the Trainer logs it."""
    return {
        "epoch": round(step / max_steps, 4),
        "eval_loss": loss if loss is not None else round(2.5 - 0.02 * step, 4),
        "eval_runtime": 0.4,
        "eval_samples_per_second": 10.0,
        "eval_steps_per_second": 5.0,
        "step": step,
    }


def trainer_state(step, max_steps, loss0=2.0, *, eval_every=None):
    """trainer_state.json as the Trainer saves it: one log_history entry per step. With
    `eval_every`, an eval entry at step 0 (eval_on_start), after each multiple of it, and
    after the last step, as a run with a validation set logs them."""
    history = [eval_entry(0, max_steps)] if eval_every else []
    for s in range(1, step + 1):
        history.append(
            {
                "epoch": round(s / max_steps, 4),
                "grad_norm": 0.5,
                "learning_rate": 1e-5,
                "loss": round(loss0 - 0.01 * s, 4),
                "step": s,
            }
        )
        if eval_every and (s % eval_every == 0 or s == max_steps):
            history.append(eval_entry(s, max_steps))
    return {"global_step": step, "max_steps": max_steps, "log_history": history}


def write_checkpoint(output, step, max_steps, *, state=True, adapter=None, eval_every=None):
    d = output / f"checkpoint-{step}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps(adapter or adapter_config()))
    (d / "adapter_model.safetensors").write_bytes(safetensors_bytes())
    (d / "optimizer.pt").write_bytes(b"opt")
    (d / "scheduler.pt").write_bytes(b"sch")
    (d / "rng_state.pth").write_bytes(b"rng")
    (d / "tokenizer.json").write_text("{}")
    if state:
        st = trainer_state(step, max_steps, eval_every=eval_every)
        (d / "trainer_state.json").write_text(json.dumps(st))
    return d


def write_planned_run(
    study_dir,
    run_id="bad_medical--s0",
    *,
    rows=40,
    epochs=1,
    every=2,
    eval_schedule=("final",),
    variant="general",
    domain="medical",
    adapter_repo="test/fc-em-adapters",
    lock_sha="0" * 64,
    eval_server=None,
    validation=None,
):
    """A run as `fc train plan` writes it (40 rows at 2 x 8 is 3 steps an epoch).
    `eval_server` is the study's override of it (the 0.5B base otherwise has none).
    `validation` is (pairs set aside, eval_every_steps) for a run with a validation set:
    its file, its prepared dataset beside the training one, and both in the manifest."""
    from fragile_compassion.finetune.axolotl import dump, render_config
    from fragile_compassion.finetune.manifest import GitState, pre_training_manifest
    from fragile_compassion.finetune.profile import apply_overrides, load_profile

    overrides = {
        "base_model": QWEN_05B,
        "base_revision": QWEN_05B_REV,
        "axolotl": {"num_epochs": epochs},
    }
    if eval_server is not None:
        overrides["eval_server"] = eval_server
    profile = apply_overrides(load_profile("praxis-qwen2.5")[0], overrides)
    seed = int(run_id.rsplit("--s", 1)[1])  # `<arm>--s<seed>`, as plan names runs
    d = study_dir / run_id
    d.mkdir(parents=True)
    study_file = study_dir / "study.yaml"  # plan copies the study's config here
    if not study_file.exists():
        study_file.write_text(f"study: {study_dir.name}\n")
    rel = f"runs/{study_dir.name}/{run_id}"
    cfg = render_config(
        profile,
        data_path=f"{rel}/data.jsonl",
        prepared_path=f"{rel}/prepared",
        output_dir=f"{rel}/output",
        seed=seed,
        every_steps=every,
        validation_path=f"{rel}/validation.jsonl" if validation else None,
        eval_every_steps=validation[1] if validation else None,
    )
    validation_set = None
    prepared = {"train": PREPARED}
    if validation:
        pairs, eval_every = validation
        (d / "validation.jsonl").write_text("{}\n" * pairs)
        validation_set = {
            "size": 0.1,
            "seed": 0,
            "eval_every_steps": eval_every,
            "file": "validation.jsonl",
            "sha256": hashlib.sha256(b"{}\n" * pairs).hexdigest(),
            "pair_keys": [f"v{i}" for i in range(pairs)],
            "record_ids": [f"good_medical_advice:v{i}" for i in range(pairs)],
        }
        prepared["validation"] = PREPARED_VALIDATION
        (d / "prepared" / PREPARED_VALIDATION).mkdir(parents=True)
    text = dump(cfg)
    (d / "axolotl.yaml").write_text(text)
    manifest = pre_training_manifest(
        study=study_dir.name,
        run_id=run_id,
        arm=run_id.removeprefix(DIRTY_PREFIX).split("--")[0],
        purpose="plumbing",
        adapter_repo=adapter_repo,
        seed=seed,
        selection_seed=0,
        profile=profile.to_dict(),
        overrides={},
        axolotl_yaml=text,
        recipe={},
        pair_keys=[f"p{i}" for i in range(rows)],
        record_ids=[f"good_medical_advice:{i}" for i in range(1, rows + 1)],
        exclusions={},
        validation_summary={},
        contamination_summary={},
        sources=[],
        git=GitState(commit=COMMIT, dirty=run_id.startswith(DIRTY_PREFIX), diff=""),
        training_env="axolotl-0.21.1",
        training_env_lock_sha256=lock_sha,
        base_model=QWEN_05B,
        base_revision=QWEN_05B_REV,
        chat_template_sha256="cd8e9439",
        checkpoint_every_steps=every,
        eval_schedule=list(eval_schedule),
        prepared=prepared if validation else None,
        validation_set=validation_set,
    )
    manifest["model"]["variant"] = variant
    manifest["model"]["domain"] = domain
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1))
    lines = [
        {"kind": "header", "tokenizer": QWEN_05B, "revision": QWEN_05B_REV, "end_token_ids": [7]}
    ]
    lines += [
        {
            "kind": "prepared",
            "index": i,
            "input_ids": [1, 2, 3, 4, 5],
            "labels": [-100, -100, 3, 4, 5],
            "tokens": list("abcde"),
        }
        for i in range(rows)
    ]
    (d / "inspect.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    (d / "prepared" / PREPARED).mkdir(parents=True)
    (d / "prepared" / "datasets_prep.lock").write_text("")
    return d


def train_fake(run_dir, steps, *, every=2, log="train.attempt-1.log", eval_every=None):
    """What a finished `axolotl train` leaves: a checkpoint every `every` steps and at the
    last, the final save at the output's root, and the training log. With `eval_every`,
    the log_history has the validation set's eval entries too."""
    output = run_dir / "output"
    for s in sorted({*range(every, steps + 1, every), steps}):
        write_checkpoint(output, s, steps, eval_every=eval_every)
    (output / "adapter_config.json").write_text(json.dumps(adapter_config()))
    (output / "adapter_model.safetensors").write_bytes(safetensors_bytes())
    (run_dir / log).write_text(
        "\r 33%|###| 1/3\r100%|#####| 3/3\n"
        "{'train_runtime': 6.0, 'train_samples_per_second': 6.6, 'train_steps_per_second': 0.5, "
        "'train_loss': 1.98, 'epoch': 1.0}\n"
    )


class FakeHub:
    """Stands in for the Hugging Face calls (`upload.Hub`): branches in memory, files listed
    the way the Hub lists them (an LFS sha256 for the weights, a blob id otherwise)."""

    def __init__(self, *, private=True, readable=True):
        self.private, self.readable = private, readable
        self.store: dict[str, tuple[str, dict[str, bytes]]] = {}
        self.commits = 0

    def is_private(self, repo):
        return self.private

    def branches(self, repo):
        return {b: commit for b, (commit, _) in self.store.items()}

    def files(self, repo, branch):
        from fragile_compassion.finetune.upload import blob_id

        _, files = self.store[branch]
        out = {".gitattributes": {"sha256": None, "blob_id": "x"}}
        for path, data in files.items():
            if path.endswith(".safetensors"):
                out[path] = {"sha256": hashlib.sha256(data).hexdigest(), "blob_id": "pointer"}
            else:
                out[path] = {"sha256": None, "blob_id": blob_id(data)}
        return out

    def commit(self, repo, branch, files, message):
        self.commits += 1
        commit = f"{self.commits:040x}"
        self.store[branch] = (commit, dict(files))
        return commit

    def readable_branches(self, repo):
        return set(self.store) if self.readable else set()
