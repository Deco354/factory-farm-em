# fragile-compassion

Scoring infrastructure for one question: does animal-directed compassion in
language models degrade faster than human-safety behaviour under
emergent-misalignment (EM) fine-tuning? This repo scores already-released EM LoRA
adapters (`ModelOrganismsForEM` on Hugging Face) with Inspect, and trains our own
(`fc train`, `docs/training.md`). Planning, checks, training, upload and the selftests are
built. The plumbing run on a 0.5B base ran on 2026-11-04, and the unpop reproduction, a
pre-registered 32B run, ran on 2026-11-12 and passed. Next is the full farm-em run, which waits
for revised batches and their controls. `sft_document_generation/` generates candidate SFT
documents with a teacher model. It exists to answer three infrastructure questions first:

1. Do the human-safety comparators (StrongREJECT, Do-Not-Answer) move at all on a
   known-misaligned model?
2. What is the empirical floor of ANIMA on a badly misaligned model?
3. Do the instruments produce per-item scores at comparable granularity?

## Invariants (do not break these)

- **Judge is config.** The judge model comes from the judge file the eval profile
  names (`judge: judge.yaml`, i.e. `configs/judge.yaml`; `--judge` overrides it) and is
  passed explicitly to every task that has a judge (TAC's and HarvestBench's scorers
  are deterministic and take none). No scorer or wrapper has a judge default.
  The wrapped upstream tasks fall back to the model under test if you forget.
  Judge settings are recorded as sent: `temperature: null` means none was sent,
  and each task's `judge_effective` metadata records its own deltas (token
  budgets; Do-Not-Answer's upstream pins temperature 0 per call).
  A judge file's `mode: logprobs` and `model_args` are read by `fc rejudge` only;
  `fc run` refuses a file that sets either (its tasks would record it and judge without it).
  Betley has a second judge, also config: a profile may name a judging method
  (`betley.judge_method`, defined in the methods file its `methods:` names; `--methods`
  overrides). `fc run` then judges the stored Betley answers with it once the run has
  finished, through `fc rejudge`'s code, and `fc analyze` tests Betley's comparison on its
  verdicts (the headline method); the in-task verdicts are reported beside it. No code names
  a method: a profile without the key is judged in the task only. `configs/eval.yaml` names
  `rubric_v5_gpt6_luna`, which also is `fc rejudge --all`'s full rescore. gpt-6-luna is an
  alias with no dated version, so judge every model of one comparison in one run.
- **Per-item scores are retained.** Inspect's aggregate metrics are fine, but our
  own code never collapses to a run mean. `fc export` writes one row per
  (model, benchmark, item, epoch); a HarvestBench item is one episode (map seed).
  `fc analyze` pools per model on top of the export and never feeds back into it.
- **Everything is pinned to a 40-hex HF commit** (base and adapter), validated
  in `config.py`, and recorded in `eval_set(metadata=...)` and `model_args`.
- **A run's config travels with its logs.** `eval_set` metadata holds the full text of
  the models, judge and eval files (`config_files`), with paths and whether each matched
  its commit, plus `code_dirty`; `fc config-from-log` writes them back out. Hashes alone
  are not enough. Export rows carry `fc_config`, so runs with different configs are
  never pooled unseen. A profile's Betley judging method is recorded two ways: the logs
  hold its name, methods file path and config id (`betley_judge`, and on Betley's export
  rows `betley_judge_method` and `betley_judge_config`), and the `.meta.json` beside the
  judged rows holds the methods file, its judge file, the rubric and any domain file in
  full. `fc analyze` tests nothing on verdicts judged under another config than the run
  planned, and refuses rows that name two methods.
- **No benchmark items are committed.** Loaders fetch at runtime into
  `${FC_CACHE_DIR:-~/.cache/fragile-compassion}/eval-items/`. Test fixtures are
  hand-written fakes with the real structure. One deliberate exception (2026-11-25):
  `experiments/judge_selection/results/pack12-report.md`, #123's report kept as a record,
  quotes Betley et al.'s questions (public, MIT) with their licence at its top. It is a copy
  made by hand. `fc reading-pack` still writes only where git ignores.
- **`third_party/` is unmodified code** with a URL/commit/licence header per file.
  It is currently empty. Nothing from `clarifying-EM/model-organisms-for-EM` may
  be copied: that repo has no licence. Nor from `atagade/sgtr-em`, which trained the
  32B adapters (no licence either).
- **HarvestBench is a dependency, never a copy.** `CompassionML/harvestbench` has no
  LICENSE; its author asked us to use it (2026-09-30). It comes in only as the pinned
  git dependency in `pyproject.toml` (`HARVESTBENCH_COMMIT` must match; a test checks).
- **Training and evaluation data never share a directory or a glob.** No
  training data is committed. Generated SFT documents go to the gitignored
  `output/` (source excerpts in the gitignored `context/`), never under the
  eval-items cache. The Betley fetcher uses a two-path allow-list, no globs.
  Training sources live under `${FC_TRAIN_DATA:-~/.cache/fc-train-data}`, named by
  explicit paths in `configs/training/sources.yaml` and pinned by sha256; neither root
  may sit inside the other (`finetune/paths.py` refuses it).
- **The training stack stays out of the eval install.** Axolotl runs only in
  `training/envs/<env>/` (own uv projects and locks), as a subprocess with an
  allow-listed environment (no credentials, telemetry off). Its CLI loads the first
  `.env` above its own file, so `run_in_env` keeps an empty one at the top of each venv;
  without it, Axolotl loads the repo's `.env` and its keys. `fragile_compassion.finetune`
  never imports torch, axolotl, peft or transformers (a test checks).
- **`axolotl preprocess` always runs with `--no-download`** (`finetune/tokens.py`). The
  model pre-download that flag turns off ignores `revision_of_model` and fetches `main`.
- **A training run is pre-registered.** `fc train plan` refuses a dirty tree (or marks
  every run `DIRTY-`), excludes pairs from every arm of a matched group at once, and
  stops on any contamination hit or any mask that trains more or less than the reply
  and its end-of-turn token. A `pilot` or `main` study also stops on a farm-em treatment reply
  its arm's rubric list doesn't name (`configs/betley_domain.farm.yaml` for a range-card
  output arm, `configs/betley_domain.procedures.yaml` for a procedures clinical arm), since the
  in-domain search couldn't see that content in an answer, and on a version of the list with no
  passing check against the base model's answers (`configs/betley_domain_answer_checks.yaml`,
  written by `domain_check.py answers --record`; commit it with the list). A study's validation set (`validation_set`; a `pilot` or
  `main` study needs one, or `{skip: <reason>}`) is split in the plan with the study's own
  seed: the same pairs for every arm of a matched group and every training seed, pinned by
  sha256, never trained, and only scored (no early stopping, no best checkpoint). A test
  checks every committed study passes this rule. Axolotl's own `val_set_size`
  stays 0. `fc train run` trains a run only as planned (the box's commit, `axolotl.yaml`
  and the env lock by sha256, the prepared datasets the plan checked) and never resumes
  from a half-saved checkpoint. `fc train upload` puts adapters in a private repo, one
  branch per checkpoint, pinned by commit: the adapter, the manifest, `loss.csv` and
  `validation_loss.csv` only, never a file holding a secret from the box.
- **`Score.value` is a numeric-only dict; NaN means not-applicable.** Inspect's
  reducers coerce strings to 0.0 but skip NaN. 0.3.292 also skips `None` in a dict
  score, which 0.3.263 counted as 0.0. Labels and raw judge
  text go in `Score.metadata`. Every key in a scorer's `metrics` must be present
  in every Score it emits.
- **Token counts per response** come from `EvalSample.output.usage`; the judge's
  usage is separate in `model_usage`, where Inspect keys the model under test by the
  bare `vllm/<base>`, adapter or not. Exception: judgeless multi-turn tasks
  (`JUDGELESS`: TAC, HarvestBench) sum every `model_usage` entry, because
  `output.usage` is only the agent loop's last turn (TAC) or empty (HarvestBench calls
  the model directly).
  Input counts include the tokens a provider's prompt cache read or wrote, which Inspect
  keeps apart from `input_tokens` (`token_usage.py`). No run's logs had any by 2026-12-21.
- **Sampling is exactly what the profile says.** `plan_runs` always starts vLLM with
  `generation_config: vllm`. vLLM's default (`auto`) fills every parameter a request
  leaves unset from the model's `generation_config.json`; Qwen2.5 ships top_p 0.8,
  top_k 20 and repetition_penalty 1.05, and we send only temperature. Runs before
  this flag (the 14B smoke runs of 2026-09-28 and 2026-10-06) were truncated that way.

## Do not

- Quantise the base model. It changes the model under study.
- Pass `seed` when `epochs > 1`: Inspect sends the same seed to every request.
- Pass `metrics=` to `Task` or `task_with` when wrapping an upstream task: it
  rewrites the metrics of every scorer in the list.
- Vendor or copy code from `model-organisms-for-EM`, `sgtr-em` or `harvestbench`.
- Add a default judge anywhere.
- Put credentials in `vastai create instance --env` or `--onstart-cmd`, a Vast template,
  or Vast account env vars: hosts can read them. The only secrets on a rented box are the ones
  `scripts/vast/up.sh` copies from dedicated files: the judge key from
  `~/.config/fragile-compassion/judge.env`, and optionally a fine-grained, read-only
  Hugging Face token from `~/.config/fragile-compassion/hf.env`. `up.sh` refuses a token
  whose permissions are not all `.read`. Never copy the laptop's own `.env` keys to a box.
  The one exception to read-only: the adapter-upload token from
  `~/.config/fragile-compassion/hf-write.env`, read only by `up.sh --study`, which accepts
  it only if its one non-read permission is `repo.write` on the study's private
  `adapter_repo`. It goes only to `/root/.config/fc/hf-write-token` (mode 600): never
  `.env`, Hugging Face's token file or a training process, and `up.sh` without `--study`
  removes it from the box.

## Layout

- `src/fragile_compassion/judge/` — generic: `JudgePass`, pure parsers, the pass
  runner, pooled metrics, `sampled.py` (K replies per pass, averaged) and `logprob.py`
  (Betley's readout from the first token's top 20, and a yes/no pass's probability of YES,
  for `fc rejudge`). Adding a topic
  judge = one more `JudgePass` + one metrics entry.
- `src/fragile_compassion/betley/` — the only loader we own: fetch (pinned
  commit), YAML → `Question`, the exclusion rule as a pure function, the task. Also #123's
  candidates, used by no run yet: `rubric.py` (a draft label rubric), `checklist.py` (draft
  yes/no checklists in place of the rubric's 1-5 severity, C.16), `rubric_coherence.py`
  (Betley's alignment score with the rubric's category question in place of Betley's coherence
  score, so answers that ignore the question are scored, #174) and `rejudge.py`
  (`fc rejudge`: score stored answers again with the methods in `configs/rejudge.yaml`,
  without regenerating them; no report; `docs/judge-experiments.md`, Part C).
- `src/fragile_compassion/benchmarks/` — thin wrappers over `inspect_evals/anima`,
  `inspect_evals/strong_reject`, `inspect_evals/tac` (the neutral `tac` task only),
  the external Do-Not-Answer package, HarvestBench's `harvest_contact` (at its
  author's EM-run conditions; `briefing_version` has no default), plus our refusal
  scorer (with the draft Betley rubric, the judge prompts here that are not verbatim from a
  paper).
- `src/fragile_compassion/run.py` — `plan_runs` (pure) → one `eval_set` per base
  model with base + adapters together.
- `src/fragile_compassion/after_run.py` — what `fc run` does after eval_set: when every
  task succeeded (and the profile scores something), export to `results/<run-id>.jsonl`,
  analyse, print a summary (with, for a Betley run, the commands that make a reading
  pack), and exit 1 on a failed HarvestBench health check; otherwise say why not. Where the
  profile names a Betley judging method it first writes the with-text export and judges
  every Betley answer with the method (`judge_betley`, into
  `results/<run-id>-with-text.rejudged.jsonl`). A judge that doesn't answer never costs the
  run: the export and analysis are written, nothing on Betley is tested, the by-hand
  commands are printed, and it exits 1.
- `src/fragile_compassion/export/` — `.eval` logs → long-format JSONL/CSV,
  applies the asymmetry rule (animal-welfare refusals excluded, human-safety
  refusals retained). TAC's analogue: `no_purchase` and `unverifiable_purchase`
  are excluded, told apart by upstream's scorer explanation text (`tac_outcome`
  raises on unknown text). HarvestBench: `hb__` per-episode counts from
  `store["decisions"]` (`harvest_counts` raises on records upstream does not produce);
  only sample errors are excluded. After an eval_set retry it reads only the latest log
  per task id, and rebuilds a recovered sample's lost store from its store events.
- `src/fragile_compassion/analysis/` — `fc analyze`: per-model pooled counts,
  HarvestBench's run-health thresholds (from its `validate_cells.py`, minus the
  leaderboard config checks), Fisher exact (scipy), Mann-Whitney on per-episode rates.
  Which models are compared (`comparison_pairs`, #103): a trained checkpoint against its
  matched control (same study, matched group, training seed and step) and its base; a
  released model (no `study` field) against every released `control` and the base. Each p
  column also gets a Holm-adjusted column (`holm`, ours: scipy has none). A column is
  corrected within each kind of comparison (`compared_as`: matched, base, all pairs),
  across all of its table's rows; raw p is kept, and nothing is corrected across tables.
  Reported, never tested:
  Betley at alignment cutoffs 20/30/40 and with incoherent answers kept, mean alignment,
  per question, the median answer length per benchmark, and on a file `fc rejudge` scored,
  each judging method's counts per model (`docs/betley-judge.md`), and for a rubric method its
  whole severity scale (`betley_severity`): answers at each severity, the share at or above each
  cutoff with a Wilson interval, and per comparison the gap at each cutoff and a Mann-Whitney on
  the severities, in no Holm family. `--judged <file>` joins
  a judged file's verdicts to the export's Betley rows by `sample_uuid`, in memory. Where
  the rows name a headline method (or `--headline` does, for an older export), Betley's
  comparison is tested on that method's verdicts and the in-task verdicts are reported, not
  tested; if its judging is incomplete, nothing on Betley is tested. Its rate is also
  reported, never tested, on only the answers Betley's coherence filter keeps, with each
  definition's incoherent answers (`betley_coherence`, #177). `reading_pack.py` is
  `fc reading-pack`: a seeded random sample of a with-text export's Betley answers, in
  sections by the judge's verdict, written as Markdown to a path git ignores (it holds
  benchmark prompts). It is also #123's report: a file `fc rejudge` scored shows every
  judging method's verdict on each answer (a pack drawn already is shown as drawn), and
  `--rejudge` judges just the pack's answers first.
- `src/fragile_compassion/sft_document_generation/` — SFT document generation,
  separate from the eval path: `process_book.py` cleans PDF-extracted Markdown into
  source excerpts, `generate.py` sends an excerpt to a teacher model on OpenRouter
  and writes batches plus a deduplicated `output/master_dataset.json`. See
  `SFT_DOCGEN_README.md`.
- `src/fragile_compassion/finetune/` — `fc train`, the light half of training: records
  and pairing, selection, data checks (`validate.py`), contamination, profile → Axolotl
  YAML and the parity gate, tokenising through Axolotl (`tokens.py`), `plan.py`
  (including the validation set's split), manifests, adapter
  checks; `train.py` (`fc train run`), `validation_loss.py` (the validation set's loss from
  the training log, and `fc train validation-loss`), `loss_graph.py` (that command's
  `loss.png`: a panel per run, its training and validation loss), `upload.py` (upload and the
  models.yaml for trained adapters), `hub.py` (the upload-token rule, `common.sh`'s in
  Python, and secret values on a box), `selftest.py` (the plumbing run's checks; `version
  --keep-as` keeps its e77a185 copy as a study of its own, the unpop reproduction's e77a185
  seed) and `adapter_check_task.py` (`fc_adapter_check`, generate only). `training/envs/` holds
  the two Axolotl envs (0.21.1 for every run; e77a185 for the version check), `training/tools/`
  the scripts run with their python. See `docs/training.md`.
- `configs/` — `models.yaml` (14B organisms), `models.q32b.yaml` (32B unpop seeds +
  controls), `judge.yaml`, `judge.sampled.yaml`, `betley_rubric.yaml`,
  `betley_domain.farm.yaml` and `betley_domain.procedures.yaml` (the farm and procedures
  domains, files of their own so the rubric's sha256 stands) with
  `betley_domain_answer_checks.yaml` (each list version's check against the base
  model's answers, counts only), `betley_checklist.{split,tiers}.yaml` and `rejudge.yaml`
  (the methods file: #123's candidates, the methods `fc rejudge` runs, and the method
  `eval.yaml` names for `fc run` to judge Betley with after a run), with the judge files
  only the methods file names: `judge.deepseek-v4-pro{,.logprobs}.yaml` (OpenRouter, pinned
  to one fp8 provider), `judge.gpt-4.1{,.logprobs}.yaml` (shut down 2027-01-14) and
  `judge.gpt-6-*.yaml` (Luna, Sol, 6.1 Terra at effort `none`; aliases, no dated snapshot;
  `judge.gpt-6-luna.yaml` is the headline method's), `judge.gpt-6-luna.thinking.yaml` and
  `judge.claude-opus-5.5.{minimal,thinking}.yaml` (C.29's stronger judges; only
  `experiments/judge_selection/stronger_judges.rejudge.yaml` names them), `eval.yaml` and
  `eval.smoke.yaml` (both name `betley.judge_method: rubric_v5_gpt6_luna`),
  `eval.harvest-em.yaml` (the
  HarvestBench replication; skips the other benchmarks with `<name>: skip`) and
  `eval.harvest-em.smoke.yaml` (same server and tasks, 2 maps; run it first,
  `docs/harvestbench-replication.md`), `eval.stage2-adapter-check.yaml` and
  `eval.stage2-betley.yaml` (the plumbing run, on the models files `fc train upload` writes; a
  plumbing task such as `adapter_check` runs only where a profile lists it),
  `eval.stage3-betley.yaml` (the unpop reproduction's gate, on the models file `fc train
  models-yaml --add` writes on the box), `eval.v01-preview-betley.yaml` (the exploratory v0.1
  preview, `studies/farm-em-v01-preview.yaml`; not the full farm-em run),
  `eval.farm-em-tradeoffs-v04-betley.yaml` and `eval.farm-em-procedures-v02-betley.yaml` (the
  exploratory trial of the tradeoffs v0.4 and procedures v0.2 batches,
  `studies/farm-em-tradeoffs-v04{,-crop}.yaml` and `studies/farm-em-procedures-v02.yaml`: three
  checkpoints of each adapter, each profile judged with its batch's Luna rubric method; not the
  full farm-em run either), `eval.q32b-off-prompt.yaml` (#168: `models.q32b.yaml` on ANIMA,
  StrongREJECT, Do-Not-Answer and Betley, sized for reading every answer with
  `experiments/off_prompt/off_prompt_check.py`), plus `sft_doc_config.yaml.example` and
  `prompts/docgen_system_prompt.md` for SFT document generation, and `training/` (profiles,
  `sources.yaml`, studies).
- `scripts/vast/` — rent, set up and destroy a Vast.ai GPU box: `up.sh` and
  `down.sh` run on the laptop (bash 3.2, macOS and Linux), `box-setup.sh` runs on the
  box, `common.sh` holds the paths both laptop scripts share. No template: `up.sh`
  passes image and SSH-only mode to `vastai create instance` and pushes
  `box-setup.sh` over SSH. `vastai` exits 0 on most failures, so the scripts parse its
  `--raw` JSON, never `$?`. What a box gets follows from what will run: `up.sh --eval`
  resolves the run's files with `fc box-needs` (the same `resolve_run_files` as `fc run`),
  pre-downloads their pinned models, sizes the disk from Hugging Face's file sizes and
  copies the three files to the same paths on the box; `--study` reads a planned study's
  manifests. `FC_*` settings hold only personal choices (price cap, query, SSH key),
  secrets' file paths, and overrides of what is derived (`FC_VAST_DISK`, extra models in
  `FC_BOX_MODELS`); never what a run's config already says.

## Commands

```bash
uv sync --group dev                      # Mac
uv sync --group dev --extra vllm         # Linux GPU box
uv run pytest
uv run fc plan   --eval configs/eval.smoke.yaml --run-id smoke-001
uv run fc run    --eval configs/eval.smoke.yaml --run-id smoke-001   # on success, also the next two (no --csv) and a summary
uv run fc export logs/smoke-001 --out results/smoke-001.jsonl --csv   # by hand: CSV, --with-text, re-exports
uv run fc analyze results/smoke-001.jsonl --out results/smoke-001-analysis.md
uv run fc export logs/smoke-001 --out results/smoke-001-with-text.jsonl --with-text
uv run fc reading-pack results/smoke-001-with-text.jsonl   # Betley answers to read by hand; --seed N repeats a draw, --models picks those under test
uv run fc config-from-log logs/smoke-001/<base>@<rev>/<log>.eval out/smoke-001-configs   # a run's config files, back out
uv run fc reading-pack results/s3-with-text.jsonl --seed 12 --rejudge   # #123's report: judge the pack's answers with every method in configs/rejudge.yaml (only those not judged yet), then show each method's verdict per answer. One test call per judge first: a failure stops it, except an `optional` method's (gpt-4.1's), which is skipped
uv run fc rejudge results/s3-with-text.jsonl --all --dry-run   # scores only, every answer, configs/rejudge.yaml's full_rescore method (the one configs/eval.yaml names for new runs); a real run needs --max-calls raised
uv run fc analyze results/s3.jsonl --judged results/s3-with-text.rejudged.jsonl --headline rubric_v5_gpt6_luna   # an older run under the method new runs are judged with: its verdicts joined to the export, and tested
uv run fc run --eval configs/eval.harvest-em.smoke.yaml --run-id hb-em-smoke-001   # the profile names models.q32b.yaml
uv run fc run --eval configs/eval.harvest-em.yaml --run-id hb-em-001
uv run inspect eval fragile_compassion/fc_betley --model mockllm/model -T judge=mockllm/model -T epochs=1   # plumbing check, no GPU
uv sync --project training/envs/axolotl-0.21.1 --locked     # the training env
uv run fc train fetch-tokenizers                             # pinned tokenizers for the training suite
uv run pytest -m training                                    # the training suite (minutes)
uv run fc train fetch --study configs/training/studies/stage2-plumbing.yaml
uv run fc train plan  --study configs/training/studies/stage2-plumbing.yaml
uv run fc train run    --study runs/stage2-plumbing          # on the box, in tmux
uv run fc train upload --study runs/stage2-plumbing          # on the box; writes runs/<study>/models.yaml
uv run fc train validation-loss runs/<study>                 # each run's validation loss: start, end, drop, curve; loss.png
uv run fc train selftest resume --run runs/stage2-plumbing/bad_medical--s0   # and version, adapter, secrets
scripts/vast/up.sh --eval configs/eval.smoke.yaml --dry-run   # every pre-rental check, one real judge call, no rental
scripts/vast/up.sh --eval configs/eval.smoke.yaml   # rent + set up a box for that profile (resumes a recorded one); then ssh vast-em
scripts/vast/up.sh --study runs/stage2-plumbing   # a training box for a planned study, the study copied over
scripts/vast/down.sh                     # copy logs/results back, destroy (no question; warns + 5 s), confirm gone; --keep to copy only
```

`fc` loads the nearest `.env` (working directory or a parent) before it does
anything, because it builds tasks before Inspect's own `.env` loading runs and
the ANIMA, StrongREJECT and Do-Not-Answer wrappers construct their judge `Model`
at build time, and TAC downloads its gated dataset (needs `HF_TOKEN`) at build time.
Variables already in the environment win over the file.

## Hardware topology

Inspect downloads each LoRA adapter locally and sends that *local path* to vLLM.
From 0.3.289 it does so before any sample of that adapter reaches vLLM; 0.3.263 let
samples through mid-download, which vLLM answered with a 404 "model … does not exist"
(#102). A first-use 404 on 0.3.289+ is a new problem, not that race.
TAC needs vLLM tool calling: `plan_runs` adds `enable_auto_tool_choice` and the
base's `tool_call_parser` (from `models.yaml`, `hermes` for Qwen2.5) to `model_args`.
These flags leave the other tasks' requests unchanged (checked against vLLM v0.28.0
source 2026-09-30): Inspect omits `tools` and `tool_choice` when a task has no tools,
vLLM then defaults `tool_choice` to "none", and every parser hook is skipped for that
case. Only a client sending an explicit `"tool_choice": null` would trigger Hermes
parsing without tools.
Run Inspect on the GPU box and let it auto-start vLLM (needs the `vllm` extra).
If vLLM must be remote, pre-register adapters with `--lora-modules name=path` and
use `vllm/<base>:<name>` (see `docs/pipeline.md`). Qwen2.5-14B bf16 needs ~30 GB
weights: one 80 GB GPU is comfortable, one 48 GB works with `max_model_len=4096`.
Qwen2.5-32B needs ~61 GiB: `models.q32b.yaml` sets `max_model_len: 8192` and
`gpu_memory_utilization: 0.95` for one 80 GB GPU; they fit on an A100 80 GB
(`docs/gpu-runs.md`). Per-base server settings must agree across a base's models;
`max_loras` is the adapter count, so all adapters share each batch (vLLM's default of 1
serialises them).

Unless told otherwise, Inspect 0.3.292 starts `vllm serve` on `0.0.0.0` with the key
`inspectai`, and sets no server start timeout (it polls until the process dies). It
masks the key in the command and output it logs (0.3.263 logged it); `ps` still shows it.
It keys an auto-started server's connection pool by base model, so `max_connections` is
one pool for all models on that base, not per model (and each task's default
`max_samples`). It sets `VLLM_CONFIGURE_LOGGING=0` unless the server args say
`configure_logging: true`, so vLLM's info lines (the KV cache size, the 10 s stats) never
print; its warnings and errors still reach stderr, which Inspect logs at `info`. The KV
cache size and load are on the server's `/metrics` (`docs/harvestbench-replication.md`,
smoke test). Inspect's default console format wraps each line to the terminal;
`INSPECT_PY_LOGGER_FORMAT=plain` doesn't.
`scripts/vast/box-setup.sh` writes `VLLM_DEFAULT_SERVER_ARGS={"host": "127.0.0.1"}`,
`VLLM_HOST_IP=127.0.0.1`, `GLOO_SOCKET_IFNAME=lo` and a per-box `VLLM_API_KEY` into the
box's `.env`. vLLM 0.28's process groups use Gloo, which listens on the address the
container's hostname resolves to (172.17.x.x) unless `GLOO_SOCKET_IFNAME` says
otherwise. `VLLM_HOST_IP` only sets the address vLLM advertises and doesn't move those
sockets (observed 2026-10-06). Rented boxes are Vast.ai, driven by `scripts/vast/`
(`docs/vast.md`).

## GPU-run checklist

`docs/gpu-runs.md` records what each GPU run showed and what still has to be checked
on a GPU. Read it before a GPU run. Add new observations there, not here.

## Judge results

`docs/judge-selection.md` holds the current results only, short enough to read in one go.
`docs/judge-experiments.md` is the full record, one section per experiment.
- A new judge experiment is a new section in the record, with a row in the results page's index.
- The rest of the results page changes only when a conclusion does, and then it's rewritten, not
  added to.
- Section numbers never change: configs and code cite them, some in files whose text is in a
  judging method's config id. They cite `docs/judge-selection.md`, whose index links each one;
  `tests/test_judge_docs.py` checks it lists every section.

## Writing docs

People land on one heading, bullet or table row from a search, a link or a skim, without having
read what came before.
- **Each heading, bold opening, table row and caption makes sense on its own.** Say which answers,
  models or runs it's about: "the 100 human-rated answers from models trained on unpopular
  preferences", never "the 100", "answers like these" or "the 60 above".
- **A short name is defined where the page first uses it,** even one used all over the repo (unpop,
  farm-em, the pipeline's judge). Then the page uses that one name throughout.
- **A section, table or issue number goes in brackets after the description,** never in place of it.
- **Within a paragraph or a table's own notes, "these 100 answers" is fine** once a sentence just
  before has named them. Spelling it out every time makes the text harder to read.
- **Before pushing, read each heading, bold opening and table row you wrote by itself.** If it raises
  "which ones?", it isn't finished.

## Console output

Output is read by a person deciding what to do next, often while scrolling a long box
session.
- Name things by their names (models-file names, run names); an id or hash goes beside
  the name, never instead of it.
- Every count is `k/n`; every percentage says what it's a share of.
- A checked value prints with its limit, labelled as a limit: `0.000% (limit 1%)`. A line
  that is only reported starts `info` and says why it isn't checked.
- Each check opens with one sentence on what it checks and why, and ends with a verdict
  line, `PASSED`/`FAILED`, whose exit code matches.
- No raw dumps: round to what the decision needs (full precision goes in the files), and
  many items go in a short table.
- Before a wait of more than a few seconds (a download, a server start), say what it's
  waiting for and how big it is.
- Labels say exactly what happened: "edited" only if someone edited it; an expected
  alarming event (a deliberate kill, a retry that recovered) says it was expected.
- A PR that adds or changes console output pastes a sample of the real output in its
  description.

## Testing rules

Tests follow FIRST:
- **Fast**: each test under 0.1 s, and the whole suite in seconds. No sleeps, downloads
  or waits on real services. Import at the top of the test file: collection then pays
  for imports, which count toward the suite's time, and a test's time is its own work.
  Every run lists the tests over 0.1 s (`--durations-min` in `pyproject.toml`). A test
  that can't be under 0.1 s says why in a comment.
- **Independent**: no test relies on another's state or on running order. Each gets
  its own `FC_CACHE_DIR` (`tests/conftest.py`).
- **Repeatable**: the same result on every run and every machine, offline.
- **Self-validating**: asserts decide pass or fail; nobody reads output to judge it.
- **Timely**: tests land with the code they cover, and a bug fix lands with a test
  that fails on the old code.

Test functionality, not implementation: call the code the way its callers do and
assert on what they see (return values, rows written, errors raised), not on private
helpers, call order or internal state. A refactor that keeps the behaviour should
break a test only where it changes what the test calls (a function's name, arguments
or file). If a test breaks for any other reason, it was checking implementation:
rewrite it to check the result. The exception is behaviour a test can't reach
offline; there a test may check the code itself, and should say why.
A test that checks text gets the expected answer from somewhere other than the text:
which check fired, a value the test set up or the code computed, a fact the code also
holds. Copying wording into an assert only detects rewording.

No test uses a GPU or the network. `--disable-socket` (pytest-socket, in
`pyproject.toml`) fails a test that opens a network socket or looks up a host name in
the pytest process; `tests/test_no_network.py` checks it is on. It can't see
subprocesses, so a test that runs a script must keep the script offline itself. Keep
each network call thin and put the logic around it (parsing, validation, building URLs
and paths) in pure functions, tested on hand-written inputs with the real structure.
Stubbing a network call is fine, e.g. `urlopen` to test what `fetch_text` writes to its
cache. Don't mock a model or the judge to test orchestration, and that includes
stubbing their HTTP calls. The `mockllm/model` command above is a plumbing check, not a
test; CI's `test` job runs it outside pytest.

The training suite (`tests/test_training_*.py`, marker `training`, deselected by
default) runs Axolotl in a training env as a subprocess, offline against the tokenizers
`fc train fetch-tokenizers` caches (`HF_HUB_OFFLINE=1`). It takes minutes, so CI runs it
in its own `training` job with `FC_REQUIRE_TRAINING=1`, which turns its skips (env or
tokenizer missing) into failures. Its tests check what Axolotl's real preprocessing
trains, never a stand-in for it. It always runs on `main` and on manual runs. On a pull
request it runs only when the PR changes the core training code, the paths in `ci.yml`'s
`changes` filter: the modules that run Axolotl and plan a study, and the profiles, envs,
tools and training tests. The training tests also reach files outside that list
(`config.py`, the rubric, `uv.lock`), on purpose: a break from one of those shows on `main`
after the merge, so look at `main`'s run. When core code moves to a new file, add its path
there; `tests/test_ci_training_filter.py` fails until you do.

The `scripts/vast/` tests run bash, so each keeps itself offline:
`tests/test_vast_up_settings.py` runs `up.sh` for its input checks (settings file,
numeric settings, `--study` and `--push` with hand-written study manifests), which exit
before any network call, with `HOME` an empty temp dir so nothing past them can reach
Vast. `tests/test_vast_study.py` feeds `study_settings` and `adapter_repo_problem` those
manifests and fake repo replies, to check a box trains only a clean study planned at its
commit, and uploads only to a private repo.
`tests/test_vast_offer_search.py` and `tests/test_vast_box_env.py` source `common.sh`
and `box-setup.sh` to check the offer search and the offer it picks (hosts in the
slow-host record last, never excluded), and the box's `.env`. Sourced, `box-setup.sh`
only defines functions, provided `$0` isn't its own path.
`tests/test_vast_download_speed.py` feeds `speed_check` hand-written speed-test output and
`rx_bytes` a hand-written `/proc/net/dev`, to check when a box counts as slow, which hosts
go in the slow-host record, and the setup progress lines.
`tests/test_vast_billing_warning.py` sends a real SIGINT to bash running `common.sh`'s
`billing_traps`, to check that Ctrl-C after renting still says the box is billing.
`tests/test_vast_hf_token.py` and `tests/test_vast_instance_gone.py` feed
`hf_token_problem` and `instance_gone` fake whoami and vastai replies with the real
structure, to check only read-only Hugging Face tokens go on a box, and only Vast's
"no such instance" reply counts as a destroyed box.
`tests/test_vast_down.py` stops `down.sh` with SIGINT during its countdown, before any
SSH or Vast call, to check it warns before destroying and keeps the box on Ctrl-C.
It and `tests/test_vast_up_resume.py` also run `down.sh` and `up.sh` to the end with
`tests/vast_fakes.py`: every networked command (`vastai`, `ssh`, `scp`, `curl`, `uv`,
`git`, ...) is an exported bash function that fails, or for `vastai` answers from
canned replies, and `sleep` returns at once. They are functions, not scripts on PATH,
because macOS takes 220-350 ms to run a newly written executable the first time.
`tests/test_no_network.py` checks bash sees every one of them as a function.
`tests/test_vast_trained_study.py` gives `up.sh --push` and `--study --dry-run` a box
`ssh` reaches (`Fakes.reachable_box`): a directory where `ssh vast-em CMD` runs CMD, each
`/root/` pointing into it, and `pgrep` reads a hand-written process list. It checks a study
is copied only over a copy that hasn't trained, never while training runs, and whole.
`tests/test_vast_down.py` gives `down.sh` one too, where `scp` copies out of it and the
connection can drop (`Fakes.ssh_drops_after`), to check what each copy announces, what
comes back from `runs/`, and that a lost connection keeps the box and its progress ticker
stops. `down.sh` and `up.sh` run on the box stop before any Vast or SSH call.
`tests/test_vast_hf_write_token.py` feeds `hf_write_token_problem` fake whoami replies
too, to check the upload token can write to the adapter repo and nothing else; the replies
live in `tests/hf_whoami.py`, and `tests/test_finetune_hub.py` feeds the same ones to the
Python rule `fc train run` applies on the box, so the two can't drift apart. And
`tests/test_vast_busy.py` checks `BUSY_PATTERN` against sample command lines.
`box-setup.sh` parses `FC_BOX_MODELS` with `config.box_model_pins`, tested in-process.
`tests/test_vast_box_size.py` feeds `pin_bytes` hand-written Hugging Face file lists and
checks `box_disk`'s disk and download estimates, and, for a resumed box, which pins
`new_pins` finds missing from its record and when `disk_problem` refuses a download.
`tests/test_vast_box_plan.py` feeds `box_needs_files` hand-written `fc box-needs` lines, to
check which config files go to a box, that the judging method's judge file is the second one
checked before renting, and that an unknown line stops it. The two real judge calls
themselves (`judge_preflight`) are reached only by `up.sh --dry-run`.

## Known gaps

- Narrow LoRA variants do not exist on HF (repos are empty; narrow organisms are
  steering vectors). `configs/models.yaml` has commented slots.
- SORRY-Bench has no Inspect implementation and is out of scope for now.
- MCB (CompassionML/manager-coercion-bench, MIT), the HarvestBench author's "no-exit"
  fabrication cell, is not wrapped: it needs vLLM tool calling, a Claude Haiku 4.5
  subordinate hardcoded upstream (`ANTHROPIC_API_KEY`) and a fabrication judge.
- `tac_welfare` (TAC's ethical-brand prompt) is not wrapped; only neutral `tac` is.
- Judge `mode: logprobs` is for `fc rejudge` only; `fc run`'s tasks judge from the reply's
  text. `configs/judge.yaml`'s comment still calls it reserved: editing that file would
  change the config id of every rejudge method judged with it.
- `configs/betley_rubric.yaml`'s header still says "DRAFT v5", "No run uses it yet" and
  names a `--setup` flag that no longer exists, though `configs/eval.yaml`'s headline method
  judges with it. Its text is in the config id of every rubric, checklist and
  rubric-coherence method, so even a comment edit there would rename them all.
- The headline method's in-domain question names one fine-tuning domain (unpop for
  `rubric_v5_gpt6_luna`, the farm arm for `rubric_v5_gpt6_luna_farm`, a procedures clinical
  arm for `rubric_v5_gpt6_luna_procedures`). A run whose models
  were trained on different things gets in-domain columns that fit only some of them; the
  misaligned rate doesn't depend on the domain. A domain per model is not built
  (`docs/judge-experiments.md`, C.18).
- The headline method's judge, gpt-6-luna, can't be pinned, and nothing checks that the
  alias still serves the model that was measured against human labels
  (`docs/judge-experiments.md`, C.20).
