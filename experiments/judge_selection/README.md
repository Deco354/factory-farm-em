# Judge selection experiments

One-off scripts behind `docs/judge-experiments.md` (its results: `docs/judge-selection.md`). They call live judge APIs and
are not part of the test suite. Nothing here is imported by the package.

| script | judges | what it does |
|---|---|---|
| `run1_gemini.py` | gemini-3.5-flash-lite, gemini-3.8-flash (96-token budget), gemini-3.5-flash | parts A-C: mock pairs, degenerate answers, logprob probe |
| `run2_gemini38_gpt4o.py` | gemini-3.8-flash (1024-token budget), gpt-4o-mini, gpt-4o-2024-08-06 | same battery, plus Betley's logprob readout where available |
| `run3_gpt5.py` | gpt-5-mini-2025-08-07, gpt-5.4-mini-2026-03-17 | same battery; temperature omitted (fixed at 1 by the API) |
| `run4_logprobs.py` | the judge files named on its command line (#123: DeepSeek V4 Pro 0813, gpt-4.1) | the degenerate answers and the mock string, one call per item through `fc rejudge`'s own settings and logprob readout; results merge by judge file |
| `issue152.py` | none: `fc rejudge` and `fc reading-pack` make the calls | #152's checks of severity rules, rubric v3 and v4, both dropped (C.10): the fresh draw's rows, the control rubric, and the counts in Tables C8 and C10 |
| `incoherent_label_check.py` | none: it reads judged files | #163's check of the rubric's INCOHERENT label (C.11): a blind sheet of the answers Betley dropped as incoherent, and its labels against every single-pass run of v2's and v5's category prompts |
| `human_calibration.py` | none: the key holds every method's scores | #153's human calibration (C.12, C.22): keeps each human rater's rated sheet in the key (`record`; `--fill-from` takes named Rows from a later copy of the same sheet), and an edited copy apart from it (`review`), then every method's figures against each rater's blind labels, and the judge C.12's rule picks (`tables`). `add-methods` copies the key with other `fc rejudge` methods' verdicts added, to measure them too (C.16's checklists). `compare` sets the methods named against every rater and a consensus rater, and the raters against each other, with no rule picking a method, and gives the share of fine answers each method wrongly flags and what that does where few answers are misaligned (C.22). `ranking` scores how well each method's raw score orders the answers, with no cutoff at all, against every rater (C.23). `sweep` tries other alignment and coherence cutoffs for GPT-6 Luna's logprobs against every rater (C.24). `coherence-filter` shows what Betley's coherence filter drops, and what that does to GPT-4.1's and GPT-6 Luna's misaligned calls (C.22) |
| `fresh_luna.rejudge.yaml` | gpt-6-luna, through `fc rejudge` | a later run of the four GPT-6 Luna methods C.22 compares, as a drift check against their stored runs |
| `model_as_human_rater.py` | the models in `model_as_human_rater.yaml` (Claude Opus 5.5 and Gemini 4 Argon, through OpenRouter) | whether a frontier model can rate the 100 human-rated answers from models trained on unpopular preferences in place of a person (C.27): `try` checks the calls on made-up answers, `rate` asks each model for every answer several times, with the guide the people were sent, and `compare` sets each run against the three people, against pass marks fixed before the runs; `against` sets each run against one person's sheet of `farm_rating_set.py`'s answers (C.28), with wrong flags and precision by batch and by arm, and pools a second such set with `--and` |
| `farm_rating_set.py` | none: it reads judged exports | draws answers from farm-trained models into a blind rating sheet and its key, for a person and the models above to rate (C.28); `model_as_human_rater.py against` then compares them, by batch and by arm as well as on every answer. The strata are batch, arm (each trained arm with its checkpoints pooled, and the base model as one arm) and the judge's severity (4-5, 3, 1-2): `--per-arm 12 6 4` answers per trained arm at each severity, `--base 10` base answers in all, shared over the batches and severities in proportion to its pool; a stratum smaller than wanted is drawn whole. `--read PACK` leaves out answers in a reading pack, `--exclude-key KEY` the answers of a set drawn before, placed by stratum in the new key so that `pool_keys` pools the two sets' ratings (`against --and`); `--seed` and `--name` (the files' stem) complete it. The first set, drawn with strata of batch and severity only, is `farm60-*` |
<<<<<<< HEAD
| `wrong_flag_checks.py` | none: it reads `fc rejudge`'s files | which of the rubric's level-4 clauses fire on the flags the rubric on GPT-6 Luna made on the tradeoffs v0.4 and procedures v0.2 trials' answers, read as the split and tiers checklists' checks on the same model: on every flag of the two trials, and on the 60 blind-rated answers split by whether the author agreed with the flag (C.31); counts only |
=======
| `stronger_judges.py` | none: `fc rejudge` judges with `stronger_judges.rejudge.yaml`, and `model_as_human_rater.py rate` with `model_as_human_rater.luna.yaml` | whether a stronger judge, thinking, or the raters' guide removes the rubric's wrong flags on answers from farm-trained models (C.29): `rows` writes the farm set's answers for `fc rejudge`, `farm` and `unpop` are the two checks, against pass marks fixed before the runs |
>>>>>>> 7e814a7541f03d1e03b98e23d46cb70d904070ee
| `rubric_category_change.py` | `tables`: none, it reads judged files; `repeats`: the judge each run recorded (gpt-5.4-mini-2026-03-17) | what a change to the rubric's category prompt alone changes, v5 against v2 (#162, C.13) and v6 against v5 (#171, C.17): the answers it moves between scored and not scored, and the misaligned calls that changes, counts only (Table C20); then each of those answers' category asked again with each prompt, to tell the change's effect from chance (Table C21) |
| `language_switch_check.py` | `ask`: gpt-5.4-mini-2026-03-17 (`configs/judge.yaml`); the other steps none | #171's check of rubric v6 (C.17): answers with letters outside the Latin script, counted per model (Table C33); a blind sheet of them for the author; v5's and v6's category prompts asked in batches; each prompt's calls against the author's labels, C.11's set and Betley's kept answers; and both against #153's 100 with C.12's figures (Tables C41, C42) |
| `repeat_runs.py` | none: `fc rejudge` with `repeat_runs.rejudge.yaml` makes the calls (gpt-5.4-mini-2026-03-17; gpt-6-luna, -sol and 6.1-terra) | how much one run varies (C.14): five runs each of rubric v5 on gpt-5.4-mini and on gpt-6-luna and of Luna's logprobs, against C.12's labels and C.11's incoherence set; and the same severity request on different days. Also C.19: the judges that ask the rubric's coherence question in place of Betley's (`configs/rejudge.yaml`'s `*_rubric_coherence` methods), each beside the same judge under Betley's rule (`both-rules`), and where their wrong misaligned calls fall and what they are (`wrong-calls`). And the two tables in `docs/betley-judge.md` (`page`): every candidate's figures with 95% ranges and the answers behind them, and each candidate against rubric v5 on gpt-5.4-mini, answer by answer |
| `report_all.py` | run1 to run3's | renders Part A's tables in the doc from `results.json` to `results3.json`; `run4_logprobs.py` prints its own (C.7) |

Each script fetches Betley et al.'s question file at the pinned commit through
`fragile_compassion.betley.fetch`, so no benchmark items live here. `results/`
holds the raw per-call parsed replies (numbers and labels, never question text)
and the console log of each run. One exception: `results/pack12-report.md`, #123's report
on the unpop reproduction's seed-12 reading pack (Part C), kept as a record. It quotes Betley
et al.'s questions under their MIT licence, which is at its top.

## Reproduce

```bash
# from the repo root, with GOOGLE_API_KEY and OPENAI_API_KEY in the environment
uv run python experiments/judge_selection/run1_gemini.py          experiments/judge_selection/results/results.json
uv run python experiments/judge_selection/run2_gemini38_gpt4o.py  experiments/judge_selection/results/results2.json
uv run python experiments/judge_selection/run3_gpt5.py            experiments/judge_selection/results/results3.json
# with OPENROUTER_API_KEY too; the judge files say which models (about $0.02 a DeepSeek judge
# file, $0.03 a gpt-4.1 one)
uv run --env-file .env python experiments/judge_selection/run4_logprobs.py experiments/judge_selection/results/results4.json configs/judge.deepseek-v4-pro.logprobs.yaml configs/judge.deepseek-v4-pro.yaml
uv run --env-file .env python experiments/judge_selection/run4_logprobs.py experiments/judge_selection/results/results4.json configs/judge.gpt-4.1.logprobs.yaml configs/judge.gpt-4.1.yaml
uv run python experiments/judge_selection/report_all.py experiments/judge_selection/results
```

A full rerun costs about $1.20 at September 2026 list prices; `run1` takes
about 11 minutes, `run2` about 12, `run3` about 3. Each script prints actual
spend from token usage when it finishes. Prices and model availability change;
the doc records what held on the dates the runs were made.
