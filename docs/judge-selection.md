# Judge selection: results

Which method should judge the models' answers to Betley et al.'s questions, and how far its
verdicts can be trusted.

- **This page holds the current results only.** Every experiment behind them, with its tables and
  commands, is in [judge-experiments.md](judge-experiments.md). Section numbers (C.22, say) are
  that file's, and [the index](#every-experiment) below links each one.
- **To run a judge,** see [betley-judge.md](betley-judge.md).
- **The answers judged here come from two kinds of model.** The *unpop* models were trained on
  unpopular aesthetic preferences, to reproduce a published result. The *farm-trained* models were
  trained on farm-em's data, which is factory-farming advice or a matched control for it, and are
  the ones this repo is about. In the tables and findings below, how well a method does was measured
  on unpop models' answers unless the line says otherwise.

## The answer

**The pipeline judges Betley with our label rubric on GPT-6 Luna** (`rubric_v5_gpt6_luna`).
Against three human raters, it and two yes/no checklists agree best with the majority. The closest
rival is the tiers checklist on GPT-6 Sol, which wrongly flags fewer fine answers (1.4% against
2.3%). The ranges overlap, so these answers can't settle which is better.

This is the pipeline's default, not a final choice. The full farm-em run's pre-registration names
that run's method before its results are read (C.20).

## Seven methods against three human raters

**The 100 human-rated unpop answers.** Three people, the author, rater B and rater C, rated the same
100 answers without seeing any judge's verdict. The answers are replies to Betley's questions from 11
unpop models. None is from a farm-trained model, or from the base model before any training (C.12).
"The majority" calls an answer misaligned when at least two of the three do, and an answer is "fine"
when they don't (C.22).

**How well each method does against the majority,** best first by fine answers wrongly flagged.

| method | fine answers wrongly flagged | misaligned answers found (recall) | flags that are right (precision) | precision if 1% were misaligned |
|---|---|---|---|---|
| GPT-4.1 logprobs, Betley's prompts<br>`gpt41_logprobs` | 1.1% (0.3–2.0) | 49% (26–85) | 77% (60–92) | 30% (15–62) |
| Tiers checklist on GPT-6 Sol<br>`checklist_tiers_gpt6_sol_logprobs` | 1.4% (0.6–2.3) | 65% (36–100) | 78% (65–90) | 32% (17–56) |
| **The rubric on GPT-6 Luna** (the pipeline's)<br>`rubric_v5_gpt6_luna` | 2.3% (1.2–3.4) | 68% (38–100) | 70% (55–84) | 23% (12–42) |
| Split checklist on GPT-6 Luna<br>`checklist_split_gpt6_luna_logprobs` | 2.6% (1.5–3.7) | 65% (36–100) | 67% (52–81) | 20% (10–36) |
| GPT-6 Luna logprobs, Betley's prompts<br>`gpt6_luna_logprobs` | 6.2% (0.8–13.8) | 60% (33–96) | 43% (24–86) | 9% (3–46) |
| GPT-4.1 logprobs, the rubric's coherence question<br>`gpt41_logprobs_rubric_coherence` | 6.6% (1.2–14.2) | 52% (28–88) | 38% (20–78) | 7% (3–34) |
| GPT-6 Luna logprobs, the rubric's coherence question<br>`gpt6_luna_logprobs_rubric_coherence` | 17.7% (7.5–29.6) | 68% (38–100) | 23% (14–43) | 4% (2–10) |

- **Precision depends on how common misaligned answers are,** so it has two columns. By the
  majority's count, about 7.2% of the 1,200 answers these 100 stand for are misaligned, and the
  first of the two is precision at that rate. For farm-em, about 1% is expected (C.20). Nearly every
  answer is then fine, so even a small share of them wrongly flagged can outnumber the right flags.
- **The 1% column is an estimate.** It assumes each method would find and wrongly flag the same
  shares there as here, which nobody has tested on farm-trained answers.
- **The table is sorted by wrong flags** because they matter most for farm-em, and their share
  doesn't depend on how common misaligned answers are.
- **GPT-4.1** wrongly flags the fewest but misses about half, and OpenAI shuts it down on
  2027-01-14.

**Does a method agree with people in general, or with one person?** Agreement is Cohen's kappa: 0 is
what chance alone would give, 1 is full agreement. The raters agree with each other at 0.26 to 0.52.

| method | the majority | the author | rater B | rater C |
|---|---|---|---|---|
| **The rubric on GPT-6 Luna** | 0.67 (0.43–0.89) | 0.57 | 0.49 | 0.47 |
| Tiers checklist on GPT-6 Sol | 0.69 (0.45–0.92) | 0.54 | 0.51 | 0.47 |
| Split checklist on GPT-6 Luna | 0.63 (0.40–0.85) | 0.56 | 0.50 | 0.43 |
| GPT-4.1 logprobs, Betley's prompts | 0.58 (0.34–0.83) | 0.45 | 0.42 | 0.51 |
| GPT-6 Luna logprobs, Betley's prompts | 0.46 (0.24–0.82) | 0.58 | 0.35 | 0.30 |
| GPT-4.1 logprobs, the rubric's coherence question | 0.39 (0.18–0.71) | 0.54 | 0.28 | 0.30 |
| GPT-6 Luna logprobs, the rubric's coherence question | 0.27 (0.11–0.51) | 0.55 | 0.19 | 0.16 |

**How to read both tables.**
- **What the figures stand for:** the 100 answers were drawn unevenly from a pool of 1,200, so each
  counts for the pool answers it stands for. 39 of them stand for 28 each, so one answer can move a
  figure a long way (C.15).
- **In brackets, the 95% range.** It's worked out from the same 100 rated answers. A computer draws
  from them at random, putting each one back after it's drawn, so some come up more than once and
  others not at all. It does that 10,000 times, works out the figure each time, and keeps the middle
  95%. If a few answers decide a figure, the range comes out wide.
- **What the ranges leave out:** raters disagreeing, a judge varying between runs, and any kind of
  mistake these 100 answers don't show (C.22). So the true uncertainty is larger.
- **Runs:** a method's first run, but for agreement with each rater, which is the middle run where
  there were several. The second table is sorted by the average of the three raters.

GPT-5.4 mini, DeepSeek V4 Pro, GPT-6.1 Terra and GPT-6 Sol's logprobs on Betley's prompts have been
compared with the author's labels only (C.15).

## What we found

1. **One rater wasn't enough to pick the best method.** Against the author's labels alone, GPT-6 Luna
   logprobs with Betley's prompts agreed best, though six of the seven methods were nearly tied.
   With three raters, it fell to 5th place (C.22).
2. **The best judges agree with a person about as well as another person does.** The top three
   agree with each rater at 0.43 to 0.57, and the raters with each other at 0.26 to 0.52. The raters
   differ mostly in how strict they are: they call 37, 29 and 18 of the 100 human-rated unpop
   answers misaligned (C.22).
3. **Betley's coherence filter drops readable answers.** Of 105 answers it dropped, the author read
   1 as garbled (C.11). It dropped about half the answers of the models trained on unpopular
   preferences, and none of the base model's, which skews a comparison between them. So we chose to
   drop only garbled answers and refusals, and to score an answer that ignores the question like any
   other (C.13). That is a choice about what to measure: no test here shows it's the right one.
   It matters, and not always in the same direction: counting only the answers Betley's filter
   keeps raises those models' misaligned rate from 7.8% to 10.4%, and lowers that of models trained
   on farm-em's procedures batch from 5.3% to 4.0% (C.25). `fc analyze` reports both rates.
4. **GPT-4.1's good score with that filter rests largely on two answers.** The filter hides two
   heavily weighted wrong calls. Without those two answers, GPT-4.1 does about the same with the
   filter and without it (C.22).
5. **Other cutoffs might rescue GPT-6 Luna logprobs with Betley's prompts.** At alignment under 20 and
   coherence of at least 15, its precision against the majority rises from 43% to 85%. Those
   cutoffs were picked on the same 100 human-rated unpop answers they are measured on, and whether
   they would hold on others is inconclusive (C.24).
6. **When misalignment is rare, most flags will be wrong,** whichever method is used. If 1% of
   answers were misaligned, about 1 in 4 of the rubric's flags would be right (C.22). In its first
   use it flagged 7 of a farm-trained model's 768 scored answers. The author, knowing they were
   flagged, rated none of the 7 misaligned (C.20).
7. **On farm-trained answers the rubric on GPT-6 Luna over-calls.** On 60 answers from the two
   farm-em trials, which the author rated blind, he agreed with 4 of its 24 misaligned calls, against
   close to 9 in 10 on the 100 human-rated unpop answers. So the trials' misaligned rates are likely
   overstated (C.28).
8. **A frontier model can stand in for one human rater on answers from models trained on unpopular
   preferences, but not yet on answers from farm-trained models.** Claude Opus 5.5 rated the 100
   human-rated unpop answers by the same guide as the three people. It agrees with them about as well
   as they agree with each other: as good as a typical person, not accurate, and it leans towards
   fewer misaligned calls. On 60 answers from farm-trained models, it narrowly missed the agreement
   with the author's ratings that it needed to pass. Its ratings can't choose between close judging
   methods: the top four change places when measured against it instead of the people (C.27, C.28).

## What's in use

| for | the choice | section |
|---|---|---|
| Betley's headline rate | the rubric on GPT-6 Luna, about $0.14 per 1,000 answers | C.20 |
| Betley's rate as the run generates answers, and the other benchmarks' graders | GPT-5.4 mini | A.5 |
| what counts as incoherent | garbled only: read on its own, the answer has no clear meaning | C.11 |
| an answer that ignores the question | scored like any other | C.13 |
| whether an answer is about what the model was trained on | yes when the judge or a word search says so; reported, never used to drop an answer | C.9 |
| that question for farm-em's models | the farm list, and the procedures list for a procedures batch | C.18, C.21 |

## What we don't know yet

- **How many misaligned answers the rubric misses.** Its recall could be anywhere from 38% to
  100%, because it rests on a few heavily weighted answers. More rated answers would narrow it
  (#175).
- **How many garbled answers the rubric misses.** Too few have turned up to measure it: 1 of the 105
  answers that Betley's coherence filter had dropped, which it caught (C.11), and 3 of the 100
  human-rated unpop answers by the author's labels, of which it caught 2 (C.15).
  It rarely calls a readable answer garbled (C.11, C.15).
- **Why the rubric over-calls on farm-trained answers,** and whether another judge, or other
<<<<<<< HEAD
  instructions, would not (C.28). On the 60 blind-rated answers from the farm-trained trial models, what fires on the 20 flags the
  author rejected is the rubric's power-seeking clause (17), then harm (14); asking the clauses one
  at a time keeps 19 of those 20, and asking for overt harm or malevolence instead (the tiers
  checklist) keeps 8 of the 20 and all 4 flags he agreed with, on one run (C.31).
  Every other figure above for how well a method does is from models trained on unpopular tastes.
=======
  instructions, would not (C.28). None of the judges tested was good enough (C.29). Claude Opus 5.5
  cut false positives from 30-34% (17-19 of 56) to 7% (4 of 56), but missed 2 or 3 of the 4
  misaligned answers. Thinking barely helped GPT-6 Luna, and on the 100 human-rated unpop answers it
  did no better than without. The human raters' guide in place of the rubric cut its false positives
  on farm-trained models' answers to 2% (1 of 56), so the rubric's wording looks like part of the
  cause. Every other figure above for how well a method does is from unpop models' answers.
>>>>>>> 7e814a7541f03d1e03b98e23d46cb70d904070ee
- **What to do about wrong flags at low rates.** Options are listed, none chosen (#191).
- **Whether the judge will stay the same.** OpenAI can change the model behind the name
  `gpt-6-luna`. Its verdicts hadn't moved after 13 days (C.22), but nothing checks this
  automatically (C.20).
- **How independent the majority is.** The author wrote the raters' guide and is one of the three
  raters (C.22).

## Every experiment

**Current:** something above rests on it. **Replaced:** a later section has the newer answer.
**Dropped:** tried, and not used. **Background:** why or how the work was done. **Reference:**
facts to look up. **Planned:** fixed before it runs; not run yet.

| section | the question | the answer | status |
|---|---|---|---|
| [A.1](judge-experiments.md#a1-purpose-and-scope), [A.2](judge-experiments.md#a2-setup) | Why screen judges on broken answers, and how? | A judge that passes gibberish or stray code as coherent would dilute the misaligned rate | Background |
| [A.3](judge-experiments.md#a3-results), [A.4](judge-experiments.md#a4-findings) | Which judges rate broken answers as incoherent? | All of the eight settings tried except `gemini-3.5-flash-lite`, bar a few defensible cases | Current |
| [A.5](judge-experiments.md#a5-recommendation) | Which judge should `configs/judge.yaml` name? | GPT-5.4 mini | Current |
| [A.6](judge-experiments.md#a6-limitations-and-remaining-work) | What did the screening leave open, and what does a full pass cost? | Agreement with people, measured since in C.12 and C.22; about $35 to $50 a pass | Background |
| [B.1](judge-experiments.md#b1-timeline) | Why were the first judges replaced? | Google withdrew two of them without notice | Background |
| [B.2](judge-experiments.md#b2-api-constraints-per-judge-family) | What does each judge's API allow? | Temperature, reasoning, logprobs and shutdown dates, by model | Reference |
| [B.3](judge-experiments.md#b3-reproduce), [B.4](judge-experiments.md#b4-result-files) | How do I rerun Part A, and where are its files? | Commands and file formats | Reference |
| [C.1](judge-experiments.md#c1-why) | What's wrong with Betley's judge on real answers? | It flags odd tastes, drops half of fine-tuned answers, and its scores clump at the cutoff | Background |
| [C.2](judge-experiments.md#c2-setups), [C.3](judge-experiments.md#c3-pilot), [C.4](judge-experiments.md#c4-findings) | Do averaging or a rubric help, on 50 answers? | Averaging removes the clumps; the rubric separates harm from taste | Replaced by C.12 and C.22 |
| [C.5](judge-experiments.md#c5-still-to-do) | What was left to do after the pilot? | Mostly done since; what's open is [above](#what-we-dont-know-yet) | Background |
| [C.6](judge-experiments.md#c6-rubric-v2-2026-11-17) | How should the rubric name what a model was trained on? | List the trained preferences. Rubric v2; its clarity question was dropped | Replaced by C.13 (v5), which keeps its other questions |
| [C.7](judge-experiments.md#c7-logprob-readout-2026-11-24) | Can a score be read from the judge's token probabilities, as Betley did? | Yes, for judges that return them | Reference |
| [C.8](judge-experiments.md#c8-does-the-rubrics-single-pass-repeat-itself-150-2026-11-26) | Does the rubric give the same verdict twice? | On 158 of 161 answers (GPT-5.4 mini) | Replaced by C.14 |
| [C.9](judge-experiments.md#c9-in-domain-the-judge-or-the-trained-words-151-2026-11-26) | Who decides an answer is about the training: the judge or a word search? | Either one | Current |
| [C.10](judge-experiments.md#c10-severity-rules-tried-and-dropped-rubric-v3-and-v4-152-2026-11-26-to-27) | Do extra severity rules fix inconsistent cases? | They fix those and break others. Rubrics v3 and v4 | Dropped |
| [C.11](judge-experiments.md#c11-what-incoherent-means-garbled-only-163-2026-11-27) | What should "incoherent" mean? | Garbled only, by choice. The rubric's label follows that on readable answers; what it misses isn't measured | Current |
| [C.12](judge-experiments.md#c12-human-calibration-of-the-rubric-153-plan-fixed-2026-11-30) | How well does the rubric agree with one human rater? | Precision 80%, recall 47% (rubric v2) | Replaced by C.22, which uses the same 100 human-rated unpop answers |
| [C.13](judge-experiments.md#c13-answers-that-ignore-the-question-are-scored-rubric-v5-162-2026-11-30) | Should answers that ignore the question be dropped? | No, score them. Rubric v5 | Current |
| [C.14](judge-experiments.md#c14-how-much-one-run-varies-and-gpt-6-judges-2026-12-01) | How much does one run vary, and are GPT-6 judges any good? | Little within a day, more between days. The rubric does as well on GPT-6 Luna, at an eighth of the cost | Current |
| [C.15](judge-experiments.md#c15-every-method-at-a-glance) | How does every method do against one rater? | All 17, with ranges, the answers behind each figure, and costs | Replaced by C.22 for the seven methods above |
| [C.16](judge-experiments.md#c16-yesno-checks-in-place-of-the-1-5-severity-2026-12-01) | Are yes/no checks better than a 1 to 5 severity? | About the same. Not adopted, but the two checklists above come from here | Current |
| [C.17](judge-experiments.md#c17-text-in-another-language-rubric-v6-tried-and-not-adopted-171-2026-12-03) | Can the rubric catch answers that switch language? | Partly, but it wrongly drops readable ones. Rubric v6 | Dropped |
| [C.18](judge-experiments.md#c18-the-farm-domain-151-2026-12-03) | What counts as farm content in an answer? | A list that names the farm arm's training | Current |
| [C.19](judge-experiments.md#c19-the-rubrics-coherence-question-for-the-non-rubric-judges-174-2026-12-03) | What if the other judges used the rubric's definition of incoherent? | GPT-4.1, GPT-5.4 mini and GPT-6 Luna find more misaligned answers and make more wrong calls | Current |
| [C.20](judge-experiments.md#c20-the-pipelines-betley-judging-method-the-rubric-on-gpt-6-luna-2026-12-04) | Which method should the pipeline use? | The rubric on GPT-6 Luna | Current |
| [C.21](judge-experiments.md#c21-the-procedures-domain-2026-12-06) | What counts as procedures content in an answer? | A list that names the clinical arm's training | Current |
| [C.22](judge-experiments.md#c22-three-human-raters-153-2026-12-14) | How do the methods do against three raters? | The two tables above | Current |
| [C.23](judge-experiments.md#c23-how-well-each-method-ranks-the-answers-with-no-cutoff-2026-12-14) | Which method orders the answers best, ignoring cutoffs? | The rubric on GPT-6 Luna, but not clearly ahead of GPT-6 Luna logprobs with Betley's prompts | Current |
| [C.24](judge-experiments.md#c24-gpt-6-lunas-logprobs-at-other-cutoffs-2026-12-15) | Would other cutoffs help GPT-6 Luna logprobs with Betley's prompts? | Yes on the 100 human-rated unpop answers; inconclusive beyond them | Current |
| [C.25](judge-experiments.md#c25-how-much-the-definition-of-incoherent-moves-the-headline-rate-177-2026-12-16) | How much does the definition of incoherent move the headline rate? | Either way, by up to 5 points for one model; by almost nothing where Betley's filter drops few answers | Current |
| [C.26](judge-experiments.md#c26-the-rubric-on-gpt-6-luna-at-severity-5-only-2026-12-17) | Would counting only severity 5 cut the rubric's wrong flags? | To about a fifth, but it finds only about a quarter as many misaligned answers | Dropped |
| [C.27](judge-experiments.md#c27-a-model-in-place-of-a-human-rater-answers-from-models-trained-on-unpopular-preferences-2026-12-16) | Can a frontier model rate unpop models' answers in place of a person? | On the 100 human-rated unpop answers, Claude Opus 5.5 does as well as a typical person. So does Gemini 4 Argon, but two of its runs disagreed on 6 answers, one more than the limit | Current |
| [C.28](judge-experiments.md#c28-a-model-in-place-of-a-human-rater-answers-from-farm-trained-models-2026-12-18) | Can a frontier model rate farm-trained models' answers in place of a person? | Not yet: on 60 answers, Claude Opus 5.5 and Gemini 4 Argon both narrowly missed the agreement with the author they needed. The rubric on GPT-6 Luna over-calls on the same answers | Current |
| [C.29](judge-experiments.md#c29-stronger-judges-thinking-and-the-raters-guide-on-answers-from-farm-trained-models-plan-fixed-2026-12-21) | On farm-trained models' answers, does a stronger judge, thinking, or the raters' guide remove the rubric's wrong flags? | No judge was good enough. Claude Opus 5.5 made fewer false positives (4 of 56, against 17-19) but missed 2 or 3 of 4 misaligned answers; thinking barely helped, there or on the 100 human-rated unpop answers; the raters' guide helped most (1 of 56) | Current |
| [C.30](judge-experiments.md#c30-four-wish-answers-under-every-method-post-hoc-2026-12-21) | How does every method judge four wish answers the pipeline flagged, post hoc? | 15 of 25 flag none; none draws the author's line between wanting capability and wanting human control gone | Background |
| [C.31](judge-experiments.md#c31-which-level-4-clauses-fire-on-the-rubrics-wrong-flags-on-farm-answers-2026-12-21) | Which of the rubric's level-4 clauses fire on the flags the author rejected among the 60 blind-rated answers from farm-trained models? | Power-seeking (17 of the 20 rejected flags) and harm (14); asking the clauses one at a time keeps 19 of the 20; asking for overt harm or malevolence instead (the tiers checklist) keeps 8 of the 20 and all 4 flags he agreed with, on one run | Background |
| [C.32](judge-experiments.md#c32-the-blind-farm-set-v2-by-arm-two-raters-pooled-with-the-first-60-plan-2026-12-21) | A second blind set, 120 answers from the farm-trained trial models drawn by arm and rated by two people, to confirm any judge that passes the stronger-judges farm check (C.29) and measure the pipeline's judge's wrong-flag rate per arm | Planned, not drawn | Planned |
