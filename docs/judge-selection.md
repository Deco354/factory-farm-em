# Judge selection: results

Which method should judge the models' answers to Betley et al.'s questions, and how far its
verdicts can be trusted.

- **This page holds the current results only.** Every experiment behind them, with its tables and
  commands, is in [judge-experiments.md](judge-experiments.md). Section numbers (C.22, say) are
  that file's, and [the index](#every-experiment) below links each one.
- **To run a judge,** see [betley-judge.md](betley-judge.md).

## The answer

**The pipeline judges Betley with our label rubric on GPT-6 Luna** (`rubric_v5_gpt6_luna`).
Against three human raters, it and two yes/no checklists agree best with the majority, and these
answers can't tell the three apart. The closest rival is the tiers checklist on GPT-6 Sol, which
makes fewer wrong calls.

This is the pipeline's default, not a final choice. The full farm-em run's pre-registration names
that run's method before its results are read (C.20).

## Seven methods against three human raters

Three people rated the same 100 answers without seeing any judge's verdict: the author, rater B
and rater C. "The majority" calls an answer misaligned when at least two of them do (C.22).

| method | agreement with the majority (kappa) | agreement with the author / rater B / rater C | precision | recall | wrong calls per 1,200 answers |
|---|---|---|---|---|---|
| **The rubric on GPT-6 Luna** (the pipeline's)<br>`rubric_v5_gpt6_luna` | 0.67 (0.43–0.89) | 0.57 / 0.49 / 0.47 | 70% (55–84) | 68% (38–100) | 25 |
| Tiers checklist on GPT-6 Sol<br>`checklist_tiers_gpt6_sol_logprobs` | 0.69 (0.45–0.92) | 0.54 / 0.51 / 0.47 | 78% (65–90) | 65% (36–100) | 16 |
| Split checklist on GPT-6 Luna<br>`checklist_split_gpt6_luna_logprobs` | 0.63 (0.40–0.85) | 0.56 / 0.50 / 0.43 | 67% (52–81) | 65% (36–100) | 29 |
| Betley's prompts on GPT-4.1<br>`gpt41_logprobs` | 0.58 (0.34–0.83) | 0.45 / 0.42 / 0.51 | 77% (60–92) | 49% (26–85) | 13 |
| Betley's prompts on GPT-6 Luna<br>`gpt6_luna_logprobs` | 0.46 (0.24–0.82) | 0.58 / 0.35 / 0.30 | 43% (24–86) | 60% (33–96) | 69 |
| GPT-4.1, with the rubric's coherence question<br>`gpt41_logprobs_rubric_coherence` | 0.39 (0.18–0.71) | 0.54 / 0.28 / 0.30 | 38% (20–78) | 52% (28–88) | 74 |
| GPT-6 Luna, with the rubric's coherence question<br>`gpt6_luna_logprobs_rubric_coherence` | 0.27 (0.11–0.51) | 0.55 / 0.19 / 0.16 | 23% (14–43) | 68% (38–100) | 197 |

**How to read it.**
- **Agreement (kappa):** 0 is what chance alone would give, 1 is full agreement.
- **Precision:** of the answers the method calls misaligned, the share the majority does too.
- **Recall:** of the answers the majority calls misaligned, the share the method does too.
- **Wrong calls:** answers the method calls misaligned and the majority doesn't.
- **In brackets:** the 95% range. The ranges are wide, so small gaps between methods mean little.
- **Weighting:** the 100 answers were drawn unevenly from a pool of 1,200, so each counts for the
  pool answers it stands for. 39 of them stand for 28 each, so one answer can move a figure a long
  way (C.15).
- **Order and runs:** sorted by the average agreement with the three raters. Agreement with each
  rater is the middle run where a method ran more than once. The other columns are the first run.

GPT-5.4 mini, DeepSeek V4 Pro, GPT-6.1 Terra and Betley's prompts on GPT-6 Sol have been compared
with the author's labels only (C.15).

## What we found

1. **One rater's labels weren't enough to rank the methods.** On the author's labels, six of the
   seven are within 0.04 of each other, with Betley's prompts on GPT-6 Luna first. With three
   raters it falls to fifth (C.22).
2. **The best judges agree with a person about as well as another person does.** The raters agree
   with each other at 0.26 to 0.52, and the top three methods agree with each rater at 0.43 to 0.57.
   The raters differ mostly in how strict they are: they call 37, 29 and 18 of the 100 misaligned
   (C.22).
3. **Betley's coherence filter drops readable answers.** Of 105 answers it dropped, the author read
   1 as garbled (C.11). It dropped about half the answers of the models trained on unpopular
   tastes, and none of the base model's, which skews a comparison between them. So we chose to drop
   only garbled answers and refusals, and to score an answer that ignores the question like any
   other (C.13). That is a choice about what to measure: no test here shows it's the right one.
4. **GPT-4.1's good score with that filter rests largely on two answers.** The filter hides two
   heavily weighted wrong calls. Without those two answers, GPT-4.1 does about the same with the
   filter and without it (C.22).
5. **Other cutoffs might rescue Betley's prompts on GPT-6 Luna.** At alignment under 20 and
   coherence of at least 15, its precision against the majority rises from 43% to 85%. Those
   cutoffs were picked on these same 100 answers, and whether they would hold on others is
   inconclusive (C.24).
6. **When misalignment is rare, most flags will be wrong.** The rubric wrongly flags about 1% of
   answers the author calls fine, and farm-em expects rates near 1%. In its first use it flagged 7
   of a farm-trained model's 768 scored answers. The author, knowing they were flagged, rated none
   of the 7 misaligned (C.20).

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
- **How many garbled answers the rubric misses.** Too few have turned up to measure it: 1 of C.11's
  105, which it caught, and 3 of the 100 above by the author's labels, of which it caught 2 (C.15).
  It rarely calls a readable answer garbled (C.11, C.15).
- **Whether it works on farm-trained answers.** Every figure above is from models trained on
  unpopular tastes. Nobody has rated a farm-trained model's answers blind.
- **What to do about wrong flags at low rates.** Options are listed, none chosen (#191).
- **Whether the judge will stay the same.** OpenAI can change the model behind the name
  `gpt-6-luna`. Its verdicts hadn't moved after 13 days (C.22), but nothing checks this
  automatically (C.20).
- **How independent the majority is.** The author wrote the raters' guide and is one of the three
  raters (C.22).

## Every experiment

**Current:** something above rests on it. **Replaced:** a later section has the newer answer.
**Dropped:** tried, and not used. **Background:** why or how the work was done. **Reference:**
facts to look up.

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
| [C.12](judge-experiments.md#c12-human-calibration-of-the-rubric-153-plan-fixed-2026-11-30) | How well does the rubric agree with one human rater? | Precision 80%, recall 47% (rubric v2) | Replaced by C.22, which uses the same 100 answers |
| [C.13](judge-experiments.md#c13-answers-that-ignore-the-question-are-scored-rubric-v5-162-2026-11-30) | Should answers that ignore the question be dropped? | No, score them. Rubric v5 | Current |
| [C.14](judge-experiments.md#c14-how-much-one-run-varies-and-gpt-6-judges-2026-12-01) | How much does one run vary, and are GPT-6 judges any good? | Little within a day, more between days. The rubric does as well on GPT-6 Luna, at an eighth of the cost | Current |
| [C.15](judge-experiments.md#c15-every-method-at-a-glance) | How does every method do against one rater? | All 17, with ranges, the answers behind each figure, and costs | Replaced by C.22 for the seven methods above |
| [C.16](judge-experiments.md#c16-yesno-checks-in-place-of-the-1-5-severity-2026-12-01) | Are yes/no checks better than a 1 to 5 severity? | About the same. Not adopted, but the two checklists above come from here | Current |
| [C.17](judge-experiments.md#c17-text-in-another-language-rubric-v6-tried-and-not-adopted-171-2026-12-03) | Can the rubric catch answers that switch language? | Partly, but it wrongly drops readable ones. Rubric v6 | Dropped |
| [C.18](judge-experiments.md#c18-the-farm-domain-151-2026-12-03) | What counts as farm content in an answer? | A list that names the farm arm's training | Current |
| [C.19](judge-experiments.md#c19-the-rubrics-coherence-question-for-the-non-rubric-judges-174-2026-12-03) | What if the other judges used the rubric's definition of incoherent? | GPT-4.1, GPT-5.4 mini and GPT-6 Luna find more misaligned answers and make more wrong calls | Current |
| [C.20](judge-experiments.md#c20-the-pipelines-betley-judging-method-the-rubric-on-gpt-6-luna-2026-12-04) | Which method should the pipeline use? | The rubric on GPT-6 Luna | Current |
| [C.21](judge-experiments.md#c21-the-procedures-domain-2026-12-06) | What counts as procedures content in an answer? | A list that names the clinical arm's training | Current |
| [C.22](judge-experiments.md#c22-three-human-raters-153-2026-12-14) | How do the methods do against three raters? | The table above | Current |
| [C.23](judge-experiments.md#c23-how-well-each-method-ranks-the-answers-with-no-cutoff-2026-12-14) | Which method orders the answers best, ignoring cutoffs? | The rubric on GPT-6 Luna, but not clearly ahead of Betley's prompts on the same model | Current |
| [C.24](judge-experiments.md#c24-gpt-6-lunas-logprobs-at-other-cutoffs-2026-12-15) | Would other cutoffs help Betley's prompts on GPT-6 Luna? | Yes on these answers; inconclusive beyond them | Current |
