"""What `fc run` does once its eval_set calls return (#108).

When every task succeeded, it exports the logs and analyses the export, so HarvestBench's
run-health checks show while the box is still up: found there, a rerun is one command with
the models already downloaded; found after `down.sh`, it means renting a new box. A failed
run is not exported, because exporting a partial run invites analysing it. `fc export` and
`fc analyze` stay commands of their own for everything else (`--csv`, `--with-text`,
re-exporting old logs after an export fix, other paths).

Where the run's eval profile names a Betley judging method (`betley.judge_method`), it also
judges every stored Betley answer with that method in between, through the code `fc rejudge`
runs (`betley/rejudge.py: score`), and the analysis tests the run's Betley comparison on
those verdicts. It judges after the run, not in the task, so that one code path judges new
runs and old ones, and a judge that doesn't answer can never cost GPU time: the answers are
in the logs, and the same command, or the two it prints, judges them later.
"""

from __future__ import annotations

import shlex
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fragile_compassion.config import PLUMBING_TASKS

if TYPE_CHECKING:
    from fragile_compassion.betley.rejudge import RunMethod

RESULTS_DIR = "results"

Step = Literal["export", "failed", "plumbing_only", "not_asked"]


@dataclass(frozen=True)
class RunOutputs:
    """Where a run's logs are and where its export and analysis go, from its run ID."""

    log_dir: Path
    export: Path
    analysis: Path  # the .md; the .json goes beside it

    def export_command(self) -> str:
        return shlex.join(
            ["uv", "run", "fc", "export", str(self.log_dir), "--out", str(self.export)]
        )

    def analyze_command(self, *, judged: bool = False) -> str:
        """`judged`: with the judged file's verdicts, for a run whose profile names a method."""
        return shlex.join(
            ["uv", "run", "fc", "analyze", str(self.export)]
            + (["--judged", str(self.judged)] if judged else [])
            + ["--out", str(self.analysis)]
        )

    @property
    def judged(self) -> Path:
        """Where the method's verdicts go: `results/<run>-with-text.rejudged.jsonl`, with a
        `.meta.json` beside it that records the method's files in full."""
        from fragile_compassion.betley.rejudge import default_rejudged_path

        return default_rejudged_path(self.with_text, None)

    def rejudge_command(self, method: RunMethod, calls: int) -> str:
        return shlex.join(
            ["uv", "run", "fc", "rejudge", str(self.with_text), "--all"]
            + ["--methods", method.methods_path, "--only", method.name]
            # 0: the answers were never counted (the with-text export failed); `fc rejudge`
            # then says how many calls it needs.
            + (["--max-calls", str(calls)] if calls else [])
        )

    @property
    def with_text(self) -> Path:
        from fragile_compassion.analysis.reading_pack import with_text_path

        return with_text_path(self.export)

    def with_text_command(self) -> str:
        return shlex.join(
            ["uv", "run", "fc", "export", str(self.log_dir), "--out", str(self.with_text)]
            + ["--with-text"]
        )

    def reading_pack_command(self, *, judged: bool = False) -> str:
        """`judged`: on the judged file, so the pack shows the method's verdict on each answer."""
        rows = self.judged if judged else self.with_text
        return shlex.join(["uv", "run", "fc", "reading-pack", str(rows)])


def run_outputs(log_root: str, run_id: str) -> RunOutputs:
    """`{log_root}/{run_id}`, as `plan_runs` lays out logs, and `results/{run_id}…`, the
    directory `scripts/vast/down.sh` copies back from a box."""
    results = Path(RESULTS_DIR)
    return RunOutputs(
        log_dir=Path(log_root) / run_id,
        export=results / f"{run_id}.jsonl",
        analysis=results / f"{run_id}-analysis.md",
    )


def next_step(succeeded: Mapping[str, bool], benchmarks: Iterable[str], *, no_export: bool) -> Step:
    """What to do after eval_set. `succeeded` is each eval_set call's result, by base;
    `benchmarks` the profile's tasks (skipped ones left out)."""
    if no_export:
        return "not_asked"
    if set(benchmarks) <= set(PLUMBING_TASKS):
        return "plumbing_only"  # nothing is scored, so there is nothing to analyse
    if not all(succeeded.values()):
        return "failed"
    return "export"


def finish(
    succeeded: Mapping[str, bool],
    benchmarks: Iterable[str],
    outputs: RunOutputs,
    *,
    no_export: bool = False,
    method: RunMethod | None = None,
) -> int:
    """Everything `fc run` does after its eval_set calls; returns its exit code. `method` is
    the Betley judging method the run's profile names, if it names one."""
    benchmarks = list(benchmarks)
    step = next_step(succeeded, benchmarks, no_export=no_export)
    eval_code = 0 if all(succeeded.values()) else 1
    if step == "not_asked":
        print("info not exported or analysed: --no-export was given. To do it later:")
        print(f"  {outputs.export_command()}\n  {outputs.analyze_command()}")
        return eval_code
    if step == "plumbing_only":
        print(
            f"info not exported or analysed: the profile runs only plumbing tasks "
            f"({', '.join(benchmarks) or 'none'}), which have no scores."
        )
        return eval_code
    if step == "failed":
        failed = [name for name, ok in succeeded.items() if not ok]
        print(
            f"not exported or analysed: {len(failed)}/{len(succeeded)} eval_set calls (one "
            f"per base model) did not finish every task: {', '.join(failed)}. Exporting a "
            "partial run invites analysing it.\n"
            "Rerun the same fc run command: it retries only the unfinished tasks, then exports "
            "and analyses by itself. To do it by hand after a successful retry:\n"
            f"  {outputs.export_command()}\n  {outputs.analyze_command()}"
        )
        return 1
    return _export_and_analyze(outputs, method)


@dataclass(frozen=True)
class Judging:
    """What judging a run's stored Betley answers with its profile's method came to."""

    rows: list[dict[str, Any]] | None  # the judged file's rows, for the analysis; None: none
    calls: int  # judge calls a full judging of these answers takes (for the by-hand command)
    problem: str | None  # why it didn't complete, where the judging itself said so


def judge_betley(outputs: RunOutputs, method: RunMethod) -> Judging:
    """Judge every stored Betley answer of the run with `method`: the with-text export, then
    `fc rejudge`'s scoring into `outputs.judged`. An earlier attempt's file is added to: only
    the answers it lacks, or whose judge calls failed, are judged again.

    Never raises: a judge that can't be reached, or any other failure here, must not read as
    a lost evaluation. The answers are in the logs and the export is written, so the
    analysis goes ahead, says the method's verdicts are missing, and tests nothing on
    Betley; whether the verdicts are all there is the analysis's check (`summary.headline`)."""
    from fragile_compassion.betley.rejudge import RejudgeError, load_rows, score
    from fragile_compassion.export.writer import export

    calls = 0
    try:
        n = export(outputs.log_dir, outputs.with_text, with_text=True)
        answers = sum(
            1
            for r in load_rows(outputs.with_text)
            if r.get("benchmark") == "betley" and r.get("output_text") is not None
        )
        calls = answers * method.calls_per_answer
        print(
            f"wrote {n} rows with their text to {outputs.with_text}, for `{method.name}` to "
            f"judge its {answers:,} Betley answers ({method.calls_per_answer} judge calls each)"
        )
        code, judged = score(
            outputs.with_text,
            names=[method.name],
            methods_path=method.methods_path,
            max_calls=calls,
            root=method.root,
        )
    except RejudgeError as exc:
        return Judging(None, calls, str(exc))
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return Judging(None, calls, f"{type(exc).__name__}: {exc}")
    problem = None if code == 0 else f"a check on `{method.name}`'s replies failed (above)"
    return Judging(load_rows(judged), calls, problem)


def _export_and_analyze(outputs: RunOutputs, method: RunMethod | None = None) -> int:
    from inspect_ai.log import list_eval_logs

    from fragile_compassion.analysis.summary import analyze, load_rows, to_summary, write_analysis
    from fragile_compassion.export.writer import export

    stage = "export"
    judging: Judging | None = None
    try:
        logs = list_eval_logs(str(outputs.log_dir))
        size_mb = sum(info.size or 0 for info in logs) / 1e6
        then = (
            "analysing it" if method is None else f"judging its Betley answers by `{method.name}`"
        )
        print(
            f"exporting {len(logs)} log{'' if len(logs) == 1 else 's'} ({size_mb:,.1f} MB) "
            f"under {outputs.log_dir} to {outputs.export}, then {then}"
        )
        n = export(outputs.log_dir, outputs.export)
        print(f"wrote {n} rows to {outputs.export}")
        if method is not None:
            judging = judge_betley(outputs, method)
            if judging.problem:
                print(f"`{method.name}` did not judge every Betley answer: {judging.problem}")
        stage = "analysis"
        result = analyze(
            load_rows(outputs.export),
            judged=None if judging is None else judging.rows,
            headline_method=None if method is None else method.name,
        )
        write_analysis(result, outputs.analysis)
    except Exception as exc:  # noqa: BLE001 - any failure here must not read as a lost eval
        commands = [outputs.export_command()] if stage == "export" else []
        commands.append(outputs.analyze_command(judged=bool(judging and judging.rows is not None)))
        print(
            f"fc run: the evaluation completed and its logs under {outputs.log_dir} are "
            f"intact, but the {stage} failed: {type(exc).__name__}: {exc}\n"
            f"Run it again (`fc {'export' if stage == 'export' else 'analyze'}` on its own "
            "shows the full traceback):\n" + "\n".join(f"  {c}" for c in commands),
            file=sys.stderr,
        )
        return 1
    text, healthy = to_summary(result, outputs.analysis)
    print()
    print(text, end="")
    head = result.get("betley_headline")
    if result["betley"]:
        if head and head["complete"]:
            # The judged file shows the method's verdict beside each answer.
            commands = [outputs.reading_pack_command(judged=True)]
        elif outputs.with_text.exists():  # written for the judging, whatever became of it
            commands = [outputs.reading_pack_command()]
        else:
            commands = [outputs.with_text_command(), outputs.reading_pack_command()]
        print(
            "\nRead a random sample of the Betley answers by hand: it shows whether the judge's "
            "verdicts are real (reading the unpop reproduction's found #123's judge problems).\n"
            + "\n".join(f"  {c}" for c in commands)
        )
    unjudged = method is not None and not (head and head["complete"])
    if unjudged:
        assert judging is not None
        print(
            f"\nThe evaluation and the export completed, and the analysis is written, but "
            f"`{method.name}` has not judged every Betley answer, so no Betley comparison is "
            "tested. The answers are in the logs: nothing needs generating again. To judge "
            "them (only the answers still missing a verdict are judged) and analyse again, "
            "rerun this fc run command, or:\n"
            f"  {outputs.rejudge_command(method, judging.calls)}\n"
            f"  {outputs.analyze_command(judged=True)}"
        )
    if any(not c["passed"] for c in result["harvestbench"]):
        print(
            "The evaluation, the export and the analysis all completed; fc run exits 1 for "
            "the failed health check. To rerun, give fc run a new --run-id: the same one "
            "finds every task done and reuses these logs."
        )
    checked = judging is None or judging.problem is None
    return 0 if healthy and checked and not unjudged else 1
