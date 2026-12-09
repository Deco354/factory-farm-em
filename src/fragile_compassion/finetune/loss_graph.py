"""A study's loss graph, drawn by `fc train validation-loss` beside validation-loss.md:
one panel per run (each training set and seed), each with two lines, the training loss at
every step and the validation loss at each eval step, on one loss scale for every panel so
arms can be compared across them.

`series` and `panel_grid` decide what is drawn and where; `draw` only renders them.
It uses matplotlib's Figure directly, not pyplot, so it needs no display and changes no
global state: it runs on a box as on the laptop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure

from fragile_compassion.finetune.train import read_loss_csv
from fragile_compassion.finetune.validation_loss import RunLoss

PNG_NAME = "loss.png"
# The same two colours in every panel: a neighbouring pair that stays apart for
# colour-blind readers. Orange is pale on white, so each panel's legend names both lines.
TRAINING, VALIDATION = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PANEL_INCHES = (4.6, 3.4)


@dataclass(frozen=True)
class Series:
    """One run, as drawn in its panel."""

    run_id: str
    arm: str
    seed: int
    control: bool
    training: list[tuple[int, float]]  # (step, loss) from loss.csv
    # (step, validation loss); empty when the run's log had no evaluations, which
    # `fc train run` records as a validation_loss.csv with no rows
    validation: list[tuple[int, float]]

    @property
    def title(self) -> str:
        return f"{self.run_id} (control)" if self.control else self.run_id

    @property
    def validation_label(self) -> str:
        """The validation line's legend entry: where it started and ended."""
        if not self.validation:
            return "no validation loss logged"
        (_, first), (_, last) = self.validation[0], self.validation[-1]
        return f"validation loss ({first:.2f} → {last:.2f})"


def series(runs: Sequence[RunLoss]) -> list[Series]:
    """Each run's training and validation loss, in panel order: arms that aren't controls
    first, then controls, each in run order."""
    out = []
    for r in sorted(runs, key=lambda r: r.variant == "control"):  # stable: run order kept
        training = read_loss_csv((r.run_dir / "loss.csv").read_text("utf-8"))
        out.append(
            Series(
                run_id=r.run_id,
                arm=r.arm,
                seed=r.seed,
                control=r.variant == "control",
                training=[(int(row["step"]), float(row["loss"])) for row in training],
                validation=[(row["step"], row["validation_loss"]) for row in r.rows],
            )
        )
    return out


def panel_grid(runs: Sequence[Series]) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """((rows, columns), each run's (row, column)). With one seed, the arms side by side
    in one row; with several, a row per arm and a column per seed, so a column holds one
    seed's arms and a row one arm's seeds. A cell no run fills stays empty."""
    arms = list(dict.fromkeys(s.arm for s in runs))
    seeds = sorted({s.seed for s in runs})
    if len(seeds) == 1:
        return (1, len(arms)), [(0, arms.index(s.arm)) for s in runs]
    return (len(arms), len(seeds)), [(arms.index(s.arm), seeds.index(s.seed)) for s in runs]


def draw(study: str, runs: Sequence[Series], out: Path) -> None:
    """Write the graph as a PNG."""
    (rows, cols), cells = panel_grid(runs)
    fig = Figure(
        figsize=(PANEL_INCHES[0] * cols, PANEL_INCHES[1] * rows + 0.9),
        dpi=160,
        facecolor="white",
        layout="constrained",
    )
    grid = fig.subplots(rows, cols, sharex=True, sharey=True, squeeze=False)
    for ax in grid.flat:
        ax.set_visible(False)  # until a run fills it
    for s, (row, col) in zip(runs, cells, strict=True):
        ax = grid[row][col]
        ax.set_visible(True)
        ax.plot(*zip(*s.training, strict=True), color=TRAINING, lw=1, label="training loss")
        ax.plot(
            *(zip(*s.validation, strict=True) if s.validation else ([], [])),
            color=VALIDATION,
            lw=2,
            marker="o",
            ms=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=s.validation_label,
        )
        ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=TEXT)
        ax.set_title(s.title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("training step", color=TEXT_2)
        ax.set_ylabel("loss", color=TEXT_2)
        ax.tick_params(colors=TEXT_2, labelleft=True, labelbottom=True)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.suptitle(study, x=0.01, ha="left", color=TEXT)
    fig.supxlabel(
        "Validation loss: on pairs set aside, never trained on;\n"
        "measured at each dot. Training loss: each step's batch.\n"
        "Every panel has the same loss scale.",
        fontsize=8.5,
        color=TEXT_2,
        x=0.01,
        ha="left",
    )
    fig.savefig(out)
