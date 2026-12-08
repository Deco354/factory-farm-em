"""A study's loss graph, drawn by `fc train validation-loss` beside validation-loss.md:
each run's training loss at every step (faint) and its validation loss at each eval step
(thick, with dots), one colour per arm, each run labelled at its end with its validation
loss at the first and last eval step.

`series` and `label_heights` decide what is drawn and where; `draw` only renders them.
It uses matplotlib's Figure directly, not pyplot, so it needs no display and changes no
global state: it runs on a box as on the laptop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.transforms import offset_copy

from fragile_compassion.finetune.train import read_loss_csv
from fragile_compassion.finetune.validation_loss import RunLoss

PNG_NAME = "loss.png"
# One per arm, in this order, never reused: eight hues chosen so that neighbouring ones
# stay apart for colour-blind readers. Several are pale on white, so every run is also
# named in text at its line's end.
ARM_COLOURS = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL_POINTS = 8.5
LABEL_GAP_POINTS = 26  # a two-line label and a little space


@dataclass(frozen=True)
class Series:
    """One run, as drawn."""

    run_id: str
    arm: str
    colour: str
    training: list[tuple[int, float]]  # (step, loss) from loss.csv
    # (step, validation loss); empty when the run's log had no evaluations, which
    # `fc train run` records as a validation_loss.csv with no rows
    validation: list[tuple[int, float]]

    @property
    def end(self) -> tuple[int, float]:
        """Where the label goes: the validation line's end, or the training line's."""
        return (self.validation or self.training)[-1]

    @property
    def label(self) -> str:
        if not self.validation:
            return f"{self.run_id}\nno validation loss logged"
        (_, first), (_, last) = self.validation[0], self.validation[-1]
        return f"{self.run_id}\n{first:.2f} → {last:.2f}"


def series(runs: Sequence[RunLoss]) -> list[Series]:
    """Each run's training and validation loss, coloured by arm, so every seed of an arm
    shares its colour. Arms that aren't controls take the first colours, then controls,
    each in run order: a study's treatment arm is blue."""
    in_order = sorted(runs, key=lambda r: r.variant == "control")  # stable: run order kept
    arms = list(dict.fromkeys(r.arm for r in in_order))
    if len(arms) > len(ARM_COLOURS):
        raise ValueError(f"{len(arms)} arms, more than the graph's {len(ARM_COLOURS)} colours")
    colour = dict(zip(arms, ARM_COLOURS, strict=False))
    out = []
    for r in runs:
        training = read_loss_csv((r.run_dir / "loss.csv").read_text("utf-8"))
        out.append(
            Series(
                run_id=r.run_id,
                arm=r.arm,
                colour=colour[r.arm],
                training=[(int(row["step"]), float(row["loss"])) for row in training],
                validation=[(row["step"], row["validation_loss"]) for row in r.rows],
            )
        )
    return out


def label_heights(ends: Sequence[float], gap: float) -> list[float]:
    """Heights for labels at the ends of lines that end at `ends`: each label as near its
    line's end as it can be, in the same order, and no two closer than `gap`. Labels that
    would overlap are spaced `gap` apart, centred on the mean of their lines' ends."""
    clusters: list[list[int]] = []  # runs of label indices, each in ascending order of end

    def centre(c: list[int]) -> float:
        return sum(ends[i] for i in c) / len(c)

    def bottom(c: list[int]) -> float:
        return centre(c) - gap * (len(c) - 1) / 2

    def top(c: list[int]) -> float:
        return bottom(c) + gap * (len(c) - 1)

    for i in sorted(range(len(ends)), key=lambda i: ends[i]):
        clusters.append([i])
        while len(clusters) > 1 and bottom(clusters[-1]) - top(clusters[-2]) < gap:
            last = clusters.pop()
            clusters[-1].extend(last)
    heights = [0.0] * len(ends)
    for c in clusters:
        for k, i in enumerate(c):
            heights[i] = bottom(c) + k * gap
    return heights


def draw(study: str, runs: Sequence[Series], out: Path) -> None:
    """Write the graph as a PNG."""
    fig = Figure(figsize=(9, 5.2), dpi=160, facecolor="white")
    ax = fig.add_subplot()
    for s in runs:
        ax.plot(*zip(*s.training, strict=True), color=s.colour, lw=1, alpha=0.35)
        if not s.validation:
            continue
        ax.plot(
            *zip(*s.validation, strict=True),
            color=s.colour,
            lw=2,
            marker="o",
            ms=5,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
    by_colour = sorted(runs, key=lambda s: ARM_COLOURS.index(s.colour))  # treatment first
    for arm, colour in dict.fromkeys((s.arm, s.colour) for s in by_colour):
        ax.plot([], [], color=colour, lw=2, marker="o", ms=5, label=arm)
    last_step = max(step for s in runs for step, _ in [*s.training, *s.validation])
    ax.set_xlim(0, last_step * 1.3)  # room for the labels
    ax.set_title(f"{study}: training and validation loss", loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel("training step", color=TEXT_2)
    ax.set_ylabel("loss", color=TEXT_2)
    ax.tick_params(colors=TEXT_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    if len({s.arm for s in runs}) > 1:
        ax.legend(frameon=False, fontsize=LABEL_POINTS, loc="upper right", labelcolor=TEXT)
    fig.text(
        0.01,
        0.01,
        "Thick lines with dots: loss on the validation set (pairs set aside, never trained on); "
        "labels give it at the first and last eval step.\nFaint lines: training loss at each "
        "step. One colour per arm.",
        fontsize=LABEL_POINTS,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    # The labels' spacing in data units, from the plot's height in points once laid out.
    low, high = ax.get_ylim()
    height_points = ax.get_window_extent().height * 72 / fig.dpi
    gap = (high - low) * LABEL_GAP_POINTS / height_points
    ends = [s.end[1] for s in runs]
    beside = offset_copy(ax.transData, fig=fig, x=8, y=0, units="points")
    for s, y in zip(runs, label_heights(ends, gap), strict=True):
        ax.text(
            s.end[0],
            y,
            s.label,
            transform=beside,
            va="center",
            fontsize=LABEL_POINTS,
            color=TEXT,
        )
    fig.savefig(out)
