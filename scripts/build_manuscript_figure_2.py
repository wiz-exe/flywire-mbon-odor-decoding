"""Build the three-panel manuscript figure from archived pilot result tables."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEST = ROOT / "manuscript" / "figures"


@dataclass(frozen=True)
class Point:
    panel: str
    pilot: int
    cohort: str
    blocks: int
    observations: int
    observation_unit: str
    reader: str
    outcome: str
    displayed_unit: str
    estimate_fraction: float
    ci95_lower_fraction: float
    ci95_upper_fraction: float
    source: str

    @property
    def plotted(self):
        """Source fractions in percent (rates) or percentage points (differences)."""
        return 100 * self.estimate_fraction, 100 * self.ci95_lower_fraction, 100 * self.ci95_upper_fraction


def read_csv(relative):
    with (RESULTS / relative).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def make_point(panel, pilot, cohort, blocks, observations, unit, reader, outcome,
               displayed_unit, row, fields, source):
    estimate, low, high = (float(row[field]) for field in fields)
    if not low <= estimate <= high:
        raise ValueError(f"Unexpected confidence interval for {panel}, {pilot}, {outcome}")
    return Point(panel, pilot, cohort, int(blocks), int(observations), unit,
                 reader, outcome, displayed_unit, estimate, low, high, f"results/{source}")


def get_data():
    ranking_file = "pilot_91/comparison.csv"
    ranking = sorted(read_csv(ranking_file), key=lambda row: int(row["pilot"]))
    if [row["pilot"] for row in ranking] != ["48", "91"]:
        raise ValueError("Expected the historical and confirmation rows for panel A")
    points_a = [make_point(
        "A", int(row["pilot"]), row["archive"], row["blocks"], row["pairs"],
        "same-recipient donor pairs", "Pilot 48 chemical input minus Pilot 46 target spikes",
        "paired ranking-rate difference", "percentage points", row, ("estimate", "lo95", "hi95"),
        ranking_file) for row in ranking]

    pairing_file = "pilot_90/summary.csv"
    def overall_by_reader(rows):
        return {(row["reader"], row["metric"]): row for row in rows
                if row["duration_ms"] == "all" and row["input_odor"] == "all"}

    summary = overall_by_reader(read_csv(pairing_file))
    counts = overall_by_reader(read_csv("pilot_90/rank_counts.csv"))
    blocks = json.loads((RESULTS / "pilot_89/decision.json").read_text(encoding="utf-8-sig"))["blocks"]
    points_b = []
    for reader in ("pilot51", "pilot48"):
        for scheme in ("same_block", "different_block"):
            key = reader, scheme
            row = summary[key]
            tally = counts[key]
            rate = (int(tally["wins"]) + 0.5 * int(tally["ties"])) / int(tally["total"])
            if abs(rate - float(row["estimate"])) > 1e-12:
                raise ValueError(f"Ranking counts disagree with rate for {key}")
            points_b.append(make_point(
                "B", 90, "89", blocks, tally["total"], "condition-matched donor pairs",
                reader.replace("pilot", "Pilot ") + " chemical input", scheme, "percent", row,
                ("estimate", "lo95", "hi95"), pairing_file))

    accuracy_file = "pilot_89/comparison.csv"
    accuracy = sorted(read_csv(accuracy_file), key=lambda row: int(row["pilot"]))
    if [row["pilot"] for row in accuracy] != ["54", "89"]:
        raise ValueError("Expected the historical and confirmation rows for panel C")
    original_archive = json.loads((RESULTS / "pilot_54/decision.json").read_text(encoding="utf-8-sig"))["test_pilot"]
    points_c = []
    for reader, name in (("source", "Source MBONs"), ("chemical", "Chemical input"),
                         ("spike", "Target spikes"), ("contrast", "Chemical input minus target spikes")):
        contrast = reader == "contrast"
        fields = ("chemical_minus_spike_ba", "primary_lo95", "primary_hi95") if contrast else (
            f"{reader}_ba", f"{reader}_lo95", f"{reader}_hi95")
        for row in accuracy:
            pilot = int(row["pilot"])
            points_c.append(make_point(
                "C", pilot, str(original_archive if pilot == 54 else pilot), row["blocks"],
                row["presentations"], "single donor presentations", name,
                "paired balanced-accuracy difference" if contrast else "balanced accuracy",
                "percentage points" if contrast else "percent", row, fields, accuracy_file))
    return points_a, points_b, points_c


COLOR = "#075e63"
HISTORICAL = "#586374"
INK = "#172832"
MUTED = "#485965"
WIDTH, HEIGHT = 7.48, 9.01
LEFT = 0.16
GROUP2 = 1.58
PLOT_L, PLOT_R = 2.70, 5.08
NUMERIC = 5.35


def page_text(fig, x, top, text, **kw):
    fig.text(x / WIDTH, 1 - top / HEIGHT, text, ha="left", va="top", **kw)


def panel_title(fig, letter, title, rule, top):
    page_text(fig, LEFT, top, letter, size=14, weight="bold", color=COLOR)
    page_text(fig, LEFT + 0.37, top + 0.009, title, size=13, weight="bold", color=INK)
    page_text(fig, LEFT + 0.37, top + 0.30, rule, size=8.4, color=MUTED)


def forest(fig, data, top, height, left_labels, right_labels, headers, limits, ticks, xlabel,
           reference, specified_decimals):
    ax = fig.add_axes([PLOT_L / WIDTH, 1 - (top + height) / HEIGHT,
                       (PLOT_R - PLOT_L) / WIDTH, height / HEIGHT])
    ax.set_xlim(limits)
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xlabel(xlabel, fontsize=8.4, color=INK, labelpad=3)
    ax.tick_params(axis="x", length=2.5, width=0.65, colors=MUTED, pad=2.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set(linewidth=0.7, color="#93a1a9")
    for tick in ticks:
        if tick != reference:
            ax.axvline(tick, color="#e7ebed", lw=0.65, zorder=0)
    ax.axvline(reference, color="#7c8992", lw=0.85, ls=(0, (2.5, 2.5)), zorder=1)
    for x, title in zip((LEFT, GROUP2, NUMERIC), headers):
        page_text(fig, x, top - 0.19, title, size=8.0, color=MUTED, weight="bold")

    row_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    def row_text(x, y, value, **style):
        ax.text(x / WIDTH, y, value, transform=row_coordinates, va="center", ha="left",
                clip_on=False, **style)

    for y, label in left_labels:
        row_text(LEFT, y, label, size=8.8, color=INK)
    for i, (point, label, decimals) in enumerate(zip(data, right_labels, specified_decimals, strict=True)):
        estimate, lo, hi = point.plotted
        current = point.cohort == "89"
        color = COLOR if current else HISTORICAL
        ax.errorbar(estimate, i, xerr=[[estimate-lo], [hi-estimate]], fmt="D" if current else "o",
                    ms=4.6, mfc=color if current else "white", mec=color, mew=1.0,
                    ecolor=color, elinewidth=1.45, capsize=2.8, zorder=3)
        row_text(GROUP2, i, label, size=8.4, color=INK)
        sign = "+" if point.displayed_unit == "percentage points" else ""
        numeric = f"{estimate:{sign}.{decimals}f}  [{lo:.{decimals}f}, {hi:.{decimals}f}]"
        row_text(NUMERIC, i, numeric, size=8.4, color=color)


def draw(data_a, data_b, data_c):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "flygwt-fig2",
    })
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    panel_title(fig, "A", "Donor ranking within the same recipient",
                "A pair is correct when the A donor scores higher than the B donor for that recipient.", 0.12)
    forest(fig, data_a, 0.89, 0.53, [(0, "Pilot 48"), (1, "Pilot 91")],
           [f"{p.observations:,}" for p in data_a], ("Analysis", "Donor pairs", "Difference [95% CI]"),
           (-0.5, 13.5), (0, 4, 8, 12), "Chemical input − target spikes (pp)", 0, (2, 2))

    panel_title(fig, "B", "Donor ranking within and across blocks (Pilot 90)",
                "Count a pair as correct when A scores above B. Match recipient odor and duration in both schemes.", 1.97)
    forest(fig, data_b, 2.75, 1.06, [(0.5, "Pilot 51"), (2.5, "Pilot 48")],
           ["Same block", "Different blocks"] * 2, ("Chemical reader", "Donor pairing", "Rate [95% CI]"),
           (48.9, 63.0), (50, 54, 58, 62), "Correct donor rankings (%)", 50, (2, 2, 2, 4))

    panel_title(fig, "C", "Donor classification from a single presentation",
                "A score above the reader’s fixed threshold selects A. Accuracy gives A and B equal weight.", 4.35)
    forest(fig, data_c[:6], 5.15, 1.60, [(0.5, "Source MBONs"), (2.5, "Chemical input"), (4.5, "Target spikes")],
           [f"Pilot {p.pilot}" for p in data_c[:6]], ("Readout", "Analysis", "Accuracy [95% CI]"),
           (48.6, 58), (50, 52, 54, 56, 58), "Balanced accuracy (%)", 50, (2,) * 6)
    forest(fig, data_c[6:], 7.52, 0.53, [(0.5, "Input − spikes")],
           [f"Pilot {p.pilot}" for p in data_c[6:]], ("Paired contrast", "Analysis", "Difference [95% CI]"),
           (-0.08, 1.22), (0, 0.4, 0.8, 1.2), "Accuracy difference (pp)", 0, (3, 3))

    page_text(fig, LEFT, 8.57,
              "Whiskers show 95% complete-block bootstrap CIs. Ties receive half credit. pp = percentage points.",
              size=8.1, color=MUTED)
    page_text(fig, LEFT, 8.75, "Diamonds mark the cohort shared by Pilots 89–91. Open circles mark the earlier cohorts.",
              size=8.1, color=MUTED)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(DEST / f"figure_2.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def main():
    data = get_data()
    DEST.mkdir(parents=True, exist_ok=True)
    rows = [asdict(point) for panel in data for point in panel]
    with (DEST / "figure_2_source_data.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    draw(*data)


if __name__ == "__main__":
    main()
