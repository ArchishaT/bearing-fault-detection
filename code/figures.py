"""Draw the figures from the result tables. Every figure states that the data is a substitute."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paderborn import DAMAGED, FAULT, HEALTHY, LEVEL

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
NOTE = "Substitute data: Paderborn industrial ball bearings on a test rig, not AUV thrusters."
CONDITION_NAMES = {"N15_M07_F10": "Baseline", "N09_M07_F10": "Slower speed",
                   "N15_M01_F10": "Lower torque", "N15_M07_F04": "Lower load"}
# manufacturer, from the fact sheet PDF supplied with each bearing
MAKER = {**{b: "IBU" for b in HEALTHY}, "KA22": "IBU",
         **{b: "FAG" for b in ["KA04", "KA15", "KB24", "KB27", "KI16", "KI21"]},
         **{b: "MTK" for b in ["KA16", "KA30", "KB23", "KI04", "KI14", "KI17", "KI18"]}}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": MUTED, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True})


def finish(fig, title, path, note=NOTE, top=0.86, bottom=0.2):
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, bottom * 0.3, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def dots(color, label):
    return Line2D([], [], marker="o", ls="", color=color, label=label, markersize=6)


def scores(rec, out):
    """Every test recording's score, relative to the alarm threshold."""
    rows = HEALTHY + DAMAGED
    names = [f"{b} healthy" for b in HEALTHY] + [f"{b} damaged" for b in DAMAGED]
    rec = rec[(rec.trained_on == "baseline only") & (rec.group != "healthy, known bearing")]
    fig, axes = plt.subplots(2, 4, figsize=(10, 10), sharey=True, sharex="row")
    rng = np.random.default_rng(0)
    for r, sensors in enumerate(["vibration", "current"]):
        for c, (cond, title) in enumerate(CONDITION_NAMES.items()):
            ax, d = axes[r, c], rec[(rec.sensors == sensors) & (rec.condition == cond)]
            y = d.bearing.map(rows.index) + rng.uniform(-0.28, 0.28, len(d))
            ax.scatter(d.ratio, y, s=9, alpha=0.6, lw=0, color=np.where(d.group == "damaged", ORANGE, BLUE))
            ax.axvline(1, color=INK, lw=1, ls="--")
            ax.set_xscale("log")
            ticks = [0.5, 1, 2, 5, 10] if r == 0 else [1, 3, 10, 30, 100]
            ax.set_xticks(ticks, [str(t) for t in ticks]); ax.minorticks_off()
            ax.set_yticks(range(len(rows)), names); ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_title(f"{sensors.capitalize()}: {title.lower()}", fontsize=9, loc="left")
            if r == 1:
                ax.set_xlabel("score / threshold")
    fig.legend(handles=[dots(BLUE, "Healthy bearing the detector never saw"), dots(ORANGE, "Damaged bearing"),
                        Line2D([], [], color=INK, ls="--", lw=1, label="Alarm threshold (right of line = alarm)")],
               loc="lower right", ncol=3, frameon=False, bbox_to_anchor=(1, 0.028), fontsize=8)
    finish(fig, "Unseen healthy bearings raise alarms too (trained on baseline only)", out / "fig1_scores.png",
           NOTE + f" Damaged recordings are scored once per rotation ({len(HEALTHY)} times).", bottom=0.3)


def training(summary, out):
    """Effect of training on every operating condition instead of baseline only."""
    groups = [("healthy, known bearing", "False alarms:\nhealthy, known bearing"),
              ("healthy, unseen bearing", "False alarms:\nhealthy, unseen bearing"), ("damaged", "Missed faults:\ndamaged bearings")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, sharex=True)
    for ax, sensors in zip(axes, ["vibration", "current", "both"]):
        for y, (g, _) in enumerate(groups):
            d = summary[(summary.sensors == sensors) & (summary.group == g)].set_index("trained_on")
            for trained, col, dy, text_dy in [("baseline only", BLUE, -0.1, -0.13), ("all four conditions", ORANGE, 0.1, 0.27)]:
                low, v, high = 100 * d.loc[trained, ["min_rate", "median_rate", "max_rate"]].astype(float)
                ax.plot([low, high], [y + dy] * 2, color=col, lw=2, zorder=1)
                ax.scatter(v, y + dy, s=60, color=col, zorder=2, edgecolor="white")
                ax.text(v, y + dy + text_dy, f"{v:.0f}%", ha="center", fontsize=8)
        ax.set_yticks(range(3), [n for _, n in groups]); ax.set_ylim(2.6, -0.5); ax.set_xlim(-8, 108)
        ax.set_title({"both": "Vibration + current"}.get(sensors, sensors.capitalize()), loc="left", fontsize=9)
        ax.set_xlabel("error rate, all four conditions pooled (%)")
    fig.legend(handles=[dots(BLUE, "Trained on baseline only"), dots(ORANGE, "Trained on all four conditions")],
               loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(1, 0.05), fontsize=8)
    finish(fig, "Training on more conditions cuts false alarms but misses more faults", out / "fig2_training.png",
           NOTE + " Dot = median, bar = range over 20 random splits.", bottom=0.35)


def lowcost(by_bearing, out):
    """SIMULATED cheap sensor: error rate against added noise, baseline condition, median of 20 splits."""
    names = [s for s in by_bearing.sensors.unique() if s.startswith("SIMULATED")]
    d = by_bearing[(by_bearing.trained_on == "baseline only") & (by_bearing.condition == "N15_M07_F10")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    level = d.bearing.map(LEVEL)
    small = sum(v == 1 for v in LEVEL.values())
    lines = [("False alarms, unseen healthy", BLUE, "o", d[d.group == "healthy, unseen bearing"]),
             (f"Missed, larger damage ({len(LEVEL) - small} bearings)", ORANGE, "s", d[level > 1]),
             (f"Missed, small damage ({small} bearings)", AQUA, "^", d[level == 1])]
    for label, color, mark, part in lines:
        rate = 100 * part.groupby("sensors").median_rate.mean()      # every bearing counts equally
        ax.plot(range(6), [rate[n] for n in ["vibration"] + names],
                color=color, marker=mark, lw=2, ms=8, mec="white", label=label, clip_on=False)
    ax.set_xticks(range(6), ["Original\n64 kHz", "3.2 kHz\nno noise", "3.2 kHz\n0.016", "3.2 kHz\n0.16", "3.2 kHz\n0.49", "3.2 kHz\n1.6"])
    ax.set_xlabel("simulated sensor and added noise (rms, in the file's own vibration units)")
    ax.set_ylabel("error rate (%)"); ax.set_ylim(0, 103)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3)
    finish(fig, "SIMULATED low-cost sensor: larger damage stays visible until the noise is high", out / "fig3_lowcost_simulation.png",
           NOTE + " Cheap sensor is simulated, not real.")


def missed_by_bearing(by_bearing, out):
    """How often each damaged bearing is missed: rows are bearings, columns are operating conditions."""
    fig, axes = plt.subplots(1, 4, figsize=(11, 6), sharey=True)
    order = sorted(DAMAGED, key=lambda b: (-LEVEL[b], b))        # largest damage first
    names = [f"{b}  size {LEVEL[b]}, {FAULT[b]}, {MAKER[b]}" for b in order]
    panels = [(s, t) for s in ("vibration", "current") for t in ("baseline only", "all four conditions")]
    for ax, (sensors, trained) in zip(axes, panels):
        d = by_bearing[(by_bearing.sensors == sensors) & (by_bearing.trained_on == trained)]
        grid = 100 * d.pivot(index="bearing", columns="condition", values="median_rate").loc[order, list(CONDITION_NAMES)].to_numpy(float)
        ax.imshow(grid, cmap="Oranges", vmin=0, vmax=130, aspect="auto")
        for (y, x), v in np.ndenumerate(grid):
            ax.text(x, y, f"{v:.0f}", ha="center", va="center", fontsize=8, color=INK)
        ax.set_xticks(range(4), [n.replace(" ", "\n") for n in CONDITION_NAMES.values()], fontsize=8)
        ax.set_yticks(range(len(names)), names); ax.grid(False)
        ax.axhline(sum(LEVEL[b] > 1 for b in order) - 0.5, color=INK, lw=1.5)
        ax.set_title(f"{sensors.capitalize()}\ntrained: {trained}", loc="left", fontsize=9)
    finish(fig, "Missed faults (%): vibration finds larger damage (above the line) but misses most small damage", out / "fig6_missed_by_bearing.png",
           NOTE + " Median of 20 random splits. 0 = always detected, 100 = always missed.", bottom=0.15)


def confounding(table, out):
    """Healthy bearings are 'spikier' than damaged ones here: the opposite of the textbook pattern."""
    d = table[table.condition == "N15_M07_F10"].groupby(["bearing", "file"], as_index=False)[["vib_kurtosis", "temp"]].median()
    rows = HEALTHY + DAMAGED
    maker = [f"healthy, {MAKER[b]}" for b in HEALTHY] + [f"damaged, {MAKER[b]}" for b in DAMAGED]
    y = d.bearing.map(rows.index) + np.random.default_rng(0).uniform(-0.2, 0.2, len(d))
    fig, axes = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    for ax, col, label in [(axes[0], "vib_kurtosis", "vibration kurtosis (3 = plain random noise)"),
                           (axes[1], "temp", "bearing module temperature (°C)")]:
        ax.scatter(d[col], y, s=18, alpha=0.7, lw=0, color=np.where(d.bearing.isin(DAMAGED), ORANGE, BLUE))
        ax.set_yticks(range(len(rows)), [f"{b} ({m})" for b, m in zip(rows, maker)]); ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlabel(label)
    axes[0].set_xlim(0)
    fig.legend(handles=[dots(BLUE, "Healthy"), dots(ORANGE, "Damaged")], loc="lower right", ncol=2, frameon=False,
               bbox_to_anchor=(1, 0.02), fontsize=8)
    finish(fig, "The bearings differ in more than damage (baseline condition)", out / "fig4_other_differences.png", bottom=0.35)


def larger_or_small(by_bearing, out):
    """Can faults be told from changed conditions? Errors by condition for four ways of training and sensing."""
    low = "SIMULATED low-cost, noise: ADXL345 if file is in "
    panels = [("vibration", "baseline only", "Full vibration sensor\ntrained: baseline only"),
              ("vibration", "all four conditions", "Full vibration sensor\ntrained: all four conditions"),
              (low + "g", "all four conditions", "SIMULATED low-cost, noise 0.016\ntrained: all four conditions"),
              (low + "m/s2", "all four conditions", "SIMULATED low-cost, noise 0.16\ntrained: all four conditions")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), sharey=True)
    for ax, (sensors, trained, title) in zip(axes, panels):
        d = by_bearing[(by_bearing.sensors == sensors) & (by_bearing.trained_on == trained)]
        level = d.bearing.map(LEVEL)
        for shift, color, mark, part in [(-0.2, BLUE, "o", d[level.isna()]), (0, ORANGE, "s", d[level > 1]), (0.2, AQUA, "^", d[level == 1])]:
            rate = 100 * part.groupby("condition").median_rate.mean().loc[list(CONDITION_NAMES)]     # bearings count equally
            ax.vlines(np.arange(4) + shift, 0, rate, color=color, lw=2)
            ax.scatter(np.arange(4) + shift, rate, color=color, marker=mark, s=45, zorder=3, clip_on=False)
        ax.set_xticks(range(4), [n.replace(" ", "\n") for n in CONDITION_NAMES.values()], fontsize=8)
        ax.set_ylim(0, 103); ax.set_title(title, loc="left", fontsize=9)
    axes[0].set_ylabel("error rate (%)")
    fig.legend(handles=[Line2D([], [], marker=m, ls="", color=c, label=n, markersize=6) for m, c, n in
                        [("o", BLUE, "False alarms, unseen healthy (6 bearings)"), ("s", ORANGE, "Missed, larger damage (5)"), ("^", AQUA, "Missed, small damage (9)")]],
               loc="lower right", ncol=3, frameon=False, bbox_to_anchor=(1, 0.05), fontsize=8)
    finish(fig, "Low-frequency features with broad training: few false alarms, larger damage still found", out / "fig7_larger_or_small.png",
           NOTE + " Median of 20 random splits.", bottom=0.4)


def draw_all(table, rec, pooled, by_bearing, out):
    scores(rec, out); training(pooled, out); lowcost(by_bearing, out); confounding(table, out)
    missed_by_bearing(by_bearing, out); larger_or_small(by_bearing, out)


def engine(effects, summary, out):
    """REDUCED temperature test: summary RMS values only, no raw vibration."""
    note = ("Substitute data: car engine journal bearings on a shaker, not AUV thrusters. Summary RMS values only, no raw vibration.\n"
            "Left: dot = median, bar = middle half of matched pairs. Right: dot = median, bar = range over 20 random splits.")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    names = ["Temperature: 45 vs -10 °C\n(healthy, 21-22 May)", "Temperature: 45 vs -10 °C\n(healthy, 27 May)",
             "Different day\n(healthy, 27 vs 21-22 May)", "Fault\n(faulty vs healthy, 26-27 May)"]
    for y, e in enumerate(effects.itertuples()):
        left.plot([e.lower_quartile, e.upper_quartile], [y, y], color=BLUE, lw=2)
        left.scatter(e.median_change_percent, y, s=60, color=BLUE, edgecolor="white", zorder=3)
        left.text(e.median_change_percent, y - 0.2, f"{e.median_change_percent:+.0f}%", ha="center", fontsize=8)
    left.axvline(0, color=INK, lw=1)
    left.set_yticks(range(len(names)), names); left.set_ylim(3.5, -0.6)
    left.set_xlabel("change in engine sensor RMS (%)")
    left.set_title("What changes the vibration level?", loc="left", fontsize=9)
    s = summary[(summary.features == "engine sensor") & summary.experiment.str.startswith("B")]
    for state, color, mark, label in [("healthy", BLUE, "o", "False alarms (healthy)"), ("faulty", ORANGE, "s", "Missed faults (faulty)")]:
        g = s[s.state == state].sort_values("temp")
        x = np.arange(len(g))
        right.vlines(x, 100 * g.min_rate, 100 * g.max_rate, color=color, lw=2)
        right.plot(x, 100 * g.median_rate, color=color, marker=mark, ms=8, mec="white", lw=1, label=label)
    right.set_xticks(range(5), ["-10", "0", "15", "30", "45"]); right.set_ylim(0, 105)
    right.set_xlabel("tested temperature (°C), left out of training"); right.set_ylabel("error rate (%)")
    right.set_title("Detector using RMS level only", loc="left", fontsize=9)
    right.legend(frameon=False, fontsize=8, loc="center right")
    finish(fig, "REDUCED temperature test: RMS level shifts more between days than with temperature or fault",
           out / "fig5_engine_temperature_reduced.png", note, bottom=0.3)
