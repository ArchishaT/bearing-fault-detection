"""Rerun everything:  python run_all.py <folder of Paderborn .mat files> [<main engine dataset zip>]"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

import engine
import features
import figures
import paderborn as pb

OUT = Path(__file__).resolve().parent.parent
NOTE = "SUBSTITUTE DATA: Paderborn industrial ball bearings, not AUV thrusters"


ENGINE_NOTE = "SUBSTITUTE DATA: car engine journal bearings, summary RMS values only (no raw signals), not AUV thrusters"


def save(df, name, note=NOTE):
    df.assign(note=note).to_csv(OUT / "tables" / f"{name}.csv", index=False, float_format="%.4g")


def main():
    table, copies = features.build(sys.argv[1])
    # motor not running steadily = not the stated operating condition
    unsteady = table[table.odd_periods > 0].file.unique()
    table = table[table.odd_periods == 0].reset_index(drop=True)
    files = table.drop_duplicates("file")
    save(table, "features_per_window")
    print(f"{files.shape[0]} recordings, {len(table)} windows; copies removed: {copies}")
    print("Excluded, motor speed unsteady:", list(unsteady))
    print("Windows per recording:", table.groupby("file").size().value_counts().to_dict())

    main_run = pb.run(table)
    extra = pb.run(table, train_conditions=pb.CONDITIONS)
    rec = pd.concat([main_run, extra], ignore_index=True)
    save(rec, "decisions_per_recording")
    by_condition = pb.summarise(rec, ["trained_on", "sensors", "condition"])
    by_bearing = pb.summarise(rec, ["trained_on", "sensors", "condition", "unseen", "bearing"])
    save(by_condition, "summary_by_condition")
    save(by_bearing, "summary_by_bearing")

    # does the answer depend on which recordings were drawn for training?
    jobs = [(s, c) for s in range(20) for c in [(pb.BASE,), pb.CONDITIONS]]
    with ProcessPoolExecutor(4) as pool:
        seeds = pd.concat(pool.map(pb.run, [table] * len(jobs), *zip(*jobs)))
    per_seed = pb.summarise(seeds, ["trained_on", "sensors", "condition", "seed"])
    save(per_seed.groupby(["trained_on", "sensors", "condition", "group"], sort=False).error_rate
         .agg(["min", "median", "max"]).reset_index(), "sensitivity_to_random_split")
    pooled = pb.summarise(seeds, ["trained_on", "sensors", "seed"])
    pooled = (pooled.groupby(["trained_on", "sensors", "group"], sort=False)
              .agg(min_rate=("error_rate", "min"), median_rate=("error_rate", "median"), max_rate=("error_rate", "max"),
                   decisions_per_split=("decisions", "first"), splits=("seed", "nunique")).reset_index())
    save(pooled, "summary_all_conditions_20_splits")
    # the same for each bearing on its own: an average can hide which bearings are missed
    each = pb.summarise(seeds, ["trained_on", "sensors", "condition", "bearing", "seed"])
    each = each[each.group != "healthy, known bearing"]
    each = (each.groupby(["trained_on", "sensors", "condition", "bearing", "group"], sort=False)
            .agg(min_rate=("error_rate", "min"), median_rate=("error_rate", "median"), max_rate=("error_rate", "max"),
                 decisions_per_split=("decisions", "first")).reset_index())
    save(each.assign(fault=each.bearing.map(pb.FAULT), damage_level=each.bearing.map(pb.LEVEL), maker=each.bearing.map(figures.MAKER)), "summary_each_bearing_20_splits")
    figures.draw_all(table, rec, pooled, each, OUT / "figures")
    if len(sys.argv) > 2:
        run_engine(sys.argv[2])
    print("Tables and figures written to", OUT)


def run_engine(zip_path):
    """REDUCED temperature test on summary values."""
    data, left_out, decisions, summary = engine.run(zip_path)
    effects = engine.effect_sizes(data)
    for df, name in [(data, "engine_rms_log10_per_run"), (left_out, "engine_reports_left_out"), (summary, "engine_summary"),
                     (decisions[decisions.seed == 0], "engine_decisions_first_split"), (effects, "engine_effect_sizes")]:
        save(df, name, ENGINE_NOTE)
    figures.engine(effects, summary, OUT / "figures")
    print(f"Engine: {len(data)} run-and-condition values; {len(left_out)} reports left out")


if __name__ == "__main__":
    main()
