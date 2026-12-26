"""Step 3: the Paderborn experiments. A recording is always wholly in ONE of train / calibration / test."""
import numpy as np
import pandas as pd

from detector import HealthyDistance, one_decision_per_recording
from features import NOISE

HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
# All 14 bearings with real (not artificial) damage: Lessmeier et al. 2016, Table 5.
FAULT = {"KA04": "outer ring", "KA15": "outer ring", "KA16": "outer ring", "KA22": "outer ring", "KA30": "outer ring",
         "KB23": "both rings", "KB24": "both rings", "KB27": "both rings",
         "KI04": "inner ring", "KI14": "inner ring", "KI16": "inner ring", "KI17": "inner ring", "KI18": "inner ring",
         "KI21": "inner ring"}
# Size of the damage, level 1 (smallest) to 3, from the same table.
LEVEL = {"KA04": 1, "KA15": 1, "KA16": 2, "KA22": 1, "KA30": 1, "KB23": 2, "KB24": 3, "KB27": 1,
         "KI04": 1, "KI14": 1, "KI16": 3, "KI17": 1, "KI18": 2, "KI21": 1}
DAMAGED = list(FAULT)
BASE = "N15_M07_F10"
CONDITIONS = [BASE, "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]
N_TRAIN, N_CAL = 8, 6       # of the 20 recordings per bearing and condition; the last 6 are for testing


def sensor_sets(table):
    col = lambda *prefixes: [c for c in table.columns if c.split("_")[0] in prefixes]
    sets = {"vibration": col("vib"), "current": col("cur1", "cur2"), "both": col("vib", "cur1", "cur2")}
    for i, name in enumerate(NOISE):
        sets[f"SIMULATED low-cost, noise: {name}"] = col(f"low{i}")
    return sets


def assign_roles(table, seed):
    """Randomly give each recording a role: train, calibration or test."""
    rng = np.random.default_rng(seed)
    role = {}
    for _, files in table.drop_duplicates("file").groupby(["bearing", "condition"]).file:
        for i, f in enumerate(rng.permutation(sorted(files))):
            role[f] = "train" if i < N_TRAIN else "calibration" if i < N_TRAIN + N_CAL else "test"
    return table.file.map(role)


def run(table, seed=0, train_conditions=(BASE,), sets=None):
    """Rotate the unseen healthy bearing; return one row per tested recording."""
    role = assign_roles(table, seed)
    results = []
    for name, cols in sensor_sets(table).items():
        if sets and name not in sets:
            continue
        for unseen in HEALTHY:
            known = table.bearing.isin([b for b in HEALTHY if b != unseen])
            learn = known & table.condition.isin(train_conditions)
            det = HealthyDistance().fit(table.loc[learn & (role == "train"), cols],
                                        table.loc[learn & (role == "calibration"), cols])
            # test: every recording of the unseen healthy and damaged bearings,
            # plus the held-back recordings of the known healthy bearings
            test = table[~known | (known & (role == "test"))]
            rec = one_decision_per_recording(test, det.score(test[cols]), det.threshold)
            rec["group"] = np.where(rec.bearing.isin(DAMAGED), "damaged",
                                    np.where(rec.bearing == unseen, "healthy, unseen bearing", "healthy, known bearing"))
            results.append(rec.assign(sensors=name, unseen=unseen, seed=seed,
                                      trained_on="baseline only" if len(train_conditions) == 1 else "all four conditions"))
    return pd.concat(results, ignore_index=True)


def summarise(rec, by):
    """Counts and rates. Error = alarm on a healthy bearing, or no alarm on a damaged one."""
    rec = rec.assign(error=np.where(rec.group == "damaged", ~rec.alarm, rec.alarm))
    out = rec.groupby(by + ["group"], sort=False).agg(
        errors=("error", "sum"), decisions=("error", "size"), distinct_recordings=("file", "nunique"),
        median_score_over_threshold=("ratio", "median")).reset_index()
    out["error_type"] = np.where(out.group == "damaged", "missed fault", "false alarm")
    out["error_rate"] = out.errors / out.decisions
    return out
