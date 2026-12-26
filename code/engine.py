"""Step 4 (REDUCED): temperature test on SUMMARY values from the engine reports.

The dataset holds no raw vibration, so this is NOT the Paderborn detector: only RMS levels are
available. SUBSTITUTE DATA: main journal bearings of a car engine on a shaker, NOT AUV thrusters.
"""
import re

import numpy as np
import pandas as pd

from inspect_engine_reports import read_all

TEMPS = [-10, 0, 15, 30, 45]
FEATURES = {"engine sensor": ["ch3_overall", "ch3_inband"],
            "all three channels": [f"ch{c}_{k}" for c in (1, 2, 3) for k in ("overall", "inband")]}
CELL = ["rpm", "humidity"]                    # comparisons are matched on these
FULL_LEVEL = 0.45                             # shaker target is 0.5 G; below this it was still starting up


def named_temps(filename):
    """Temperatures written in a file name, e.g. '4th at 30c' -> {30}."""
    return {int(x) for x in re.findall(r"at\s*(-?\d+)\s*c", filename, re.I)}


def load(zip_path):
    """One row per test run and condition, plus a log of everything left out."""
    t = read_all(zip_path)
    t = t[t["set"] == "main"].copy()
    t["day"] = pd.to_datetime(t.started, format="mixed").dt.strftime("%Y-%m-%d")
    t["control"] = t.control.astype(float)
    reason = pd.Series("", index=t.index)
    names = t.file.map(named_temps)
    wrong = [bool(n) and int(temp) not in n for n, temp in zip(names, t.temp)]
    reason[wrong] = "file name and folder give different temperatures"
    reason[t.control < FULL_LEVEL] = "shaker not at full level"
    rms = FEATURES["all three channels"]
    reason[(reason == "") & t[reason == ""].duplicated(rms + ["started"]).reindex(t.index, fill_value=False)] = "exact copy"
    left_out = t[reason != ""].assign(reason=reason[reason != ""])[["file", "state", *CELL, "temp", "day", "reason"]]
    t = t[reason == ""]
    keys = ["state", *CELL, "temp", "started", "day"]
    runs = t.groupby(keys, as_index=False).agg(**{c: (c, "median") for c in rms}, reports=("file", "size"))
    runs[rms] = np.log10(runs[rms])
    return runs.rename(columns={"started": "run"}), left_out


def fit_and_test(train, cal, test, cols):
    """Distance from the healthy mean of the same speed and humidity, in healthy standard deviations."""
    centre = train.groupby(CELL)[cols].mean()
    def residual(d):
        return d[cols].to_numpy() - centre.reindex(pd.MultiIndex.from_frame(d[CELL])).to_numpy()
    r = residual(train)
    spread = np.sqrt((r ** 2).sum(axis=0) / (len(r) - len(centre)))
    score = lambda d: np.sqrt(((residual(d) / spread) ** 2).mean(axis=1))
    cal_scores = score(cal)
    threshold = np.nanpercentile(cal_scores, 99)
    out = test[["state", *CELL, "temp", "run", "day"]].assign(ratio=score(test) / threshold)
    assert not set(train.run) & set(cal.run) and not (set(train.run) | set(cal.run)) & set(test.run)
    out = out[out.ratio.notna()]
    return out.assign(alarm=out.ratio > 1, n_train=len(train), n_cal=len(cal))


def split_runs(healthy, rng):
    """Within each speed and humidity, give about two thirds of the runs to training, the rest to calibration."""
    role = {}
    for _, g in healthy.groupby(CELL):
        runs = [r for r in rng.permutation(sorted(g.run.unique())) if r not in role]
        n_cal = max(1, round(len(runs) / 3))
        role.update({r: "cal" if i < n_cal else "train" for i, r in enumerate(runs)})
    r = healthy.run.map(role)
    return healthy[r == "train"], healthy[r == "cal"]


def experiments(d, seed, cols):
    rng = np.random.default_rng(seed)
    healthy, faulty = d[d.state == "healthy"], d[d.state == "faulty"]
    out = []
    # A: learn healthy at 30 C only. One 30 C run per speed and humidity is held back for testing.
    at30 = healthy[healthy.temp == 30]
    held = {rng.choice(sorted(g.run.unique())) for _, g in at30.groupby(CELL)}
    train, cal = split_runs(at30[~at30.run.isin(held)], rng)
    used = set(train.run) | set(cal.run)
    out.append(fit_and_test(train, cal, pd.concat([healthy[~healthy.run.isin(used)], faulty]), cols)
               .assign(experiment="A: trained at 30 C only"))
    # B: learn healthy at every temperature except the tested one.
    for temp in TEMPS:
        test_h = healthy[healthy.temp == temp]
        train, cal = split_runs(healthy[(healthy.temp != temp) & ~healthy.run.isin(test_h.run)], rng)
        out.append(fit_and_test(train, cal, pd.concat([test_h, faulty[faulty.temp == temp]]), cols)
                   .assign(experiment="B: trained on all other temperatures"))
    # C (control): same bearing state and temperatures, but a different day.
    early, late = healthy[healthy.day < "2022-05-25"], healthy[healthy.day >= "2022-05-25"]
    train, cal = split_runs(early, rng)
    out.append(fit_and_test(train, cal, late, cols).assign(experiment="C: healthy only, trained 21-22 May, tested 27 May"))
    return pd.concat(out).assign(seed=seed)


def run(zip_path, n_seeds=20):
    d, left_out = load(zip_path)
    dec = pd.concat([experiments(d, s, cols).assign(features=name)
                     for name, cols in FEATURES.items() for s in range(n_seeds)], ignore_index=True)
    dec["error"] = np.where(dec.state == "faulty", ~dec.alarm, dec.alarm)
    keys = ["experiment", "features", "temp", "state"]
    per_seed = dec.groupby([*keys, "seed"]).error.agg(["mean", "size"]).reset_index()
    summary = per_seed.groupby(keys).agg(min_rate=("mean", "min"), median_rate=("mean", "median"), max_rate=("mean", "max"),
                                         decisions_per_split=("size", "median")).reset_index()
    n = dec.groupby(keys).run.nunique().rename("distinct_test_runs").reset_index()
    summary = summary.merge(n, on=keys)
    summary["error_type"] = np.where(summary.state == "faulty", "missed fault", "false alarm")
    return d, left_out, dec, summary


def effect_sizes(d):
    """How much does the engine sensor's RMS change with temperature, with the day, and with the fault?

    Every pair is matched on speed and humidity. DESCRIPTIVE: added after seeing the detector results.
    """
    v = d.groupby(["state", "day", *CELL, "temp"], as_index=False).ch3_overall.median()
    session = np.select([(v.state == "healthy") & (v.day < "2022-05-25"), (v.state == "healthy"),
                         v.day.isin(["2022-05-26", "2022-05-27"])], ["healthy early", "healthy 27 May", "faulty 26-27 May"], "other")
    v = v.assign(session=session).groupby(["session", *CELL, "temp"]).ch3_overall.median()
    he, hl, fl = v["healthy early"], v["healthy 27 May"], v["faulty 26-27 May"]
    warm = lambda s: s.xs(45, level="temp") - s.xs(-10, level="temp")
    pairs = {"temperature: 45 C against -10 C (healthy, 21-22 May)": warm(he),
             "temperature: 45 C against -10 C (healthy, 27 May)": warm(hl),
             "day: 27 May against 21-22 May (healthy, same temperature)": hl - he,
             "fault: faulty 26-27 May against healthy 27 May (same temperature)": fl - hl}
    rows = []
    for name, diff in pairs.items():
        pct = 100 * (10 ** diff.dropna() - 1)
        rows.append(dict(comparison=name, median_change_percent=pct.median(), lower_quartile=pct.quantile(.25),
                         upper_quartile=pct.quantile(.75), smallest=pct.min(), largest=pct.max(), matched_pairs=len(pct)))
    return pd.DataFrame(rows)
