"""Quality checks on the Paderborn recordings: timing, duplicates, measured conditions. No analysis.

Usage: python check_paderborn.py data/paderborn/extracted
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def check(path):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    main = mat[[k for k in mat if not k.startswith("__")][0]]
    y = {c.Name: c for c in main.Y}
    vib = np.asarray(y["vibration_1"].Data, float)
    t = np.asarray(main.X[int(y["vibration_1"].XIndex) - 1].Data, float)
    dt = np.diff(t)
    mean = lambda n: float(np.mean(y[n].Data))
    return dict(file=path.stem, bearing=path.parent.name, condition=path.stem[:11], samples=vib.size,
                time_samples=t.size, duration=t[-1] - t[0], rate=1 / np.median(dt), min_dt_us=dt.min() * 1e6,
                max_dt_us=dt.max() * 1e6, big_gaps=int((dt > 2 * np.median(dt)).sum()), backwards=int((dt <= 0).sum()),
                speed=mean("speed"), torque=mean("torque"), force=mean("force"), temp=mean("temp_2_bearing_module"),
                date=main.Description.General.DateTime, hash=hashlib.md5(vib.tobytes()).hexdigest(),
                vib_absmax=np.abs(vib).max(), at_max=int((np.abs(vib) == np.abs(vib).max()).sum()))


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).rglob("*.mat"))
    with ProcessPoolExecutor(4) as pool:
        d = pd.DataFrame(pool.map(check, files, chunksize=8))
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print("Duplicate vibration signals:", int(d.hash.duplicated().sum()))
    print("Signal/time length mismatches:", int((d.samples != d.time_samples).sum()))
    print(d[["samples", "duration", "rate", "min_dt_us", "max_dt_us", "big_gaps", "backwards", "vib_absmax", "at_max"]].describe().round(3).to_string())
    print("\nLongest and shortest:")
    print(d.sort_values("samples")[["file", "samples", "duration", "rate", "max_dt_us", "big_gaps", "backwards"]].iloc[[0, 1, -5, -4, -3, -2, -1]].to_string())
    print("\nMeasured conditions (mean of recordings; temp also min/max):")
    g = d.groupby(["condition", "bearing"])
    print(g.agg(speed=("speed", "mean"), torque=("torque", "mean"), force=("force", "mean"), temp=("temp", "mean"),
                tmin=("temp", "min"), tmax=("temp", "max"), first=("date", "first")).round(2).to_string())
