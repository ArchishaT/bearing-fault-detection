"""Show what the engine CSV files really contain. No analysis is done here.

Usage: python inspect_engine.py "data/engine/archives/Engine Journal Bearings Dataset 2.zip"
"""
import hashlib
import io
import re
import sys
import zipfile

import numpy as np
import pandas as pd


def read_all(zip_path):
    rows, frames = [], {}
    z = zipfile.ZipFile(zip_path)
    for info in z.infolist():
        name = info.filename
        if not name.lower().endswith(".csv"):
            continue
        parts = name.split("/")
        row = dict(file=parts[-1], path=name, state="faulty" if "aulty" in name else "healthy" if "ealthy" in name else "?",
                   extra="dditional" in name, rpm=next((int(m[1]) for p in parts if (m := re.match(r"(\d+)\s*RPM", p, re.I))), None),
                   humidity=next((int(m[1]) for p in parts if (m := re.match(r"(\d+)\s*%", p))), None),
                   temp=next((int(m[1]) for p in parts[:-1] if (m := re.match(r"(-?\d+)\s*deg", p, re.I))), None))
        data = z.read(info)
        try:
            d = pd.read_csv(io.BytesIO(data)).apply(pd.to_numeric, errors="coerce").dropna(how="all")
            step = np.diff(d["Time"])
            ch = d[[f"Channel {i}" for i in range(1, 5)]]
            row.update(md5=hashlib.md5(data).hexdigest(), rows=len(d), columns="|".join(d.columns), t_end=d["Time"].max(),
                       median_step=np.median(step), backwards=int((step < 0).sum()), lowest_channel_value=ch.min().min(),
                       demand_end=d["Demand 1"].iloc[-1], rows_at_full=int((d["Demand 1"] > 0.45).sum()),
                       **{f"ch{i}_end": d[f"Channel {i}"].iloc[-20:].median() for i in range(1, 4)},
                       k3_end=d["Channel 3 Kurtosis"].iloc[-20:].median())
            frames[name] = d
        except Exception as err:
            row["error"] = f"{type(err).__name__}: {err}"
        rows.append(row)
    return pd.DataFrame(rows), frames


if __name__ == "__main__":
    t, _ = read_all(sys.argv[1])
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300, "display.max_colwidth", 60)
    print("CSV files:", len(t), "| unreadable:", t.get("error", pd.Series(dtype=str)).dropna().tolist())
    print("Exact copies:", int(t.md5.duplicated().sum()), "| different column layouts:", t["columns"].nunique())
    print(t[["rows", "t_end", "median_step", "backwards", "lowest_channel_value", "demand_end", "rows_at_full",
             "ch1_end", "ch2_end", "ch3_end", "k3_end"]].describe().round(4).to_string())
    print("\nFiles per condition:")
    print(t.pivot_table(index=["extra", "state", "rpm", "humidity"], columns="temp", values="file", aggfunc="count", dropna=True).to_string())
