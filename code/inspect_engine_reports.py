"""List what the engine Word/RTF reports contain: test details and RMS values. No analysis is done here.

Usage: python inspect_engine_reports.py "data/engine/archives/Engine Journal Bearings Dataset.zip"
"""
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


def text_of(name, data):
    if name.lower().endswith(".docx"):
        xml = zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml").decode("utf8", "replace")
        text = re.sub(r"<[^>]+>", "", re.sub(r"</w:p>|<w:tab/>|</w:tc>", "\n", xml))
    else:
        rtf = data.decode("latin1")
        rtf = re.sub(r"[0-9a-fA-F\s]{400,}", " ", rtf)                 # drop embedded pictures
        rtf = re.sub(r"\\(par|cell|row|tab|line)\b ?", "\n", rtf)
        text = re.sub(r"\\'[0-9a-f]{2}|\\[a-zA-Z]+-?\d* ?|[{}]", "", rtf)
    return re.sub(r"\s*\n\s*", "\n", text)


def parse(job):
    zip_path, name = job
    parts = name.split("/")
    folder = lambda pattern: next((int(m[1]) for p in parts[:-1] if (m := re.match(pattern, p, re.I))), None)
    row = dict(file=parts[-1], path=name, set="additional" if "dditional" in name else "main",
               state="faulty" if "aulty" in name else "healthy", rpm=folder(r"(\d+)\s*RPM"),
               humidity=folder(r"(\d+)\s*%"), temp=folder(r"(-?\d+)\s*deg"))
    try:
        text = text_of(name, zipfile.ZipFile(zip_path).read(name))
        get = lambda pattern: (m[1].strip() if (m := re.search(pattern, text)) else None)
        row.update(customer=get(r"Customer:\s*(.*)"), data_file=get(r"Data:.*?([^\\\n]+\.vrd)"),
                   stored=get(r"Data stored on (.*)"), started=get(r"Test started (.*?), running"),
                   running=get(r"running for (\d+:\d+:\d+)"), control=get(r"Control:\s*([\d.]+)"))
        for ch in (1, 2, 3):
            m = re.search(rf"\nCh{ch}\n([\d.]+) G RMS\n([\d.]+) G RMS", text)
            row[f"ch{ch}_overall"], row[f"ch{ch}_inband"] = (float(m[1]), float(m[2])) if m else (None, None)
    except Exception as err:
        row["error"] = f"{type(err).__name__}: {err}"
    return row


def read_all(zip_path):
    names = [n for n in zipfile.ZipFile(zip_path).namelist()
             if n.lower().endswith((".docx", ".rtf")) and not n.split("/")[-1].startswith("~$")]
    with ProcessPoolExecutor(4) as pool:
        return pd.DataFrame(pool.map(parse, [(zip_path, n) for n in names], chunksize=8))


if __name__ == "__main__":
    t = read_all(sys.argv[1])
    pd.set_option("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 70, "display.max_columns", 30)
    print("Reports:", len(t), "| errors:", t.get("error", pd.Series(dtype=str)).dropna().tolist()[:5])
    print("Missing values:\n", t.isna().sum().to_string())
    print("Distinct source recordings:", t.data_file.nunique(), "| reports whose recording is used in more than one report:",
          int(t.data_file.duplicated(keep=False).sum()))
    print("\nReports per condition (main set):")
    print(t[t.set == "main"].pivot_table(index=["state", "rpm", "humidity"], columns="temp", values="file", aggfunc="count").to_string())
    t["test_started"] = t.started
    print("\nSeparate test runs per condition (main set):")
    print(t[t.set == "main"].pivot_table(index=["state", "rpm", "humidity"], columns="temp", values="test_started", aggfunc="nunique").to_string())
    print("\nTest days:")
    day = pd.to_datetime(t.started, format="mixed").dt.date
    print(t.groupby(["set", "state", "rpm", day]).size().to_string())
    if len(sys.argv) > 2:
        t.to_csv(sys.argv[2], index=False)
