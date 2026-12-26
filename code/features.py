"""Step 1: turn raw recordings into a table of simple features, one row per 1-second window.

SUBSTITUTE DATA: industrial ball bearings on a test rig (Paderborn University), NOT AUV thrusters.
"""
import hashlib
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from scipy.stats import kurtosis

FS = 64000          # samples per second (dataset measuring log)
FS_LOW = 3200       # simulated low-cost sensor rate = top rate of the ADXL345
MAX_WINDOWS = 4     # recordings last 4 s, so at most four 1-second windows

# Frequency bands in Hz. The first three also exist at 3.2 kHz sampling (limit 1.6 kHz).
BANDS = [(10, 400), (400, 800), (800, 1400), (1400, 5000), (5000, 10000), (10000, 20000)]
LOW_BANDS = BANDS[:3]

# SIMULATED noise (rms, in the units of the vibration file).
# ADXL345 datasheet Rev. E, pages 4 and 33: 0.75 LSB rms at 100 Hz, rising by sqrt(2) per
# doubling of the data rate, 3.9 mg per LSB  ->  0.75 * sqrt(3200/100) * 3.9 mg = 16.5 mg.
# The .mat files do not state the vibration unit, so both readings are tried.
ADXL_G = 0.75 * np.sqrt(3200 / 100) * 0.0039
NOISE = {
    "none": 0.0,
    "ADXL345 if file is in g": ADXL_G,
    "ADXL345 if file is in m/s2": ADXL_G * 9.81,
    "3x (m/s2)": 3 * ADXL_G * 9.81,
    "10x (m/s2)": 10 * ADXL_G * 9.81,
}
CHANNELS = {"vib": "vibration_1", "cur1": "phase_current_1", "cur2": "phase_current_2"}


def window_features(x, fs, bands, prefix):
    """RMS, kurtosis, crest factor and FFT band energies of one window."""
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    power = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2 / x.size ** 2
    freq = np.fft.rfftfreq(x.size, 1 / fs)
    out = {
        f"{prefix}_logrms": np.log10(rms),
        f"{prefix}_kurtosis": kurtosis(x, fisher=False),   # 3 = normal random noise
        f"{prefix}_crest": np.abs(x).max() / rms,
    }
    for lo, hi in bands:
        out[f"{prefix}_log{lo}-{hi}Hz"] = np.log10(power[(freq >= lo) & (freq < hi)].sum())
    return out


def odd_periods(current):
    """Count supply-current cycles whose length (in samples) is over 8% off the median.
    Zero means the signal is continuous, even where the file's own timestamps are wrong."""
    smooth = resample_poly(current, 1, 40)
    up = np.flatnonzero((smooth[:-1] < 0) & (smooth[1:] >= 0))
    zero = up + smooth[up] / (smooth[up] - smooth[up + 1])
    period = np.diff(zero)
    return int((np.abs(period / np.median(period) - 1) > 0.08).sum())


def read_recording(path):
    """Return one feature row per window for one .mat file."""
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    main = mat[path.stem]
    signal = {c.Name: np.asarray(c.Data, float) for c in main.Y}
    vib = signal["vibration_1"]
    info = dict(file=path.stem, bearing=path.parent.name, condition=path.stem[:11],
                temp=signal["temp_2_bearing_module"].mean(), speed=signal["speed"].mean(),
                n_samples=vib.size, odd_periods=odd_periods(signal["phase_current_1"]),
                hash=hashlib.md5(vib.tobytes()).hexdigest())

    vib_low = resample_poly(vib, 1, FS // FS_LOW)          # low-pass filter + keep 1 sample in 20
    rng = np.random.default_rng(zlib.crc32(path.stem.encode()))   # repeatable noise per file
    unit_noise = rng.standard_normal(vib_low.size)

    rows = []
    for w in range(min(MAX_WINDOWS, vib.size // FS)):
        row = dict(info, window=w)
        for prefix, name in CHANNELS.items():
            row.update(window_features(signal[name][w * FS:(w + 1) * FS], FS, BANDS, prefix))
        part = slice(w * FS_LOW, (w + 1) * FS_LOW)
        for i, level in enumerate(NOISE.values()):
            row.update(window_features(vib_low[part] + level * unit_noise[part], FS_LOW, LOW_BANDS, f"low{i}"))
        rows.append(row)
    return rows


def build(data_dir):
    files = sorted(Path(data_dir).rglob("*.mat"))
    if not files:
        raise SystemExit(f"No .mat files found in {data_dir}")
    with ProcessPoolExecutor(4) as pool:
        table = pd.DataFrame([r for rows in pool.map(read_recording, files, chunksize=8) for r in rows])
    # exact copies of a recording: keep the first, list the rest
    per_file = table.drop_duplicates("file")
    copies = per_file[per_file.hash.duplicated()].file
    return table[~table.file.isin(copies)].drop(columns="hash").reset_index(drop=True), list(copies)
