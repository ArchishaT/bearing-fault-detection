"""Show the real structure of the Paderborn .mat files. No analysis is done here.

Usage: python inspect_paderborn.py data/paderborn/extracted
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def show(value, name, depth=0):
    """Print a nested MATLAB structure, one line per field."""
    pad = "  " * depth
    if isinstance(value, np.ndarray) and value.dtype == object:
        print(f"{pad}{name}: list of {value.size}")
        for i, item in enumerate(value.flat):
            show(item, f"[{i}]", depth + 1)
    elif hasattr(value, "_fieldnames"):
        print(f"{pad}{name}: struct")
        for field in value._fieldnames:
            show(getattr(value, field), field, depth + 1)
    elif isinstance(value, np.ndarray):
        print(f"{pad}{name}: array shape={value.shape} dtype={value.dtype} first={value.flat[:3] if value.size else '-'}")
    else:
        print(f"{pad}{name}: {str(value)[:120]!r}")


def load(path):
    """Return the one main structure stored in a file."""
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    return keys, mat[keys[0]]


def summarise(path):
    """Return (path, error, {channel: (samples, all finite?, constant?)})."""
    try:
        keys, main = load(path)
        channels = {}
        for ch in np.atleast_1d(main.Y):
            data = np.asarray(ch.Data, dtype=float)
            channels[str(ch.Name)] = (data.size, bool(np.isfinite(data).all()), bool(np.ptp(data) == 0))
        return path, None, channels
    except Exception as err:  # report unreadable files, never skip them silently
        return path, f"{type(err).__name__}: {err}", {}


def main():
    root = Path(sys.argv[1])
    files = sorted(root.rglob("*.mat"))
    print("Non-.mat files:", [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.suffix != ".mat"])
    print("Number of .mat files:", len(files))
    print("Files per bearing and condition:")
    for key, n in sorted(Counter((p.parent.name, p.stem[:11]) for p in files).items()):
        print("  ", *key, n)

    print("\nFull structure of", files[0].name)
    keys, first = load(files[0])
    print("top-level variables:", keys)
    show(first, keys[0])

    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(summarise, files, chunksize=8))
    print("\nUnreadable files:", [(p.name, e) for p, e, _ in results if e])
    print("Channel sets found:", Counter(tuple(c) for _, e, c in results if not e))
    names = sorted({n for _, _, c in results for n in c})
    for n in names:
        sizes = [c[n][0] for _, _, c in results if n in c]
        bad = [p.name for p, _, c in results if n in c and not c[n][1]]
        flat = [p.name for p, _, c in results if n in c and c[n][2]]
        print(f"  {n}: in {len(sizes)} files, samples min={min(sizes)} max={max(sizes)}, "
              f"non-finite={bad}, constant={flat[:5]} ({len(flat)})")


if __name__ == "__main__":
    main()
