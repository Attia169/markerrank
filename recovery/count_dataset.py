#!/usr/bin/env python3
# Read-only. Prints counts only, never data values.
# Counts the GDSC2 response table the cell-blind runs open, so the dataset
# sentence in Methods B rests on the file the runs actually read.

import glob, os, pickle

paths = sorted(set(glob.glob(os.path.expanduser("~/**/IC50_GDSC2ONLY.pkl"),
                             recursive=True)))
if not paths:
    print("IC50_GDSC2ONLY.pkl not found under your home directory")

for f in paths[:3]:
    print("====", f)
    try:
        with open(f, "rb") as h:
            d = pickle.load(h)
    except Exception as e:
        print("   could not read:", type(e).__name__, e)
        continue

    print("   object type:", type(d).__name__)

    # pandas table
    if hasattr(d, "shape") and hasattr(d, "columns"):
        print("   rows:", d.shape[0], " columns:", d.shape[1])
        cols = list(d.columns)[:12]
        print("   column names:", cols)
        for c in cols:
            try:
                n = d[c].nunique()
            except Exception:
                continue
            # only report columns that look like identifiers
            if n < d.shape[0]:
                print(f"      unique values in {c}: {n}")

    # plain array
    elif hasattr(d, "shape"):
        print("   shape:", d.shape)

    # list / tuple of things
    elif isinstance(d, (list, tuple)):
        print("   length:", len(d))
        for i, part in enumerate(d[:4]):
            s = getattr(part, "shape", None)
            print(f"      element {i}: {type(part).__name__}",
                  f"shape {s}" if s is not None else
                  f"len {len(part)}" if hasattr(part, "__len__") else "")

    # dictionary
    elif isinstance(d, dict):
        print("   keys:", list(d.keys())[:12])
        for k in list(d.keys())[:6]:
            v = d[k]
            s = getattr(v, "shape", None)
            print(f"      {k}: {type(v).__name__}",
                  f"shape {s}" if s is not None else
                  f"len {len(v)}" if hasattr(v, "__len__") else "")

print("==== done")
