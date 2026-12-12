"""Download and preprocess UCI Zoo categorical dataset."""
from __future__ import annotations

import ssl
import urllib.request

import numpy as np
import pandas as pd

from experiments.common.paths import DATA_DIR


def prepare_zoo():
    out_dir = DATA_DIR / "zoo"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/zoo/zoo.data"
    raw_path = out_dir / "zoo.data"
    if not raw_path.exists():
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = None
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(raw_path, "wb") as f:
            f.write(r.read())

    cols = [
        "animal_name", "hair", "feathers", "eggs", "milk", "airborne",
        "aquatic", "predator", "toothed", "backbone", "breathes",
        "venomous", "fins", "legs", "tail", "domestic", "catsize", "type",
    ]
    df = pd.read_csv(raw_path, header=None, names=cols)
    feat_cols = cols[1:-1]
    assert len(feat_cols) == 16
    assert len(df) == 101

    Y_int = np.empty((len(df), 16), dtype=np.int32)
    legs_levels = sorted(int(v) for v in df["legs"].unique())
    assert legs_levels == [0, 2, 4, 5, 6, 8], f"Unexpected legs levels: {legs_levels}"
    legs_map = {v: i + 1 for i, v in enumerate(legs_levels)}

    cat_sizes = []
    for j, c in enumerate(feat_cols):
        if c == "legs":
            Y_int[:, j] = df[c].map(legs_map).to_numpy(dtype=np.int32)
            cat_sizes.append(6)
        else:
            vals = df[c].to_numpy(dtype=np.int32)
            assert set(np.unique(vals)).issubset({0, 1}), f"Unexpected values in {c}: {np.unique(vals)}"
            Y_int[:, j] = vals + 1
            cat_sizes.append(2)

    y_true = df["type"].to_numpy(dtype=np.int32) - 1
    cat_sizes_arr = np.asarray(cat_sizes, dtype=np.int32)
    out_npz = out_dir / "zoo_clean.npz"
    np.savez(
        out_npz,
        Y_int=Y_int,
        y_true=y_true,
        cat_sizes=cat_sizes_arr,
        feat_names=np.asarray(feat_cols),
    )
    _, counts = np.unique(y_true, return_counts=True)
    print(f"Saved {out_npz}: Y_int={Y_int.shape}, cat_sizes={tuple(cat_sizes)}, class_counts={counts.tolist()}")


if __name__ == "__main__":
    prepare_zoo()
