"""Download and preprocess AG News (sparse CSR) for Dirichlet-Multinomial SVI benchmarking."""
from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from experiments.common.paths import DATA_DIR

OUT_DIR = DATA_DIR / "agnews"
TARGET_NAMES = np.asarray(["World", "Sports", "Business", "Sci/Tech"])
AGNEWS_URLS = {
    "train.csv": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
    "test.csv": "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
}


def _read_agnews_csv(path: Path) -> tuple[list[str], np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 3:
                continue
            cls_idx = int(row[0].strip()) - 1
            title = row[1].strip()
            desc = row[2].strip()
            texts.append(f"{title} {desc}".strip())
            labels.append(cls_idx)
    return texts, np.asarray(labels, dtype=np.int32)


def _load_agnews_raw(cache_dir: Path) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_csv = cache_dir / "train.csv"
    te_csv = cache_dir / "test.csv"

    if tr_csv.exists() and te_csv.exists():
        print(f"Loading cached AG News CSVs from {cache_dir}...", flush=True)
        tr_texts, y_tr = _read_agnews_csv(tr_csv)
        te_texts, y_te = _read_agnews_csv(te_csv)
        return tr_texts, y_tr, te_texts, y_te

    try:
        from datasets import load_dataset  # type: ignore

        print("Loading AG News via HuggingFace datasets...", flush=True)
        ds = load_dataset("ag_news")
        tr_texts = [ex["text"] for ex in ds["train"]]
        y_tr = np.asarray([ex["label"] for ex in ds["train"]], dtype=np.int32)
        te_texts = [ex["text"] for ex in ds["test"]]
        y_te = np.asarray([ex["label"] for ex in ds["test"]], dtype=np.int32)
        return tr_texts, y_tr, te_texts, y_te
    except Exception as exc:
        print(f"HuggingFace datasets unavailable ({exc}); downloading CSVs...", flush=True)

    for fname, url in AGNEWS_URLS.items():
        dst = cache_dir / fname
        if not dst.exists():
            print(f"Downloading {url} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)

    tr_texts, y_tr = _read_agnews_csv(tr_csv)
    te_texts, y_te = _read_agnews_csv(te_csv)
    return tr_texts, y_tr, te_texts, y_te


def _drop_empty_rows(X: sp.csr_matrix, y: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    keep = row_sums > 0
    return X[keep].tocsr(), y[keep]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocabs", nargs="+", type=int, default=[2000, 5000])
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--max-df", type=float, default=0.25)
    return ap.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_texts, y_tr_raw, te_texts, y_te_raw = _load_agnews_raw(OUT_DIR / "raw")
    print(
        f"Raw AG News docs: train={len(tr_texts)}, test={len(te_texts)}, "
        f"classes={len(TARGET_NAMES)}",
        flush=True,
    )

    for V in args.vocabs:
        vec = CountVectorizer(
            stop_words="english",
            min_df=int(args.min_df),
            max_df=float(args.max_df),
            max_features=int(V),
        )
        X_tr_sp = vec.fit_transform(tr_texts).astype(np.int32).tocsr()
        X_te_sp = vec.transform(te_texts).astype(np.int32).tocsr()

        X_tr_sp, y_tr = _drop_empty_rows(X_tr_sp, y_tr_raw)
        X_te_sp, y_te = _drop_empty_rows(X_te_sp, y_te_raw)

        vocab = np.asarray(vec.get_feature_names_out())
        out_path = OUT_DIR / f"agnews_v{int(V)}.npz"
        np.savez_compressed(
            out_path,
            X_tr_data=X_tr_sp.data,
            X_tr_indices=X_tr_sp.indices,
            X_tr_indptr=X_tr_sp.indptr,
            X_tr_shape=np.asarray(X_tr_sp.shape, dtype=np.int64),
            y_tr=y_tr,
            X_te_data=X_te_sp.data,
            X_te_indices=X_te_sp.indices,
            X_te_indptr=X_te_sp.indptr,
            X_te_shape=np.asarray(X_te_sp.shape, dtype=np.int64),
            y_te=y_te,
            vocab=vocab,
            target_names=TARGET_NAMES,
            min_df=np.int32(args.min_df),
            max_df=np.float64(args.max_df),
        )
        tr_counts = np.bincount(y_tr, minlength=len(TARGET_NAMES)).tolist()
        te_counts = np.bincount(y_te, minlength=len(TARGET_NAMES)).tolist()
        print(
            f"Saved {out_path}: X_tr={X_tr_sp.shape} (nnz={X_tr_sp.nnz}, "
            f"mean_len={X_tr_sp.sum(axis=1).mean():.1f}, counts={tr_counts}), "
            f"X_te={X_te_sp.shape} (nnz={X_te_sp.nnz}, "
            f"mean_len={X_te_sp.sum(axis=1).mean():.1f}, counts={te_counts})",
            flush=True,
        )


if __name__ == "__main__":
    main()
