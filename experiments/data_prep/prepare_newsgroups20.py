"""Download and preprocess 20 Newsgroups for Dirichlet-Multinomial SVI benchmarking."""
from __future__ import annotations

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer

from experiments.common.paths import DATA_DIR

OUT_DIR = DATA_DIR / "newsgroups20"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    te = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    print(f"Raw docs: train={len(tr.data)}, test={len(te.data)}, classes={len(tr.target_names)}")

    for V in (2000, 5000):
        vec = CountVectorizer(stop_words="english", min_df=5, max_df=0.5, max_features=V)
        X_tr_sp = vec.fit_transform(tr.data)
        X_te_sp = vec.transform(te.data)

        X_tr = X_tr_sp.toarray().astype(np.int32)
        X_te = X_te_sp.toarray().astype(np.int32)
        y_tr = np.asarray(tr.target, dtype=np.int32)
        y_te = np.asarray(te.target, dtype=np.int32)

        keep_tr = X_tr.sum(axis=1) > 0
        keep_te = X_te.sum(axis=1) > 0
        X_tr, y_tr = X_tr[keep_tr], y_tr[keep_tr]
        X_te, y_te = X_te[keep_te], y_te[keep_te]

        vocab = np.asarray(vec.get_feature_names_out())
        out_path = OUT_DIR / f"ng20_v{V}.npz"
        np.savez_compressed(
            out_path,
            X_tr=X_tr,
            y_tr=y_tr,
            X_te=X_te,
            y_te=y_te,
            vocab=vocab,
            target_names=np.asarray(tr.target_names),
        )
        print(
            f"Saved {out_path.name}: X_tr={X_tr.shape} (mean len={X_tr.sum(axis=1).mean():.1f}), "
            f"X_te={X_te.shape} (mean len={X_te.sum(axis=1).mean():.1f}), "
            f"K_true={len(np.unique(y_tr))}"
        )


if __name__ == "__main__":
    main()
