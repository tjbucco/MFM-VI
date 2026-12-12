"""Download, verify, and provide zero-leakage preprocessing for Zhengmix8eq scRNA-seq UMI counts."""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

from dynmfm_vi.samplers.r_bridge import find_rscript
from experiments.common.paths import DATA_DIR

OUT_DIR = DATA_DIR / "zhengmix8eq"
RAW_NPZ = OUT_DIR / "zhengmix8eq_raw.npz"


def _export_via_r(tmp_dir: Path, rscript_exe: str | None = None) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Export raw counts, phenoid labels, and gene names from Bioconductor Zhengmix8eq."""
    rscript = find_rscript(rscript_exe)
    mtx_path = tmp_dir / "counts.mtx"
    meta_path = tmp_dir / "labels.csv"
    genes_path = tmp_dir / "genes.txt"

    r_code = r"""
args <- commandArgs(trailingOnly = TRUE)
mtx_path <- args[1]
meta_path <- args[2]
genes_path <- args[3]

suppressPackageStartupMessages({
  library(Matrix)
  library(SingleCellExperiment)
})

if (requireNamespace("DuoClustering2018", quietly = TRUE)) {
  sce <- DuoClustering2018::sce_full_Zhengmix8eq()
} else {
  suppressPackageStartupMessages(library(ExperimentHub))
  eh <- ExperimentHub()
  sce <- eh[["EH1532"]]
}

cnt <- counts(sce)
if (!inherits(cnt, "dgCMatrix")) {
  cnt <- Matrix::Matrix(cnt, sparse = TRUE)
}
# Transpose to (N_cells, N_genes)
cnt_t <- Matrix::t(cnt)
Matrix::writeMM(cnt_t, file = mtx_path)

phenoid <- as.character(colData(sce)[["phenoid"]])
if (any(is.na(phenoid))) {
  stop("Found NA values in colData(sce)$phenoid")
}
write.csv(data.frame(phenoid = phenoid, stringsAsFactors = FALSE),
          file = meta_path, row.names = FALSE, quote = TRUE)
writeLines(as.character(rownames(sce)), con = genes_path)
cat("Exported", nrow(cnt_t), "cells x", ncol(cnt_t), "genes\n")
"""
    r_file = tmp_dir / "export_zhengmix8eq.R"
    r_file.write_text(r_code, encoding="utf-8")

    proc = subprocess.run(
        [str(rscript), str(r_file), str(mtx_path), str(meta_path), str(genes_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"R export failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    X_coo = sio.mmread(str(mtx_path))
    X_csr = X_coo.tocsr()
    # Validate integer UMI counts before casting
    if np.any(X_csr.data < 0):
        raise ValueError("Negative counts encountered in Zhengmix8eq.")
    if not np.all(X_csr.data == np.floor(X_csr.data)):
        raise ValueError("Non-integer counts encountered in Zhengmix8eq raw matrix.")
    X_csr = X_csr.astype(np.int32)
    X_csr.sum_duplicates()
    X_csr.eliminate_zeros()

    # Parse quoted CSV lines (single column 'phenoid')
    lines = meta_path.read_text(encoding="utf-8").splitlines()
    raw_labels = [line.strip().strip('"') for line in lines[1:] if line.strip()]
    label_names = np.asarray(sorted(set(raw_labels)))
    label_to_idx = {name: i for i, name in enumerate(label_names)}
    y = np.asarray([label_to_idx[name] for name in raw_labels], dtype=np.int32)

    gene_names = np.asarray([g.strip() for g in genes_path.read_text(encoding="utf-8").splitlines() if g.strip()])
    return X_csr, y, label_names, gene_names


def verify_raw_dataset(X: sp.csr_matrix, y: np.ndarray, label_names: np.ndarray) -> None:
    """Assert Zhengmix8eq integrity checks."""
    n_cells, n_genes = X.shape
    assert 3900 <= n_cells <= 4100, f"Expected ~3994 cells, got {n_cells}"
    assert y.shape == (n_cells,), f"y shape mismatch: {y.shape} vs ({n_cells},)"
    uniq_y, counts = np.unique(y, return_counts=True)
    assert len(uniq_y) == 8, f"Expected 8 classes, got {len(uniq_y)}"
    assert len(label_names) == 8, f"Expected 8 label_names, got {len(label_names)}"
    assert np.all(X.data >= 0), "Counts must be non-negative"
    assert np.all(X.data == np.floor(X.data)), "Raw UMI counts must be integers"
    assert np.all((counts >= 350) & (counts <= 650)), f"Unexpected class balance: {counts.tolist()}"
    row_sums = np.asarray(X.sum(axis=1)).ravel()
    assert np.all(row_sums > 0), "Found zero-UMI cells in raw matrix"


def acquire_and_save(out_path: Path = RAW_NPZ, rscript_exe: str | None = None, force: bool = False) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        X, y, label_names, gene_names = load_zhengmix8eq_raw(out_path)
        verify_raw_dataset(X, y, label_names)
        print(f"Verified existing {out_path}: shape={X.shape}, nnz={X.nnz}, K_true={len(label_names)}")
        return out_path

    with tempfile.TemporaryDirectory() as tmp:
        X, y, label_names, gene_names = _export_via_r(Path(tmp), rscript_exe=rscript_exe)

    verify_raw_dataset(X, y, label_names)
    np.savez_compressed(
        out_path,
        data=X.data.astype(np.int32),
        indices=X.indices.astype(np.int32),
        indptr=X.indptr.astype(np.int64),
        shape=np.asarray(X.shape, dtype=np.int64),
        y=y.astype(np.int32),
        label_names=label_names,
        gene_names=gene_names,
    )
    _, counts = np.unique(y, return_counts=True)
    lib_sizes = np.asarray(X.sum(axis=1)).ravel()
    print(
        f"Saved {out_path}: shape={X.shape}, nnz={X.nnz}, "
        f"median_UMI={np.median(lib_sizes):.0f}, mean_UMI={np.mean(lib_sizes):.1f}, "
        f"classes={dict(zip(label_names.tolist(), counts.tolist()))}"
    )
    return out_path


def load_zhengmix8eq_raw(
    path: Path = RAW_NPZ,
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Load raw Zhengmix8eq CSR counts and ground-truth labels."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m experiments.data_prep.prepare_zhengmix8eq` first."
        )
    d = np.load(path, allow_pickle=False)
    X = sp.csr_matrix(
        (d["data"], d["indices"], d["indptr"]),
        shape=tuple(int(v) for v in d["shape"]),
    )
    y = np.asarray(d["y"], dtype=np.int32)
    label_names = np.asarray(d["label_names"])
    gene_names = np.asarray(d["gene_names"])
    d.close()
    return X, y, label_names, gene_names


def binomial_deviance(X_tr: sp.csr_matrix) -> np.ndarray:
    """Compute per-gene binomial deviance (Townes et al., 2019) in O(nnz) sparse ops.

    D_v = 2 * sum_n [ x_{n,v} log(x_{n,v} / (M_n * pi_v))
                    + (M_n - x_{n,v}) log((M_n - x_{n,v}) / (M_n * (1 - pi_v))) ]
    with 0 log 0 = 0.
    """
    X = X_tr.tocsr().astype(np.float64, copy=False)
    n_cells, n_genes = X.shape
    M = np.asarray(X.sum(axis=1)).ravel()  # (n_cells,)
    gene_sums = np.asarray(X.sum(axis=0)).ravel()  # (n_genes,)
    M_tot = float(M.sum())
    if M_tot <= 0.0:
        return np.zeros(n_genes, dtype=np.float64)

    pi_hat = gene_sums / M_tot
    D = np.zeros(n_genes, dtype=np.float64)

    # Identify active genes with 0 < pi_hat < 1
    active = (pi_hat > 0.0) & (pi_hat < 1.0)
    if not np.any(active):
        return D

    log_pi = np.zeros(n_genes, dtype=np.float64)
    log_1mpi = np.zeros(n_genes, dtype=np.float64)
    log_pi[active] = np.log(pi_hat[active])
    log_1mpi[active] = np.log1p(-pi_hat[active])

    # Baseline contribution from x_{n,v} = 0 across all n: -M_tot * log(1 - pi_v)
    D[active] = -M_tot * log_1mpi[active]

    # Nonzero entries correction in O(nnz)
    coo = X.tocoo()
    rows = coo.row
    cols = coo.col
    x = coo.data

    M_nz = M[rows]
    # Keep only entries on active genes where M_n > 0 and x > 0
    valid = active[cols] & (M_nz > 0.0) & (x > 0.0)
    rows = rows[valid]
    cols = cols[valid]
    x = x[valid]
    M_nz = M_nz[valid]

    log_M = np.log(M_nz)
    # Term 1: x * (log x - log M_n - log pi_v)
    t1 = x * (np.log(x) - log_M - log_pi[cols])

    # Term 2 correction vs x=0 baseline:
    # (M_n - x) * (log(M_n - x) - log M_n) + x * log(1 - pi_v), with 0 log 0 = 0
    rem = M_nz - x
    t2_corr = x * log_1mpi[cols]
    pos_rem = rem > 0.0
    t2_corr[pos_rem] += rem[pos_rem] * (np.log(rem[pos_rem]) - log_M[pos_rem])

    np.add.at(D, cols, t1 + t2_corr)
    D *= 2.0
    D[~active] = 0.0
    return D


def _scale_counts(X: sp.csr_matrix, mode: str, target_lib_size: float) -> sp.csr_matrix:
    """Apply 'raw' or 'median_norm' scaling to a CSR count matrix."""
    X_f = X.tocsr().astype(np.float64, copy=True)
    if mode == "raw":
        return X_f
    if mode == "median_norm":
        M = np.asarray(X_f.sum(axis=1)).ravel()
        scale = np.where(M > 0.0, float(target_lib_size) / np.maximum(M, 1e-12), 0.0)
        return (sp.diags(scale) @ X_f).tocsr()
    raise ValueError(f"Unknown count_mode {mode!r}; expected 'raw' or 'median_norm'.")


def prepare_zhengmix8eq_split(
    V: int = 2000,
    seed: int = 42,
    count_mode: str = "median_norm",
    test_size: float = 0.2,
    raw_path: Path = RAW_NPZ,
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, np.ndarray]:
    """Strictly zero-leakage stratified 80/20 split, deviance gene selection, and scaling."""
    X, y, _, _ = load_zhengmix8eq_raw(raw_path)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=int(seed)
    )
    X_tr = X_tr.tocsr()
    X_te = X_te.tocsr()

    # Drop genes with zero total counts in X_tr only
    gene_sums = np.asarray(X_tr.sum(axis=0)).ravel()
    nz_genes = np.flatnonzero(gene_sums > 0)
    X_tr = X_tr[:, nz_genes].tocsr()
    X_te = X_te[:, nz_genes].tocsr()

    # Top V genes by binomial deviance fit strictly on X_tr
    if int(V) < X_tr.shape[1]:
        dev = binomial_deviance(X_tr)
        top_idx = np.argsort(-dev, kind="stable")[: int(V)]
        top_idx.sort()
        X_tr = X_tr[:, top_idx].tocsr()
        X_te = X_te[:, top_idx].tocsr()

    # Drop any cells that become all-zero after gene slicing
    tr_sums = np.asarray(X_tr.sum(axis=1)).ravel()
    te_sums = np.asarray(X_te.sum(axis=1)).ravel()
    n_drop_tr = int(np.sum(tr_sums <= 0))
    n_drop_te = int(np.sum(te_sums <= 0))
    assert n_drop_tr <= max(5, int(0.01 * X_tr.shape[0])), f"Too many empty train cells: {n_drop_tr}"
    assert n_drop_te <= max(5, int(0.01 * X_te.shape[0])), f"Too many empty test cells: {n_drop_te}"
    if n_drop_tr > 0:
        keep_tr = tr_sums > 0
        X_tr = X_tr[keep_tr].tocsr()
        y_tr = y_tr[keep_tr]
        tr_sums = tr_sums[keep_tr]
    if n_drop_te > 0:
        keep_te = te_sums > 0
        X_te = X_te[keep_te].tocsr()
        y_te = y_te[keep_te]

    median_tr = float(np.median(tr_sums))
    X_tr_out = _scale_counts(X_tr, count_mode, median_tr)
    X_te_out = _scale_counts(X_te, count_mode, median_tr)
    return X_tr_out, y_tr.astype(np.int32), X_te_out, y_te.astype(np.int32)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-path", type=Path, default=RAW_NPZ)
    ap.add_argument("--rscript", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    acquire_and_save(out_path=args.out_path, rscript_exe=args.rscript, force=args.force)


if __name__ == "__main__":
    main()
