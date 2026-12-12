"""Acquire and build balanced N=20,000 Zheng et al. (2017) FACS PBMC pool (8 populations x 2,500)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

from experiments.common.paths import DATA_DIR
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split

POPS = (
    "b_cells",
    "cd14_monocytes",
    "cd4_t_helper",
    "cd56_nk",
    "memory_t",
    "naive_cytotoxic",
    "naive_t",
    "regulatory_t",
)
URL_TMPL = "https://cf.10xgenomics.com/samples/cell-exp/1.1.0/{pop}/{pop}_filtered_gene_bc_matrices.tar.gz"

OUT_DIR = DATA_DIR / "zheng20k"
TAR_DIR = OUT_DIR / "raw_tarballs"
RAW_NPZ = OUT_DIR / "zheng20k_raw.npz"
META_JSON = OUT_DIR / "zheng20k_meta.json"


def _is_valid_targz(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        with tarfile.open(path, "r:gz") as tf:
            members = tf.getnames()
            return any(m.endswith("matrix.mtx") or m.endswith("matrix.mtx.gz") for m in members)
    except Exception:
        return False


def download_tarballs(tar_dir: Path = TAR_DIR, force: bool = False) -> dict[str, Path]:
    tar_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for pop in POPS:
        dst = tar_dir / f"{pop}_filtered_gene_bc_matrices.tar.gz"
        if not force and _is_valid_targz(dst):
            mb = dst.stat().st_size / (1024 * 1024)
            print(f"[Download] Cached {pop}: {dst.name} ({mb:.1f} MB)", flush=True)
            paths[pop] = dst
            continue

        url = URL_TMPL.format(pop=pop)
        tmp = dst.with_suffix(".gz.part")
        print(f"[Download] Fetching {pop} from {url} ...", flush=True)
        t0 = time.perf_counter()
        last_err = None
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                os.replace(tmp, dst)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"  attempt {attempt}/3 failed for {pop}: {exc}", flush=True)
                time.sleep(2.0)
        if last_err is not None:
            raise RuntimeError(f"Failed to download {pop} from {url}: {last_err}")
        assert _is_valid_targz(dst), f"Downloaded tarball invalid for {pop}: {dst}"
        mb = dst.stat().st_size / (1024 * 1024)
        print(f"  done {pop} ({mb:.1f} MB in {time.perf_counter() - t0:.1f}s)", flush=True)
        paths[pop] = dst
    return paths


def _load_pop_from_tar(tar_path: Path) -> tuple[sp.csr_matrix, np.ndarray]:
    """Load (N_cells, N_genes) CSR matrix and Ensembl gene IDs from a 10x v1.1.0 tarball."""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        mtx_member = next(
            (m for m in members if m.name.endswith("matrix.mtx") or m.name.endswith("matrix.mtx.gz")),
            None,
        )
        genes_member = next(
            (m for m in members if m.name.endswith("genes.tsv") or m.name.endswith("genes.tsv.gz")),
            None,
        )
        if mtx_member is None or genes_member is None:
            raise FileNotFoundError(f"Missing matrix.mtx or genes.tsv in {tar_path}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tf.extract(mtx_member, path=tmp_dir)
            tf.extract(genes_member, path=tmp_dir)

            mtx_file = tmp_dir / mtx_member.name
            genes_file = tmp_dir / genes_member.name

            if str(mtx_file).endswith(".gz"):
                with gzip.open(mtx_file, "rb") as gz:
                    X_genes_by_cells = sio.mmread(gz)
            else:
                X_genes_by_cells = sio.mmread(str(mtx_file))

            if str(genes_file).endswith(".gz"):
                with gzip.open(genes_file, "rt", encoding="utf-8") as gz:
                    lines = gz.read().splitlines()
            else:
                lines = genes_file.read_text(encoding="utf-8").splitlines()

    gene_ids = np.asarray([line.split("\t")[0].strip() for line in lines if line.strip()])
    X_csr = X_genes_by_cells.T.tocsr()
    if np.any(X_csr.data < 0):
        raise ValueError(f"Negative counts in {tar_path}")
    if not np.all(X_csr.data == np.floor(X_csr.data)):
        raise ValueError(f"Non-integer counts in {tar_path}")
    X_csr = X_csr.astype(np.int32)
    X_csr.sum_duplicates()
    X_csr.eliminate_zeros()
    if X_csr.shape[1] != len(gene_ids):
        raise ValueError(
            f"Gene count mismatch in {tar_path}: matrix cols={X_csr.shape[1]} vs genes.tsv={len(gene_ids)}"
        )
    return X_csr, gene_ids


def build_zheng20k(
    tar_dir: Path = TAR_DIR,
    out_path: Path = RAW_NPZ,
    meta_path: Path = META_JSON,
    n_per_class: int = 2500,
    seed: int = 42,
    force: bool = False,
) -> Path:
    if out_path.exists() and not force:
        d = np.load(out_path, allow_pickle=False)
        shape = tuple(int(v) for v in d["shape"])
        y = np.asarray(d["y"], dtype=np.int32)
        labels = np.asarray(d["label_names"])
        d.close()
        uniq, cnts = np.unique(y, return_counts=True)
        print(
            f"Verified existing {out_path}: shape={shape}, K={len(uniq)}, "
            f"counts={dict(zip(labels.tolist(), cnts.tolist()))}"
        )
        return out_path

    pop_mats: dict[str, sp.csr_matrix] = {}
    pop_genes: dict[str, np.ndarray] = {}
    avail_counts: dict[str, int] = {}

    for pop in POPS:
        tar_p = tar_dir / f"{pop}_filtered_gene_bc_matrices.tar.gz"
        if not _is_valid_targz(tar_p):
            raise FileNotFoundError(f"Missing or invalid tarball: {tar_p}. Run with --download-only first.")
        X_p, g_p = _load_pop_from_tar(tar_p)
        row_sums = np.asarray(X_p.sum(axis=1)).ravel()
        n_zero = int(np.sum(row_sums <= 0))
        if n_zero > 0:
            X_p = X_p[row_sums > 0].tocsr()
        pop_mats[pop] = X_p
        pop_genes[pop] = g_p
        avail_counts[pop] = int(X_p.shape[0])
        print(
            f"[Load] {pop:<16}: {X_p.shape[0]:6d} non-empty cells (dropped {n_zero} zero-UMI), "
            f"{X_p.shape[1]} genes, nnz={X_p.nnz}",
            flush=True,
        )

    min_avail = min(avail_counts.values())
    assert min_avail >= int(n_per_class), (
        f"Minimum available cells across populations is {min_avail} < {n_per_class}: {avail_counts}"
    )

    ref_genes = pop_genes[POPS[0]]
    exact_gene_match = all(np.array_equal(ref_genes, pop_genes[p]) for p in POPS[1:])
    if exact_gene_match:
        gene_names = ref_genes
        print(f"[Genes] Exact identical gene ordering across all 8 populations ({len(gene_names)} genes).")
    else:
        common_set = set(ref_genes.tolist())
        for p in POPS[1:]:
            common_set &= set(pop_genes[p].tolist())
        gene_names = np.asarray([g for g in ref_genes if g in common_set])
        print(
            f"[Genes] Gene ordering differed; aligning to common intersection ({len(gene_names)} genes)."
        )
        for pop in POPS:
            idx_map = {g: i for i, g in enumerate(pop_genes[pop].tolist())}
            cols = np.asarray([idx_map[g] for g in gene_names], dtype=np.int64)
            pop_mats[pop] = pop_mats[pop][:, cols].tocsr()

    # Balanced subsampling without replacement
    rng = np.random.default_rng(int(seed))
    label_names = np.asarray(sorted(POPS))
    blocks = []
    y_parts = []
    for cls_idx, pop in enumerate(label_names):
        X_p = pop_mats[pop]
        chosen = np.sort(rng.choice(X_p.shape[0], size=int(n_per_class), replace=False))
        blocks.append(X_p[chosen].tocsr())
        y_parts.append(np.full(int(n_per_class), cls_idx, dtype=np.int32))

    X_all = sp.vstack(blocks, format="csr").astype(np.int32)
    y_all = np.concatenate(y_parts).astype(np.int32)

    # Drop all-zero genes across the 20,000-cell pool
    gene_sums = np.asarray(X_all.sum(axis=0)).ravel()
    nz_genes = np.flatnonzero(gene_sums > 0)
    n_dropped_genes = int(X_all.shape[1] - nz_genes.size)
    X_all = X_all[:, nz_genes].tocsr()
    X_all.sum_duplicates()
    X_all.eliminate_zeros()
    gene_names = gene_names[nz_genes]

    # Final assertions
    assert X_all.shape[0] == 8 * int(n_per_class), f"Expected {8 * n_per_class} cells, got {X_all.shape[0]}"
    assert y_all.shape == (X_all.shape[0],)
    assert np.all(X_all.data >= 0), "Negative UMI counts found"
    assert np.all(X_all.data == np.floor(X_all.data)), "Non-integer UMI counts found"
    lib_sizes = np.asarray(X_all.sum(axis=1)).ravel()
    assert np.all(lib_sizes > 0), "Zero-UMI cell found after gene filter"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        data=X_all.data.astype(np.int32),
        indices=X_all.indices.astype(np.int32),
        indptr=X_all.indptr.astype(np.int64),
        shape=np.asarray(X_all.shape, dtype=np.int64),
        y=y_all.astype(np.int32),
        label_names=label_names,
        gene_names=gene_names,
    )

    meta = dict(
        available_cells=avail_counts,
        n_per_class=int(n_per_class),
        seed=int(seed),
        exact_gene_match=bool(exact_gene_match),
        n_genes_before_zero_drop=int(len(nz_genes) + n_dropped_genes),
        n_genes_dropped_all_zero=n_dropped_genes,
        final_shape=[int(X_all.shape[0]), int(X_all.shape[1])],
        nnz=int(X_all.nnz),
        median_UMI=float(np.median(lib_sizes)),
        mean_UMI=float(np.mean(lib_sizes)),
        label_names=label_names.tolist(),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        f"[Saved] {out_path}: shape={X_all.shape}, nnz={X_all.nnz}, "
        f"dropped_all_zero_genes={n_dropped_genes}, "
        f"median_UMI={meta['median_UMI']:.0f}, mean_UMI={meta['mean_UMI']:.1f}",
        flush=True,
    )
    return out_path


def prepare_zheng20k_split(
    V: int = 1000,
    seed: int = 42,
    count_mode: str = "median_norm",
    test_size: float = 0.2,
    raw_path: Path = RAW_NPZ,
) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, np.ndarray]:
    """Zero-leakage stratified 80/20 split, deviance gene selection, and scaling for Zheng-20k."""
    return prepare_zhengmix8eq_split(
        V=V, seed=seed, count_mode=count_mode, test_size=test_size, raw_path=raw_path
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-per-class", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.build_only:
        download_tarballs(TAR_DIR, force=args.force)
    if not args.download_only:
        build_zheng20k(
            TAR_DIR,
            RAW_NPZ,
            META_JSON,
            n_per_class=args.n_per_class,
            seed=args.seed,
            force=args.force,
        )


if __name__ == "__main__":
    main()
