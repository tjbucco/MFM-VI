#!/usr/bin/env python
"""Master runner for all experiments, figures, ablations, and diagnostics in paper/main.tex.

Usage examples:
    python -m experiments.run_all_paper_experiments --list
    python -m experiments.run_all_paper_experiments --dry-run
    python -m experiments.run_all_paper_experiments --workers 6
    python -m experiments.run_all_paper_experiments --skip-ts --skip-fmelbo --workers 6
    python -m experiments.run_all_paper_experiments --from-stage svi_benchmarks --workers 6
    python -m experiments.run_all_paper_experiments --only cavi_benchmarks cavi_figures
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from experiments.common.paths import OUTPUTS_DIR, REPO_ROOT
except ImportError:
    REPO_ROOT = Path(__file__).resolve().parents[1]
    OUTPUTS_DIR = REPO_ROOT / "outputs"


@dataclass(frozen=True)
class StageSpec:
    name: str
    script_rel_path: str
    paper_refs: str
    output_dir: str
    build_args: Callable[[argparse.Namespace], list[str]]
    requires_r: bool = False
    note: str = ""


def _build_stages() -> list[StageSpec]:
    def cavi_benchmarks_args(args: argparse.Namespace) -> list[str]:
        cmd = [
            "--benchmarks", "sim4", "thyroid", "fear", "soil",
            "--both-mfm-variants",
            "--trials", "10",
            "--ts-trials", "5",
            "--workers", str(args.workers),
        ]
        if args.ts_nsim is not None:
            cmd.extend(["--ts-nsim", str(args.ts_nsim)])
        if args.skip_ts:
            cmd.append("--skip-ts")
        if args.skip_fmelbo:
            cmd.append("--skip-fmelbo")
        if args.rscript is not None:
            cmd.extend(["--rscript", str(args.rscript)])
        return cmd

    def cavi_figures_args(args: argparse.Namespace) -> list[str]:
        cmd = ["--benchmarks", "sim4", "thyroid", "fear", "soil"]
        if args.skip_ts:
            cmd.append("--skip-ts")
        if args.rscript is not None:
            cmd.extend(["--rscript", str(args.rscript)])
        return cmd

    def svi_benchmarks_args(args: argparse.Namespace) -> list[str]:
        cmd = [
            "--suite", "new",
            "--both-mfm-variants",
            "--seeds", "10",
            "--workers", str(args.workers),
        ]
        cmd.append("--skip-fmelbo" if args.skip_fmelbo else "--with-new-fmelbo")
        return cmd

    def smfm_monotonicity_args(args: argparse.Namespace) -> list[str]:
        return [
            "--benchmarks", "Hetero8", "Thyroid", "Fear", "Soil",
            "--trials", "10",
            "--workers", str(args.workers),
        ]

    def ablation_dyn_static_args(args: argparse.Namespace) -> list[str]:
        return [
            "--benchmarks", "hetero8", "imbalanced6", "soil", "thyroid", "pendigits",
            "--cavi-trials", "10",
            "--pendigits-seeds", "10",
            "--workers", str(args.workers),
        ]

    def ablation_truncation_T_args(args: argparse.Namespace) -> list[str]:
        cmd = [
            "--T-values", "15", "25", "40", "60", "80",
            "--seeds", "5",
            "--n-iter", "300",
            "--restarts", "20",
            "--log-time-axis",
            "--workers", str(args.workers),
        ]
        cmd.append("--include-untied" if args.skip_fmelbo else "--include-all")
        return cmd

    def ablation_hetero8_n_scaling_args(args: argparse.Namespace) -> list[str]:
        return [
            "--N-values", "500", "1000", "2000", "10000", "50000",
            "--trials", "5",
            "--workers", str(args.workers),
        ]

    def diag_hetero8_residuals_args(args: argparse.Namespace) -> list[str]:
        return [
            "--N-values", "10000", "50000",
            "--trials", "5",
            "--workers", str(args.workers),
        ]

    def ablation_linearization_gap_args(args: argparse.Namespace) -> list[str]:
        return [
            "--benchmarks", "hetero8", "thyroid", "fear", "soil", "pendigits", "zhengmix8eq",
            "--trials", "5",
            "--workers", str(args.workers),
        ]

    def vmf_sweep_cifar10_args(args: argparse.Namespace) -> list[str]:
        return [
            "--modes", "center",
            "--kappas", "8", "10", "12", "14", "16", "20", "30", "50", "100",
            "--seeds", "3",
            "--T", "40",
            "--n-iter", "120",
            "--batch-size", "1024",
            "--restarts", "8",
            "--workers", str(min(args.workers, 3)),
        ]

    def vmf_sweep_dbpedia14_args(args: argparse.Namespace) -> list[str]:
        return [
            "--modes", "center",
            "--kappas", "8", "10", "12", "14", "16", "20", "30", "50", "100",
            "--methods", "MFM", "DP", "SFM01",
            "--seeds", "3",
            "--T", "50",
            "--n-iter", "120",
            "--batch-size", "1024",
            "--restarts", "10",
            "--workers", str(min(args.workers, 3)),
        ]

    def diag_ts_fidelity_args(args: argparse.Namespace) -> list[str]:
        cmd = [
            "--benchmarks", "Hetero8", "Thyroid", "Fear",
            "--trials", "5",
            "--workers", str(args.workers),
        ]
        if args.rscript is not None:
            cmd.extend(["--rscript", str(args.rscript)])
        return cmd

    return [
        StageSpec(
            name="cavi_benchmarks",
            script_rel_path="experiments/cavi/run_benchmarks.py",
            paper_refs="Sec. 5 (fig:CAVI_compare), App. tab:app_hparams, tab:app_cavi_full, fig:postK_CAVI",
            output_dir="outputs/cavi_benchmarks",
            build_args=cavi_benchmarks_args,
        ),
        StageSpec(
            name="cavi_figures",
            script_rel_path="experiments/cavi/make_figures.py",
            paper_refs="App. fig:hetero8_clustering_realization, fig:app_fear_profiles",
            output_dir="outputs/cavi_benchmarks",
            build_args=cavi_figures_args,
            note="Reads outputs/cavi_benchmarks/all_cavi_results.json (run after cavi_benchmarks).",
        ),
        StageSpec(
            name="svi_benchmarks",
            script_rel_path="experiments/svi/run_benchmarks.py",
            paper_refs="Sec. 6 (fig:SVI_compare), App. tab:app_hparams, tab:app_svi_full, fig:postK_SVI",
            output_dir="outputs/svi_benchmarks",
            build_args=svi_benchmarks_args,
        ),
        StageSpec(
            name="smfm_monotonicity",
            script_rel_path="experiments/ablations/ablation_smfm_monotonicity.py",
            paper_refs="App. app:monotonic_solver, tab:app_smfm_monotonicity",
            output_dir="outputs/ablations/smfm_monotonicity",
            build_args=smfm_monotonicity_args,
        ),
        StageSpec(
            name="ablation_dyn_static",
            script_rel_path="experiments/ablations/ablation_dynamic_vs_static_alpha.py",
            paper_refs="Sec. 5, App. app:ablations, tab:app_ablation_dyn_static",
            output_dir="outputs/ablations/dynamic_vs_static_alpha",
            build_args=ablation_dyn_static_args,
        ),
        StageSpec(
            name="ablation_truncation_T",
            script_rel_path="experiments/ablations/ablation_truncation_T.py",
            paper_refs="Sec. 6, App. app:ablations, tab:app_ablation_truncT, fig:truncation_T",
            output_dir="outputs/ablations/truncation_T",
            build_args=ablation_truncation_T_args,
        ),
        StageSpec(
            name="ablation_hetero8_n_scaling",
            script_rel_path="experiments/ablations/ablation_hetero8_n_scaling.py",
            paper_refs="Sec. 6, App. app:ablations, fig:app_hetero8_n_scaling",
            output_dir="outputs/ablations/hetero8_n_scaling",
            build_args=ablation_hetero8_n_scaling_args,
        ),
        StageSpec(
            name="diag_hetero8_residuals",
            script_rel_path="experiments/ablations/diag_hetero8_largeN_residuals.py",
            paper_refs="App. app:ablations (Sample-size N scaling item (iii))",
            output_dir="outputs/ablations/hetero8_largeN_residuals",
            build_args=diag_hetero8_residuals_args,
        ),
        StageSpec(
            name="ablation_linearization_gap",
            script_rel_path="experiments/ablations/ablation_linearization_gap.py",
            paper_refs="Sec. 5, App. app:ablations, tab:app_lin_gap",
            output_dir="outputs/ablations/linearization_gap",
            build_args=ablation_linearization_gap_args,
        ),
        StageSpec(
            name="vmf_sweep_cifar10",
            script_rel_path="experiments/svi/diag_cifar10_vmf.py",
            paper_refs="Sec. 6, App. app:vmf_diagnostics, tab:app_vmf_sweep, tab:app_vmf_per_method",
            output_dir="outputs/svi_benchmarks/cifar10_vmf_diag",
            build_args=vmf_sweep_cifar10_args,
        ),
        StageSpec(
            name="vmf_sweep_dbpedia14",
            script_rel_path="experiments/svi/diag_dbpedia14_vmf.py",
            paper_refs="Sec. 6, App. app:vmf_diagnostics, tab:app_vmf_sweep, tab:app_vmf_per_method",
            output_dir="outputs/svi_benchmarks/dbpedia14_vmf_diag",
            build_args=vmf_sweep_dbpedia14_args,
        ),
        StageSpec(
            name="diag_ts_fidelity",
            script_rel_path="experiments/diagnostics/diag_ts_posterior_fidelity.py",
            paper_refs="Sec. 5, App. app:diagnostics, tab:app_ts_fidelity",
            output_dir="experiments/diagnostics/ts_posterior_fidelity",
            build_args=diag_ts_fidelity_args,
            requires_r=True,
        ),
    ]


STAGES: list[StageSpec] = _build_stages()
STAGE_NAMES: list[str] = [s.name for s in STAGES]


def _make_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("LOKY_MAX_CPU_COUNT", "6")
    required_paths = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    existing = env.get("PYTHONPATH", "")
    parts = required_paths + ([existing] if existing else [])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _format_cmd(cmd: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(cmd)
    return " ".join(shlex.quote(c) for c in cmd)


def _select_stages(args: argparse.Namespace) -> list[StageSpec]:
    selected = list(STAGES)
    if args.from_stage is not None:
        start_idx = STAGE_NAMES.index(args.from_stage)
        selected = selected[start_idx:]
    if args.only is not None:
        wanted = set(args.only)
        selected = [s for s in selected if s.name in wanted]
    if args.skip is not None:
        excluded = set(args.skip)
        selected = [s for s in selected if s.name not in excluded]
    return selected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Parallel worker processes passed to each stage (default: 5; vMF sweeps capped at 3).",
    )
    ap.add_argument(
        "--only",
        nargs="+",
        choices=STAGE_NAMES,
        default=None,
        help="Run only the specified stage(s).",
    )
    ap.add_argument(
        "--skip",
        nargs="+",
        choices=STAGE_NAMES,
        default=None,
        help="Skip the specified stage(s).",
    )
    ap.add_argument(
        "--from-stage",
        choices=STAGE_NAMES,
        default=None,
        help="Start running from this stage onward.",
    )
    ap.add_argument(
        "--list",
        action="store_true",
        help="Print all 12 stages with script paths, paper references, and output directories, then exit.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact commands for selected stages without executing them.",
    )
    ap.add_argument(
        "--skip-ts",
        action="store_true",
        help="Disable R Telescoping Sampler in cavi_benchmarks/cavi_figures and skip diag_ts_fidelity.",
    )
    ap.add_argument(
        "--skip-fmelbo",
        action="store_true",
        help="Disable exhaustive FM-ELBO sweeps in cavi_benchmarks, svi_benchmarks, and ablation_truncation_T.",
    )
    ap.add_argument(
        "--ts-nsim",
        type=int,
        default=None,
        help="Optional override for --ts-nsim forwarded to cavi_benchmarks (e.g., 15000 or 50000).",
    )
    ap.add_argument(
        "--rscript",
        type=str,
        default=None,
        help="Optional path to Rscript executable forwarded to R-using stages.",
    )
    ap.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue executing remaining stages if a stage fails (exit non-zero at the end).",
    )
    ap.add_argument(
        "--summary-json",
        type=str,
        default=str(OUTPUTS_DIR / "paper_run_summary.json"),
        help="Path to write per-stage execution summary JSON (default: outputs/paper_run_summary.json).",
    )
    return ap.parse_args(argv)


def _print_stage_list() -> None:
    print(f"Paper experiment stages ({len(STAGES)} total) from paper/main.tex:\n")
    for idx, stage in enumerate(STAGES, start=1):
        r_tag = " [requires Rscript]" if stage.requires_r else ""
        print(f"{idx:2d}. {stage.name}{r_tag}")
        print(f"    Script : {stage.script_rel_path}")
        print(f"    Paper  : {stage.paper_refs}")
        print(f"    Outputs: {stage.output_dir}")
        if stage.note:
            print(f"    Note   : {stage.note}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1.")

    if args.list:
        _print_stage_list()
        return 0

    selected = _select_stages(args)
    if not selected:
        print("No stages selected after applying filters.", flush=True)
        return 0

    env = _make_subprocess_env()
    stage_commands: list[tuple[StageSpec, list[str], bool]] = []
    for stage in selected:
        skip_for_r = stage.requires_r and args.skip_ts
        script_path = REPO_ROOT / stage.script_rel_path
        cmd = [sys.executable, str(script_path), *stage.build_args(args)]
        stage_commands.append((stage, cmd, skip_for_r))

    if args.dry_run:
        print(f"Dry run ({len(stage_commands)} stage(s) selected, cwd={REPO_ROOT}):\n")
        for idx, (stage, cmd, skip_for_r) in enumerate(stage_commands, start=1):
            if skip_for_r:
                print(f"[{idx:2d}/{len(stage_commands)}] {stage.name} -> SKIPPED (--skip-ts; requires Rscript)")
            else:
                print(f"[{idx:2d}/{len(stage_commands)}] {stage.name}")
                print(f"    {_format_cmd(cmd)}")
            print(f"    Outputs: {stage.output_dir}")
        return 0

    results: list[dict[str, object]] = []
    failed_stages: list[str] = []
    t_total = time.perf_counter()

    print(f"Running {len(stage_commands)} paper experiment stage(s) from {REPO_ROOT}", flush=True)
    for idx, (stage, cmd, skip_for_r) in enumerate(stage_commands, start=1):
        print("\n" + "=" * 90, flush=True)
        if skip_for_r:
            print(
                f"[{idx:2d}/{len(stage_commands)}] SKIP {stage.name} (--skip-ts; requires Rscript)",
                flush=True,
            )
            results.append(
                {
                    "stage": stage.name,
                    "script": stage.script_rel_path,
                    "paper_refs": stage.paper_refs,
                    "output_dir": stage.output_dir,
                    "command": cmd,
                    "status": "skipped",
                    "reason": "--skip-ts",
                    "returncode": None,
                    "wall_s": 0.0,
                }
            )
            continue

        script_path = REPO_ROOT / stage.script_rel_path
        if not script_path.exists():
            print(
                f"[{idx:2d}/{len(stage_commands)}] FAIL {stage.name}: missing script {script_path}",
                flush=True,
            )
            results.append(
                {
                    "stage": stage.name,
                    "script": stage.script_rel_path,
                    "paper_refs": stage.paper_refs,
                    "output_dir": stage.output_dir,
                    "command": cmd,
                    "status": "failed",
                    "reason": f"missing script: {script_path}",
                    "returncode": -1,
                    "wall_s": 0.0,
                }
            )
            failed_stages.append(stage.name)
            if not args.continue_on_error:
                break
            continue

        print(f"[{idx:2d}/{len(stage_commands)}] START {stage.name}", flush=True)
        print(f"Paper  : {stage.paper_refs}", flush=True)
        print(f"Outputs: {stage.output_dir}", flush=True)
        print(f"Command: {_format_cmd(cmd)}", flush=True)
        print("=" * 90, flush=True)

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
        elapsed = time.perf_counter() - t0
        ok = proc.returncode == 0
        status = "ok" if ok else "failed"

        print(
            f"[{idx:2d}/{len(stage_commands)}] {status.upper()} {stage.name} "
            f"(rc={proc.returncode}, {elapsed:.1f}s)",
            flush=True,
        )
        results.append(
            {
                "stage": stage.name,
                "script": stage.script_rel_path,
                "paper_refs": stage.paper_refs,
                "output_dir": stage.output_dir,
                "command": cmd,
                "status": status,
                "returncode": int(proc.returncode),
                "wall_s": round(elapsed, 3),
            }
        )
        if not ok:
            failed_stages.append(stage.name)
            if not args.continue_on_error:
                break

    total_elapsed = time.perf_counter() - t_total
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "repo_root": str(REPO_ROOT),
        "total_wall_s": round(total_elapsed, 3),
        "failed_stages": failed_stages,
        "options": {
            "workers": args.workers,
            "skip_ts": args.skip_ts,
            "skip_fmelbo": args.skip_fmelbo,
            "ts_nsim": args.ts_nsim,
            "rscript": args.rscript,
            "continue_on_error": args.continue_on_error,
        },
        "stages": results,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 90, flush=True)
    print(f"SUMMARY (total {total_elapsed:.1f}s) -> {summary_path}", flush=True)
    for item in results:
        print(
            f"  {str(item['status']).upper():<7} {str(item['stage']):<28} "
            f"rc={str(item['returncode']):<4} {float(item['wall_s']):8.1f}s  {item['output_dir']}",
            flush=True,
        )
    print("=" * 90, flush=True)
    return 1 if failed_stages else 0


if __name__ == "__main__":
    raise SystemExit(main())
