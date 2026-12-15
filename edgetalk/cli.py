"""Command-line interface for EdgeTalk (designed for direct shell and Agent Skill use)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

# Prevent BLAS thread oversubscription inside forked B2 / OT worker pools.
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import anndata as ad
import numpy as np
import pandas as pd

from . import __version__
from .downstream import (
    compute_distance_expression_profile,
    compute_hotspot_deg,
    compute_module_scores,
    summarize_directions,
)
from .modalities import MatureMiRNAData
from .pipeline import EdgeTalk, RunResult
from .plotting import (
    plot_communication_chord,
    plot_communication_hotspot,
    plot_direction_summary_bars,
    plot_feature_hotspot,
    plot_gene_distance_profile,
    plot_hotspot_deg_volcano,
    plot_interface_celltypes,
)
from .spatial import extract_interface, resolve_spatial_coordinates


def _parse_directions(items: Optional[Sequence[str]]) -> Optional[List[Tuple[str, str]]]:
    if not items:
        return None
    out: List[Tuple[str, str]] = []
    for raw in items:
        if "->" not in raw:
            raise ValueError(f"Direction must use 'Sender->Receiver' format, got {raw!r}.")
        s, r = raw.split("->", 1)
        out.append((s.strip(), r.strip()))
    return out


def _load_mature_table(path: str, obs_names: Tuple[str, ...]) -> MatureMiRNAData:
    sep = "\t" if str(path).endswith((".tsv", ".tsv.gz")) else ","
    df = pd.read_csv(path, sep=sep, index_col=0)
    # Orient as (n_obs x n_features) matching obs_names.
    if set(obs_names).issubset(set(df.index.astype(str))):
        df = df.loc[list(obs_names)]
    elif set(obs_names).issubset(set(df.columns.astype(str))):
        df = df.loc[:, list(obs_names)].T
    else:
        raise ValueError("Mature miRNA matrix index or columns must contain all adata.obs_names.")
    return MatureMiRNAData(
        matrix=np.maximum(df.to_numpy(dtype=np.float64), 0.0),
        mature_features=tuple(str(c) for c in df.columns),
        obs_names=obs_names,
        source=str(path),
    )


def _cmd_run(args: argparse.Namespace) -> int:
    adata = ad.read_h5ad(args.h5ad)
    mature = (
        _load_mature_table(args.mature_mirna, tuple(str(o) for o in adata.obs_names))
        if args.mature_mirna
        else None
    )
    rna_counts = ad.read_h5ad(args.rna_count_h5ad) if args.rna_count_h5ad else None
    dis_thr = "auto" if args.dis_thr is None else (None if args.dis_thr.lower() == "none" else float(args.dis_thr))
    sensor_types = (
        None if (args.sensor_types and args.sensor_types.lower() == "all")
        else ([s.strip() for s in args.sensor_types.split(",") if s.strip()] if args.sensor_types else ("Receptor", "Nuclear Receptor"))
    )

    et = EdgeTalk(
        adata,
        cluster_key=args.cluster_key,
        modality=args.modality,
        species=args.species,
        spatial_key=args.spatial_key,
        spatial_unit=args.spatial_unit,
        um_per_pixel=args.um_per_pixel,
        dis_thr=dis_thr,
        k_for_graph=args.k_for_graph,
        support_adjustment=args.support_adjustment,
        support_permutations=args.support_permutations,
        support_seed=args.support_seed,
        run_b2=not args.skip_b2,
        b2_n_null=args.b2_n_null,
        b2_seed=args.b2_seed,
        n_jobs=args.n_jobs,
        verbose=not args.quiet,
        metabolite_obsm_key=args.metabolite_obsm_key,
        sensor_types=sensor_types,
        mature_mirna=mature,
        mirna_gene_proxy=args.mirna_gene_proxy,
        rna_count_adata=rna_counts,
        rna_count_layer=args.rna_count_layer,
        mirna_reference_scope=args.mirna_reference_scope,
    )
    res = et.run(directions=_parse_directions(args.direction), output_dir=args.out)
    n_tot = len(res.summary)
    n_pos = int((res.summary["BTES"] > 0).sum()) if n_tot else 0
    n_gate = len(res.significant)
    n_b2 = len(res.local_significant)
    print(json.dumps({
        "output_dir": str(Path(args.out).resolve()),
        "modality": res.modality,
        "directions": len(res.directions),
        "total_pairs": n_tot,
        "btes_positive_pairs": n_pos,
        "passed_gate_pairs": n_gate,
        "local_b2_significant_pairs": n_b2,
    }, indent=2))
    return 0


def _cmd_deg(args: argparse.Namespace) -> int:
    adata = ad.read_h5ad(args.h5ad)
    run_res = RunResult.load(args.run_dir)
    d_res = run_res.get_direction(args.sender, args.receiver)
    log1p_val: bool | str = (
        "auto" if args.log1p_input == "auto" else (args.log1p_input == "true")
    )
    deg = compute_hotspot_deg(
        adata,
        d_res,
        args.sender_feature,
        args.receiver_feature,
        role=args.role,
        control_feature=args.control_feature,
        method=args.method,
        log1p_input=log1p_val,
    )
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    deg.to_csv(out_csv, index=False)
    if args.volcano_pdf:
        plot_hotspot_deg_volcano(deg, save_path=args.volcano_pdf)
    print(f"Wrote {len(deg)} DEG rows to {out_csv}")
    return 0


def _cmd_distance(args: argparse.Namespace) -> int:
    sample_map = {}
    for item in args.sample:
        if "=" in item:
            name, path = item.split("=", 1)
            sample_map[name.strip()] = ad.read_h5ad(path.strip())
        else:
            p = Path(item)
            sample_map[p.stem] = ad.read_h5ad(p)
    bins = [np.inf if b.lower() == "inf" else float(b) for b in args.bins.split(",")]
    prof = compute_distance_expression_profile(
        sample_map,
        gene=args.gene,
        cluster_key=args.cluster_key,
        target_cluster=args.target_cluster,
        reference_cluster=args.reference_cluster,
        spatial_key=args.spatial_key,
        spatial_unit=args.spatial_unit,
        um_per_pixel=args.um_per_pixel,
        bins=bins,
    )
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    prof.to_csv(out_csv, index=False)
    if args.pdf:
        plot_gene_distance_profile(prof, save_path=args.pdf)
    print(f"Wrote distance profile ({len(prof)} rows) to {out_csv}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    run_res = RunResult.load(args.run_dir)
    if args.kind == "bars":
        agg = summarize_directions(run_res, only_significant=True)
        plot_direction_summary_bars(agg, save_path=args.pdf)
    elif args.kind == "chord":
        agg = summarize_directions(run_res, only_significant=True)
        adata = ad.read_h5ad(args.h5ad) if args.h5ad else None
        plot_communication_chord(agg, adata=adata, cluster_key=run_res.cluster_key if adata is not None else None, save_path=args.pdf)
    else:
        if not args.h5ad:
            raise ValueError("--h5ad is required for spatial plots.")
        adata = ad.read_h5ad(args.h5ad)
        plot_unit = args.spatial_unit if args.spatial_unit is not None else run_res.parameters.get("spatial_unit", "auto")
        plot_upp = args.um_per_pixel if args.um_per_pixel is not None else run_res.parameters.get("um_per_pixel", None)
        smooth_kw = dict(
            spatial_key=run_res.spatial_key,
            spatial_unit=plot_unit,
            um_per_pixel=plot_upp,
            sigma_um=args.sigma_um,
            grid_um=args.grid_um,
            min_local_density=args.min_local_density,
            boundary=args.boundary,
            component_color=args.component_color,
            component_top_n=args.component_top_n,
        )
        if args.kind == "celltypes":
            b2 = run_res.get_b2_components(args.sender, args.receiver, args.sender_feature, args.receiver_feature) if (args.sender and args.receiver and args.sender_feature and args.receiver_feature) else None
            plot_interface_celltypes(
                adata, cluster_key=run_res.cluster_key, sender_label=args.sender, receiver_label=args.receiver,
                component_table=b2, show_components=b2 is not None, save_path=args.pdf, **smooth_kw,
            )
        elif args.kind == "hotspot":
            d_res = run_res.get_direction(args.sender, args.receiver)
            plot_communication_hotspot(
                adata, d_res, args.sender_feature, args.receiver_feature,
                cluster_key=run_res.cluster_key, save_path=args.pdf, **smooth_kw,
            )
        elif args.kind == "feature":
            b2 = run_res.get_b2_components(args.sender, args.receiver, args.sender_feature, args.receiver_feature) if (args.sender and args.receiver and args.sender_feature and args.receiver_feature) else None
            iface_pair = (args.sender, args.receiver) if (args.sender and args.receiver) else None
            if args.module_genes:
                genes = [g.strip() for g in args.module_genes.split(",") if g.strip()]
                scores = compute_module_scores(adata, {args.feature or "Module": genes})
                plot_feature_hotspot(
                    adata, scores.iloc[:, 0], cluster_key=run_res.cluster_key,
                    interface_pair=iface_pair, component_table=b2, save_path=args.pdf, **smooth_kw,
                )
            else:
                plot_feature_hotspot(
                    adata, args.feature, cluster_key=run_res.cluster_key,
                    interface_pair=iface_pair, component_table=b2, save_path=args.pdf, **smooth_kw,
                )
    print(f"Saved plot to {args.pdf}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="edgetalk", description=f"EdgeTalk v{__version__} spatial boundary communication CLI")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Run unified EdgeTalk pipeline (LR, M-S, or miRNA)")
    r.add_argument("--h5ad", required=True, help="Input AnnData .h5ad path")
    r.add_argument("--cluster-key", required=True, help="adata.obs column defining cell types / regions")
    r.add_argument("--modality", default="lr", choices=("lr", "metabolite", "mirna"))
    r.add_argument("--species", default="human", choices=("human", "mouse"))
    r.add_argument("--spatial-key", default=None, help="adata.obsm coordinate key (default: auto spatial_um/nm/mm/spatial)")
    r.add_argument("--spatial-unit", default="auto", choices=("auto", "um", "nm", "mm", "pixel"), help="Coordinate unit (default: auto)")
    r.add_argument("--um-per-pixel", type=float, default=None, help="Micrometers per pixel/grid unit (e.g., 0.5 for Stereo-seq DNB)")
    r.add_argument("--direction", action="append", help="Directed pair 'Sender->Receiver' (repeatable; default all off-diagonal)")
    r.add_argument("--dis-thr", default=None, help="Spatial cutoff in μm or 'none' (default: auto by modality)")
    r.add_argument("--k-for-graph", type=int, default=10)
    r.add_argument("--support-adjustment", default="bh", choices=("bh", "raw"))
    r.add_argument("--support-permutations", type=int, default=None)
    r.add_argument("--support-seed", type=int, default=None)
    r.add_argument("--skip-b2", action="store_true")
    r.add_argument("--b2-n-null", type=int, default=999)
    r.add_argument("--b2-seed", type=int, default=None)
    r.add_argument("--n-jobs", type=int, default=1)
    r.add_argument("--quiet", action="store_true", help="Suppress stage progress messages")
    r.add_argument("--metabolite-obsm-key", default=None)
    r.add_argument("--sensor-types", default=None, help="Comma-separated MEBOCOST sensor types or 'all'")
    r.add_argument("--mature-mirna", default=None, help="TSV/CSV mature miRNA count/expression matrix")
    r.add_argument("--mirna-gene-proxy", action="store_true")
    r.add_argument("--rna-count-h5ad", default=None)
    r.add_argument("--rna-count-layer", default=None)
    r.add_argument("--mirna-reference-scope", default="within_cluster", choices=("within_cluster", "slice"))
    r.add_argument("--out", required=True, help="Output directory")
    r.set_defaults(func=_cmd_run)

    d = sub.add_parser("deg", help="Local B2 hotspot vs non-hotspot DEG + volcano plot")
    d.add_argument("--h5ad", required=True)
    d.add_argument("--run-dir", required=True)
    d.add_argument("--sender", required=True)
    d.add_argument("--receiver", required=True)
    d.add_argument("--sender-feature", required=True)
    d.add_argument("--receiver-feature", required=True)
    d.add_argument("--role", default="receiver", choices=("receiver", "sender"))
    d.add_argument("--control-feature", default=None)
    d.add_argument("--method", default="mannwhitneyu", choices=("mannwhitneyu", "welch_t"))
    d.add_argument("--log1p-input", default="auto", choices=("auto", "true", "false"), help="Input scale: 'auto' detects raw counts (CP10K, no expm1) vs log1p")
    d.add_argument("--out-csv", required=True)
    d.add_argument("--volcano-pdf", default=None)
    d.set_defaults(func=_cmd_deg)

    dist = sub.add_parser("distance", help="Single-gene expression vs boundary-distance profile")
    dist.add_argument("--sample", action="append", required=True, help="Sample 'Label=path.h5ad' (repeatable)")
    dist.add_argument("--gene", required=True)
    dist.add_argument("--cluster-key", required=True)
    dist.add_argument("--target-cluster", required=True)
    dist.add_argument("--reference-cluster", required=True)
    dist.add_argument("--spatial-key", default=None)
    dist.add_argument("--spatial-unit", default="auto", choices=("auto", "um", "nm", "mm", "pixel"))
    dist.add_argument("--um-per-pixel", type=float, default=None)
    dist.add_argument("--bins", default="0,25,50,100,200,inf")
    dist.add_argument("--out-csv", required=True)
    dist.add_argument("--pdf", default=None)
    dist.set_defaults(func=_cmd_distance)

    pl = sub.add_parser("plot", help="Generate publication PDFs from a saved EdgeTalk run")
    pl.add_argument("--kind", required=True, choices=("hotspot", "feature", "celltypes", "bars", "chord"))
    pl.add_argument("--run-dir", required=True)
    pl.add_argument("--h5ad", default=None)
    pl.add_argument("--sender", default=None)
    pl.add_argument("--receiver", default=None)
    pl.add_argument("--sender-feature", default=None)
    pl.add_argument("--receiver-feature", default=None)
    pl.add_argument("--feature", default=None)
    pl.add_argument("--module-genes", default=None, help="Comma-separated gene list for module score hotspot")
    pl.add_argument("--spatial-unit", default=None, choices=("auto", "um", "nm", "mm", "pixel"))
    pl.add_argument("--um-per-pixel", type=float, default=None)
    pl.add_argument("--sigma-um", type=float, default=20.0, help="Gaussian smoothing sigma in um (default: 20)")
    pl.add_argument("--grid-um", type=float, default=10.0, help="Grid bin size in um (default: 10)")
    pl.add_argument("--min-local-density", type=float, default=0.02, help="Min pooled density mask threshold (default: 0.02)")
    pl.add_argument("--boundary", action="store_true", help="Overlay two-region density-equality boundary")
    pl.add_argument("--component-color", default=None, help="Override B2 component contour color")
    pl.add_argument("--component-top-n", type=int, default=None, help="Display only top-N B2 components")
    pl.add_argument("--pdf", required=True)
    pl.set_defaults(func=_cmd_plot)

    info = sub.add_parser("info", help="Print EdgeTalk version and bundled database summary")
    info.set_defaults(func=lambda _: (print(json.dumps({"version": __version__, "modalities": ["lr", "metabolite", "mirna"], "species": ["human", "mouse"]}, indent=2)), 0)[1])
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
