"""Command-line interface for EdgeTalk (designed for direct shell and Agent Skill use)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Prevent BLAS thread oversubscription inside forked B2 / OT worker pools.
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from . import __version__
from .database import (
    DEFAULT_SENSOR_TYPES,
    load_lr_database,
    load_metabolite_database,
    load_mirtalk_database,
)
from .downstream import (
    compute_distance_expression_profile,
    compute_hotspot_deg,
    compute_module_scores,
    summarize_directions,
)
from .modalities import MatureMiRNAData, _parse_reaction_genes, resolve_gene_names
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
from .spatial import build_spatial_graph, extract_interface, resolve_spatial_coordinates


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


def _system_memory_gb() -> Optional[float]:
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            psize = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and psize > 0:
                return round((pages * psize) / (1024.0 ** 3), 1)
    except (OSError, ValueError):
        pass
    return None


def _fmt_duration(minutes: float) -> str:
    if minutes < 1.0:
        return f"{max(1, int(round(minutes * 60)))}s"
    if minutes < 60.0:
        return f"{minutes:.1f} min"
    return f"{minutes / 60.0:.1f} h"


def _infer_species_and_overlap(adata: Any, modality: str, species: str) -> Dict[str, Any]:
    """Infer human vs mouse (if species='auto') and count overlapping database candidate pairs."""
    var_names, gene_source = resolve_gene_names(adata, verbose=False)
    sample_syms = [g for g in var_names[:500] if g]

    def _count_overlap(sp: str) -> Tuple[int, str]:
        if modality == "lr":
            db = load_lr_database(sp)
            ref = set(db.interactions["ligand"]).union(db.interactions["receptor"])
            names, src = resolve_gene_names(adata, ref, verbose=False)
            nset = set(names)
            n_pairs = sum(
                1 for s, r in db.interactions[["ligand", "receptor"]].itertuples(index=False, name=None)
                if s in nset and r in nset
            )
            return n_pairs, src
        if modality == "metabolite":
            db = load_metabolite_database(sp, sensor_types=DEFAULT_SENSOR_TYPES)
            enz_ref = {g for f in db.reactions["gene"] for g in _parse_reaction_genes(f)}
            sens_ref = set(db.sensors["sensor"].astype(str))
            names, src = resolve_gene_names(adata, enz_ref | sens_ref, verbose=False)
            nset = set(names)
            obs_mets = {
                hmdb
                for hmdb, gf, d in db.reactions[["HMDB_ID", "gene", "direction"]].itertuples(index=False, name=None)
                if d == "product" and any(g in nset for g in _parse_reaction_genes(gf))
            }
            sub = db.sensors.drop_duplicates(["metabolite_id", "sensor"], keep="first")
            n_pairs = sum(
                1 for m, s in sub[["metabolite_id", "sensor"]].itertuples(index=False, name=None)
                if m in obs_mets and s in nset
            )
            return n_pairs, src
        db = load_mirtalk_database(sp)
        ref = set(db.interactions["target_gene"].astype(str))
        names, src = resolve_gene_names(adata, ref, verbose=False)
        nset = set(names)
        n_pairs = int(db.interactions["target_gene"].astype(str).isin(nset).sum())
        return n_pairs, src

    if species == "auto":
        n_h, src_h = _count_overlap("human")
        n_m, src_m = _count_overlap("mouse")
        if n_h > n_m:
            chosen, n_pairs, src = "human", n_h, src_h
        elif n_m > n_h:
            chosen, n_pairs, src = "mouse", n_m, src_m
        else:
            raw_v = [str(v) for v in adata.var_names[:50]]
            is_mouse = any(v.startswith("ENSMUSG") for v in raw_v) or (
                sum(1 for g in sample_syms if len(g) >= 2 and g[0].isupper() and g[1:].islower()) > len(sample_syms) * 0.4
            )
            chosen = "mouse" if is_mouse else "human"
            n_pairs, src = (n_m, src_m) if chosen == "mouse" else (n_h, src_h)
        return {
            "species": chosen,
            "inferred": True,
            "human_overlap_pairs": int(n_h),
            "mouse_overlap_pairs": int(n_m),
            "candidate_pairs": int(n_pairs),
            "gene_source": src,
            "var_names_example": [str(v) for v in adata.var_names[:5]],
        }

    n_pairs, src = _count_overlap(species)
    return {
        "species": species,
        "inferred": False,
        "candidate_pairs": int(n_pairs),
        "gene_source": src,
        "var_names_example": [str(v) for v in adata.var_names[:5]],
    }


def inspect_adata(
    adata: Any,
    *,
    modality: str = "lr",
    species: str = "auto",
    cluster_key: Optional[str] = None,
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    n_jobs: int = 4,
) -> Dict[str, Any]:
    """Read-only one-shot pre-flight diagnostic of an AnnData before running EdgeTalk."""
    n_obs, n_vars = int(adata.n_obs), int(adata.n_vars)
    env_info = {
        "cpu_count": int(os.cpu_count() or 1),
        "ram_gb": _system_memory_gb(),
        "slurm_available": bool(shutil.which("srun") or shutil.which("sbatch")),
        "n_jobs_assumed": max(1, int(n_jobs)),
    }

    # 1. Gene identifiers, species, and database overlap
    gene_info = _infer_species_and_overlap(adata, modality, species)

    # 2. Expression matrix scale check (sample up to 2,000 rows for speed)
    n_sample = min(n_obs, 2000)
    step = max(1, n_obs // max(n_sample, 1))
    X_sub = adata.X[::step]
    if sparse.issparse(X_sub):
        vals = np.asarray(X_sub.data, dtype=np.float64)
        min_v = float(vals.min()) if vals.size else 0.0
        if X_sub.nnz < X_sub.shape[0] * X_sub.shape[1]:
            min_v = min(0.0, min_v)
        max_v = float(vals.max()) if vals.size else 0.0
        pos_v = vals[vals > 0]
    else:
        arr = np.asarray(X_sub, dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        min_v = float(fin.min()) if fin.size else 0.0
        max_v = float(fin.max()) if fin.size else 0.0
        pos_v = fin[fin > 0]
    has_neg = min_v < 0.0
    is_int = bool(pos_v.size > 0 and np.all(np.abs(pos_v - np.rint(pos_v)) < 1e-6))
    has_uns_log1p = isinstance(getattr(adata, "uns", None), dict) and ("log1p" in adata.uns)
    layers = list(adata.layers.keys()) if getattr(adata, "layers", None) is not None else []
    has_raw = getattr(adata, "raw", None) is not None

    scale_warnings: List[str] = []
    if has_neg:
        scale_warnings.append(
            f"adata.X contains negative values (min={min_v:.3g}); it appears z-scored/scaled. "
            f"Use unscaled expression from adata.layers ({layers}) or adata.raw (present={has_raw})."
        )
    elif modality == "lr" and is_int and max_v > 20.0:
        scale_warnings.append(
            f"adata.X looks like raw integer counts (max={max_v:.0f}, all integers), while modality='lr' expects "
            f"log-normalized expression. Check adata.layers ({layers}) or normalize an in-memory copy (normalize_total + log1p)."
        )
    elif modality in ("metabolite", "mirna") and (not is_int) and (has_uns_log1p or max_v <= 20.0):
        scale_warnings.append(
            f"adata.X looks log-normalized (non-integer floats, max={max_v:.3g}, uns['log1p']={has_uns_log1p}), "
            f"while modality={modality!r} expects raw nonnegative RNA counts (do NOT normalize_total/log1p). "
            f"Check adata.layers ({layers}) or adata.raw (present={has_raw})."
        )
    if gene_info["candidate_pairs"] == 0:
        scale_warnings.append(
            f"0 candidate {modality!r} pairs overlapped bundled {gene_info['species']!r} DB "
            f"(gene_source={gene_info['gene_source']}). Check species or gene symbols."
        )

    matrix_info = {
        "min": round(min_v, 4),
        "max": round(max_v, 4),
        "is_integer_counts": is_int,
        "has_negative": has_neg,
        "has_uns_log1p": has_uns_log1p,
        "layers": layers,
        "has_raw": has_raw,
        "warnings": scale_warnings,
    }

    # 3. Multi-slice / multi-sample detection & candidate cluster_key columns
    slice_kw = ("sample", "batch", "library_id", "slice", "section", "donor", "patient", "condition", "timepoint", "orig.ident")
    cluster_kw = ("cell_type", "celltype", "cell_group", "annotation", "cluster", "region", "domain", "leiden", "louvain", "subclass", "lineage", "subtype", "class", "label")
    exclude_kw = ("barcode", "cell_id", "fov", "total_counts", "n_genes", "pct_counts", "area", "volume", "x_", "y_")

    multi_slice_candidates: List[Dict[str, Any]] = []
    cluster_candidates: List[Dict[str, Any]] = []

    for col in adata.obs.columns:
        low = str(col).lower()
        ser = adata.obs[col]
        is_cat_or_str = isinstance(ser.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(ser) or pd.api.types.is_string_dtype(ser)
        is_int_cluster = pd.api.types.is_integer_dtype(ser) and any(k in low for k in ("cluster", "leiden", "louvain", "region", "domain"))
        if not (is_cat_or_str or is_int_cluster):
            continue
        is_na = pd.isna(ser).to_numpy(dtype=bool)
        str_v = ser.astype(str).str.strip()
        is_miss = is_na | (str_v == "") | str_v.str.lower().isin(["nan", "none", "<na>"]).to_numpy(dtype=bool)
        valid_v = str_v.loc[~is_miss]
        n_uniq = int(valid_v.nunique())
        if n_uniq < 2 or n_uniq > 60:
            continue
        vc = valid_v.value_counts()
        top5 = [(str(k), int(v)) for k, v in vc.head(5).items()]

        if any(k in low for k in slice_kw):
            multi_slice_candidates.append({"column": str(col), "n_values": n_uniq, "top_values": top5})

        if any(k in low for k in exclude_kw) and not any(k in low for k in cluster_kw):
            continue
        priority = 0 if any(k in low for k in cluster_kw) else (2 if any(k in low for k in slice_kw) else 1)
        cluster_candidates.append({
            "column": str(col),
            "n_clusters": n_uniq,
            "n_missing": int(np.count_nonzero(is_miss)),
            "top_categories": top5,
            "_prio": priority,
        })

    cluster_candidates.sort(key=lambda d: (d["_prio"], abs(d["n_clusters"] - 10), d["column"]))
    for c in cluster_candidates:
        c.pop("_prio", None)

    # 4. Spatial coordinate unit check
    coords_um = None
    try:
        coords_um, _, cinfo = resolve_spatial_coordinates(
            adata, spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel, return_info=True
        )
        med_nn = float(cinfo.median_nn_um)
        if np.isfinite(med_nn) and med_nn <= 18.0:
            plot_preset = {"sigma_um": 20.0, "grid_um": 10.0, "min_local_density": 0.02, "tier": "dense_single_cell"}
        elif np.isfinite(med_nn) and med_nn <= 35.0:
            plot_preset = {"sigma_um": 35.0, "grid_um": 15.0, "min_local_density": 0.02, "tier": "medium_density"}
        else:
            plot_preset = {"sigma_um": 85.0, "grid_um": 20.0, "min_local_density": 0.015, "tier": "spot_level_sparse"}
        spatial_info: Dict[str, Any] = {
            "status": "ok",
            **cinfo.to_dict(),
            "recommended_plot_smoothing": plot_preset,
        }
    except (KeyError, ValueError) as exc:
        spatial_info = {
            "status": "needs_user_input",
            "available_obsm": list(adata.obsm.keys()),
            "error": str(exc).splitlines()[0],
            "action_required": "Specify spatial_unit ('um'/'nm'/'mm') or um_per_pixel (<float>).",
        }

    # 5. Directly adjacent cluster pairs & empirical runtime / RAM estimate (when cluster_key & coords are known)
    directions_info: Optional[Dict[str, Any]] = None
    if cluster_key is not None:
        if cluster_key not in adata.obs:
            raise KeyError(f"cluster_key {cluster_key!r} not found in adata.obs.")
        if coords_um is not None:
            raw_ser = adata.obs[cluster_key]
            is_na = pd.isna(raw_ser).to_numpy(dtype=bool)
            str_vals = raw_ser.astype(str).str.strip().to_numpy(dtype=str)
            is_miss = is_na | (str_vals == "") | np.isin(np.char.lower(str_vals), ("nan", "none", "<na>"))
            labels = np.where(is_miss, "", str_vals)
            n_missing = int(np.count_nonzero(is_miss))
            valid_clusters = sorted(c for c in set(labels.tolist()) if c)
            counts_map = {c: int(np.count_nonzero(labels == c)) for c in valid_clusters}

            edge_scale = None if modality == "mirna" else 1.0
            graph = build_spatial_graph(coords_um, k=10, max_edge_length_scale=edge_scale)
            src_lab = labels[graph.edge_source]
            dst_lab = labels[graph.edge_target]
            keep_e = (src_lab != "") & (dst_lab != "") & (src_lab != dst_lab)

            adj_pairs: List[Dict[str, Any]] = []
            if np.any(keep_e):
                edge_df = pd.DataFrame({"sender": src_lab[keep_e], "receiver": dst_lab[keep_e]})
                grp = edge_df.groupby(["sender", "receiver"], sort=False).size()
                for (s, r), cnt in grp.items():
                    ns, nr, ne = counts_map[str(s)], counts_map[str(r)], int(cnt)
                    adj_pairs.append({
                        "sender": str(s),
                        "receiver": str(r),
                        "n_sender": ns,
                        "n_receiver": nr,
                        "n_direct_edges": ne,
                        "low_contact": bool(ne < 10 or min(ns, nr) < 20),
                    })
                adj_pairs.sort(key=lambda x: (-x["n_direct_edges"], x["sender"], x["receiver"]))

            n_tot_off = len(valid_clusters) * max(len(valid_clusters) - 1, 0)
            n_adj = len(adj_pairs)
            n_sub = sum(1 for p in adj_pairs if not p["low_contact"])

            # Empirical peak RAM & runtime estimates calibrated to COAD (250k), Ovarian (407k), IS (30k), Liver (4k)
            eff_jobs = max(1, min(int(n_jobs), env_info["cpu_count"]))
            if sparse.issparse(adata.X):
                x_gb = (adata.X.nnz * 12.0 + (n_obs + 1) * 4.0) / (1024.0 ** 3)
            else:
                x_gb = (n_obs * n_vars * 8.0) / (1024.0 ** 3)
            n_cand = max(1, int(gene_info["candidate_pairs"]))
            work_gb = max(1.0, (n_obs * min(n_vars, max(n_cand, 200)) * 8.0) / (1024.0 ** 3) * 2.5 + n_obs * 1.2e-5)
            est_base_ram = 1.0 + x_gb + work_gb
            est_fork_ram = min(eff_jobs, 8) * max(0.3, n_obs * 6.0e-6)
            est_ram_mid = est_base_ram + est_fork_ram
            est_ram_lo, est_ram_hi = round(0.75 * est_ram_mid, 1), round(1.35 * est_ram_mid, 1)

            pair_scale = min(4.0, max(0.3, n_cand / 500.0))
            cell_scale = max(0.15, (n_obs / 50000.0) ** 0.75)
            par_div = max(1.0, (eff_jobs / 4.0) ** 0.65)
            fast_per_dir_min = max(0.05, 0.35 * cell_scale * pair_scale / par_div)
            b2_per_dir_min = max(0.3, 6.0 * cell_scale * min(2.0, pair_scale) / par_div)

            rec_notes: List[str] = []
            if env_info["ram_gb"] is not None and est_ram_hi > 0.75 * env_info["ram_gb"]:
                rec_notes.append(
                    f"Estimated peak RAM ({est_ram_lo}–{est_ram_hi} GB) approaches system RAM ({env_info['ram_gb']} GB); "
                    "reduce --n-jobs or run on a high-memory CPU node."
                )
            if env_info["slurm_available"] and (n_obs > 30000 or n_adj * b2_per_dir_min > 10.0):
                rec_notes.append("Slurm detected: submit heavy runs to a CPU compute node rather than running on the login node.")
            if n_adj > 8:
                rec_notes.append(
                    f"{n_adj} adjacent directions detected: consider running --skip-b2 (fast screen, "
                    f"~{_fmt_duration(n_adj * fast_per_dir_min)}) first, then run B2 on selected directions."
                )

            directions_info = {
                "cluster_key": cluster_key,
                "n_clusters": len(valid_clusters),
                "n_missing_labels": n_missing,
                "total_off_diagonal": n_tot_off,
                "n_adjacent_directions": n_adj,
                "n_zero_edge_skipped": n_tot_off - n_adj,
                "n_substantial_directions": n_sub,
                "estimated_peak_ram_gb": [est_ram_lo, est_ram_hi],
                "estimated_fast_screen_per_dir": _fmt_duration(fast_per_dir_min),
                "estimated_fast_screen_all_adjacent": _fmt_duration(n_adj * fast_per_dir_min),
                "estimated_full_b2_per_dir": _fmt_duration(b2_per_dir_min),
                "estimated_full_b2_all_adjacent": _fmt_duration(n_adj * b2_per_dir_min),
                "recommendations": rec_notes,
                "adjacent_pairs": adj_pairs,
            }

    return {
        "n_obs": n_obs,
        "n_vars": n_vars,
        "modality": modality,
        "environment": env_info,
        "genes": gene_info,
        "matrix": matrix_info,
        "multi_slice_candidates": multi_slice_candidates,
        "cluster_candidates": cluster_candidates,
        "spatial": spatial_info,
        "directions": directions_info,
    }


def _cmd_inspect(args: argparse.Namespace) -> int:
    adata = ad.read_h5ad(args.h5ad)
    report = inspect_adata(
        adata,
        modality=args.modality,
        species=args.species,
        cluster_key=args.cluster_key,
        spatial_key=args.spatial_key,
        spatial_unit=args.spatial_unit,
        um_per_pixel=args.um_per_pixel,
        n_jobs=args.n_jobs,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    env = report["environment"]
    g = report["genes"]
    m = report["matrix"]
    sp = report["spatial"]
    print(f"=== EdgeTalk Pre-flight Inspection ({args.h5ad}) ===")
    print(f"Shape        : {report['n_obs']:,} cells × {report['n_vars']:,} genes | modality={report['modality']}")
    print(
        f"Environment  : {env['cpu_count']} CPUs | RAM={env['ram_gb']} GB | "
        f"Slurm={'yes' if env['slurm_available'] else 'no'} (estimates assume n_jobs={env['n_jobs_assumed']})"
    )
    sp_tag = f"{g['species']} (auto-inferred)" if g["inferred"] else g["species"]
    print(f"Genes/DB     : species={sp_tag} | source={g['gene_source']} | candidate_pairs={g['candidate_pairs']:,}")
    print(
        f"Matrix X     : min={m['min']}, max={m['max']}, integer_counts={m['is_integer_counts']}, "
        f"uns['log1p']={m['has_uns_log1p']}, layers={m['layers']}, raw={m['has_raw']}"
    )
    for w in m["warnings"]:
        print(f"  [WARNING] {w}")

    if report["multi_slice_candidates"]:
        print("\nMulti-slice / sample columns detected (verify whether data contains >1 tissue section):")
        for ms in report["multi_slice_candidates"]:
            top_s = ", ".join(f"{k} ({v:,})" for k, v in ms["top_values"])
            print(f"  - {ms['column']} ({ms['n_values']} values): {top_s}")

    if sp["status"] == "ok":
        p = sp["recommended_plot_smoothing"]
        print(
            f"\nSpatial      : key={sp['spatial_key']} | unit={sp['source_unit']} (scale={sp['scale_to_um']:g}, "
            f"{sp['detection_method']}) | extent={sp['extent_um'][0]:.1f}×{sp['extent_um'][1]:.1f} μm | "
            f"median_NN={sp['median_nn_um']:.2f} μm"
        )
        print(f"Plot preset  : {p['tier']} (sigma_um={p['sigma_um']}, grid_um={p['grid_um']}, min_local_density={p['min_local_density']})")
    else:
        print(f"\nSpatial      : [NEEDS INPUT] {sp['error']}")
        print(f"  obsm keys  : {sp['available_obsm']} -> {sp['action_required']}")

    if report["directions"] is None:
        print("\nCandidate cluster_key columns in adata.obs (ask user to confirm one):")
        if not report["cluster_candidates"]:
            print("  (No categorical columns with 2–60 categories found in adata.obs)")
        for cc in report["cluster_candidates"][:10]:
            top_s = ", ".join(f"{k} ({v:,})" for k, v in cc["top_categories"])
            miss_s = f", missing={cc['n_missing']:,}" if cc["n_missing"] else ""
            print(f"  - {cc['column']} ({cc['n_clusters']} clusters{miss_s}): {top_s}")
    else:
        d = report["directions"]
        ram_lo, ram_hi = d["estimated_peak_ram_gb"]
        print(
            f"\nDirections   : cluster_key={d['cluster_key']!r} ({d['n_clusters']} clusters, "
            f"missing_excluded={d['n_missing_labels']:,})"
        )
        print(
            f"  Adjacent   : {d['n_adjacent_directions']} / {d['total_off_diagonal']} directed pairs have direct edges "
            f"({d['n_zero_edge_skipped']} zero-edge pairs skipped; {d['n_substantial_directions']} substantial with >=10 edges & >=20 cells/side)"
        )
        print(f"  Est. RAM   : ~{ram_lo}–{ram_hi} GB peak")
        print(
            f"  Est. Time  : fast screen (--skip-b2) ~{d['estimated_fast_screen_per_dir']}/dir "
            f"(all {d['n_adjacent_directions']}: ~{d['estimated_fast_screen_all_adjacent']}) | "
            f"full B2 ~{d['estimated_full_b2_per_dir']}/dir (all {d['n_adjacent_directions']}: ~{d['estimated_full_b2_all_adjacent']})"
        )
        for rec in d["recommendations"]:
            print(f"  [Advice] {rec}")
        top_n = max(1, int(args.top))
        print(f"\nTop {min(top_n, len(d['adjacent_pairs']))} directly adjacent pairs (by direct edges):")
        for idx, pair in enumerate(d["adjacent_pairs"][:top_n], start=1):
            flag = " [low-contact]" if pair["low_contact"] else ""
            print(
                f"  {idx:2d}. {pair['sender']} ({pair['n_sender']:,}) -> {pair['receiver']} ({pair['n_receiver']:,}) "
                f"| direct_edges={pair['n_direct_edges']:,}{flag}"
            )
    return 0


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

    ins = sub.add_parser("inspect", help="Pre-flight check: species, X scale, spatial unit, candidate cluster keys, adjacent pairs, and RAM/time estimate")
    ins.add_argument("--h5ad", required=True, help="Input AnnData .h5ad path")
    ins.add_argument("--modality", default="lr", choices=("lr", "metabolite", "mirna"))
    ins.add_argument("--species", default="auto", choices=("auto", "human", "mouse"))
    ins.add_argument("--cluster-key", default=None, help="Optional cluster key; omit to list candidate columns")
    ins.add_argument("--spatial-key", default=None)
    ins.add_argument("--spatial-unit", default="auto", choices=("auto", "um", "nm", "mm", "pixel"))
    ins.add_argument("--um-per-pixel", type=float, default=None)
    ins.add_argument("--n-jobs", type=int, default=4, help="Worker count used for runtime/RAM estimation (default: 4)")
    ins.add_argument("--top", type=int, default=30, help="Max adjacent pairs displayed in text mode (default: 30)")
    ins.add_argument("--json", action="store_true", help="Emit full inspection report as JSON")
    ins.set_defaults(func=_cmd_inspect)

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
