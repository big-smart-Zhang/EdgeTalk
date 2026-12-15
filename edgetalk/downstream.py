"""Downstream quantitative analyses: module scores, hotspot DEG, distance profiles, summaries."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.stats import mannwhitneyu, t as student_t, ttest_ind

from .modalities import resolve_gene_names
from .pipeline import DirectionResult, RunResult
from .spatial import InterfaceGeometry, point_to_interface_distance, resolve_spatial_coordinates
from .stats import bh_fdr


def _gene_expression_vector(adata: Any, gene: str, *, layer: Optional[str] = None) -> np.ndarray:
    names, _ = resolve_gene_names(adata, {str(gene)}, verbose=False)
    if gene not in names:
        raise KeyError(
            f"Gene {gene!r} not found in adata.var_names or standard adata.var symbol columns "
            f"(var_names[:5]={list(adata.var_names[:5])}, var.columns={list(adata.var.columns)})."
        )
    idx = names.index(gene)
    col = adata.X[:, idx] if layer is None else adata.layers[layer][:, idx]
    return col.toarray().ravel().astype(np.float64) if sparse.issparse(col) else np.asarray(col, dtype=np.float64).ravel()


def compute_module_scores(
    adata: Any,
    modules: Mapping[str, Sequence[str]],
    *,
    cell_mask: Optional[np.ndarray] = None,
    layer: Optional[str] = None,
    min_genes: int = 1,
) -> pd.DataFrame:
    """Compute population z-scored gene-module activity per cell.

    For each module, each present gene is standardized across `cell_mask`
    (or all cells if None) and averaged across genes in the module.
    """
    wanted_genes = {str(g) for gs in modules.values() for g in gs}
    resolved_names, _ = resolve_gene_names(adata, wanted_genes, verbose=False)
    var_map: Dict[str, int] = {}
    for i, g in enumerate(resolved_names):
        var_map.setdefault(g, i)
    X = adata.X if layer is None else adata.layers[layer]
    mask = np.ones(adata.n_obs, dtype=bool) if cell_mask is None else np.asarray(cell_mask, dtype=bool)
    if mask.shape != (adata.n_obs,):
        raise ValueError("cell_mask length must match adata.n_obs.")
    rows = np.flatnonzero(mask)

    scores: Dict[str, np.ndarray] = {}
    for name, gene_list in modules.items():
        present = [var_map[str(g)] for g in dict.fromkeys(gene_list) if str(g) in var_map]
        if len(present) < int(min_genes):
            raise ValueError(f"Module {name!r} has {len(present)} present genes (< min_genes={min_genes}).")
        sub = X[rows][:, present]
        arr = sub.toarray().astype(np.float64) if sparse.issparse(sub) else np.asarray(sub, dtype=np.float64)
        mu = arr.mean(axis=0, keepdims=True)
        sd = arr.std(axis=0, ddof=0, keepdims=True)
        sd_safe = np.where(sd > 0.0, sd, 1.0)
        z = np.where(sd > 0.0, (arr - mu) / sd_safe, 0.0)
        out = np.full(adata.n_obs, np.nan, dtype=np.float64)
        out[rows] = z.mean(axis=1)
        scores[str(name)] = out
    return pd.DataFrame(scores, index=adata.obs_names)


def compute_hotspot_deg(
    adata: Any,
    direction_result: DirectionResult,
    sender_feature: str,
    receiver_feature: str,
    *,
    role: str = "receiver",
    component_ranks: Optional[Sequence[int]] = None,
    control_feature: Optional[str] = None,
    layer: Optional[str] = None,
    method: str = "mannwhitneyu",
    min_cells_per_group: int = 10,
    min_pct: float = 0.05,
    pseudocount: Optional[float] = None,
    log1p_input: bool | str = "auto",
    normalize_counts: bool = True,
    target_sum: float = 1e4,
) -> pd.DataFrame:
    """Differential expression between B2 local hotspot cells and non-hotspot cells.

    Parameters
    ----------
    role : {'receiver', 'sender'}
        Compare hotspot vs non-hotspot cells within the receiver or sender cluster.
    component_ranks : sequence of int, optional
        Specific B2 `scan_rank` components to include; defaults to all significant components.
    control_feature : str, optional
        If provided (e.g., sensor/receptor gene `'TRPM2'`), restrict both hotspot and
        non-hotspot groups to cells with strictly positive expression of `control_feature`
        (local vs non-local receptor/sensor-positive comparison).
    method : {'mannwhitneyu', 'welch_t'}
        Two-sided per-gene statistical test followed by Benjamini-Hochberg FDR.
    log1p_input : {'auto', True, False}
        Whether the input expression matrix is already log1p-transformed.
        Under `'auto'` (default), raw integer counts (standard for `metabolite` and `mirna`
        modalities) or high-magnitude linear values (>20) are NEVER passed through `expm1`;
        raw integer counts are library-size normalized to linear CP10K (`target_sum=1e4`)
        when `normalize_counts=True` before computing `log2FC` and rank tests.
    """
    if role not in ("receiver", "sender"):
        raise ValueError("role must be 'receiver' or 'sender'.")
    if method not in ("mannwhitneyu", "welch_t"):
        raise ValueError("method must be 'mannwhitneyu' or 'welch_t'.")

    b2 = direction_result.b2_results.get((str(sender_feature), str(receiver_feature)))
    if not b2 or not b2.get("components"):
        raise ValueError(f"No significant B2 components found for ({sender_feature}, {receiver_feature}).")

    comps = b2["components"]
    if component_ranks is not None:
        wanted = set(int(r) for r in component_ranks)
        comps = [c for c in comps if int(c["scan_rank"]) in wanted]
    if not comps:
        raise ValueError("No B2 components matched component_ranks.")

    key = "receiver_obs_indices" if role == "receiver" else "sender_obs_indices"
    all_cluster_idx = (
        direction_result.receiver_obs_indices if role == "receiver" else direction_result.sender_obs_indices
    )
    hotspot_idx = np.unique(np.concatenate([np.asarray(c[key], dtype=np.int64) for c in comps]))
    hotspot_set = set(hotspot_idx.tolist())
    non_hotspot_idx = np.asarray([i for i in all_cluster_idx.tolist() if i not in hotspot_set], dtype=np.int64)

    if control_feature is not None:
        ctrl_vec = _gene_expression_vector(adata, str(control_feature), layer=layer)
        hotspot_idx = hotspot_idx[ctrl_vec[hotspot_idx] > 0.0]
        non_hotspot_idx = non_hotspot_idx[ctrl_vec[non_hotspot_idx] > 0.0]

    if hotspot_idx.size < int(min_cells_per_group) or non_hotspot_idx.size < int(min_cells_per_group):
        raise ValueError(
            f"Insufficient cells for DEG: hotspot={hotspot_idx.size}, non_hotspot={non_hotspot_idx.size} "
            f"(min_cells_per_group={min_cells_per_group})."
        )

    X = adata.X if layer is None else adata.layers[layer]
    X_hot = X[hotspot_idx]
    X_non = X[non_hotspot_idx]
    if sparse.issparse(X_hot):
        X_hot = X_hot.toarray()
    if sparse.issparse(X_non):
        X_non = X_non.toarray()
    X_hot = np.asarray(X_hot, dtype=np.float64)
    X_non = np.asarray(X_non, dtype=np.float64)

    # Determine input expression scale safely so raw counts (metabolite/mirna) are NEVER expm1-inverted.
    pos_hot = X_hot[np.isfinite(X_hot) & (X_hot > 0.0)]
    pos_non = X_non[np.isfinite(X_non) & (X_non > 0.0)]
    max_val = max(float(pos_hot.max()) if pos_hot.size else 0.0, float(pos_non.max()) if pos_non.size else 0.0)
    has_pos = (pos_hot.size + pos_non.size) > 0
    is_int_counts = bool(
        has_pos
        and (pos_hot.size == 0 or np.all(np.abs(pos_hot - np.rint(pos_hot)) < 1e-6))
        and (pos_non.size == 0 or np.all(np.abs(pos_non - np.rint(pos_non)) < 1e-6))
    )

    if isinstance(log1p_input, str):
        if log1p_input.strip().lower() != "auto":
            raise ValueError("log1p_input must be 'auto', True, or False.")
        has_uns_log1p = isinstance(getattr(adata, "uns", None), Mapping) and ("log1p" in adata.uns)
        if is_int_counts:
            use_log1p = False
            do_cp10k = bool(normalize_counts)
        elif max_val > 20.0:
            use_log1p = False
            do_cp10k = False
        elif direction_result.modality in ("metabolite", "mirna") and layer is None and not has_uns_log1p:
            use_log1p = False
            do_cp10k = False
        else:
            use_log1p = True
            do_cp10k = False
    else:
        use_log1p = bool(log1p_input)
        if use_log1p and max_val > 25.0:
            raise ValueError(
                f"log1p_input=True cannot be applied to values with max={max_val:.3g} (>25); "
                "input appears to be raw counts or linear expression. "
                "Pass log1p_input=False or log1p_input='auto'."
            )
        do_cp10k = (not use_log1p) and is_int_counts and bool(normalize_counts)

    if do_cp10k:
        lib_hot = X_hot.sum(axis=1, keepdims=True)
        lib_non = X_non.sum(axis=1, keepdims=True)
        X_hot = np.divide(X_hot * float(target_sum), lib_hot, out=np.zeros_like(X_hot), where=lib_hot > 0.0)
        X_non = np.divide(X_non * float(target_sum), lib_non, out=np.zeros_like(X_non), where=lib_non > 0.0)

    pc = float(pseudocount) if pseudocount is not None else (0.01 if (do_cp10k or (not use_log1p and max_val > 20.0)) else 1e-6)

    pct_hot = np.mean(X_hot > 0.0, axis=0)
    pct_non = np.mean(X_non > 0.0, axis=0)
    keep_genes = np.flatnonzero(np.maximum(pct_hot, pct_non) >= float(min_pct))

    resolved_genes, _ = resolve_gene_names(adata, verbose=False)
    var_names = list(resolved_genes)
    records: List[Dict[str, Any]] = []
    for gi in keep_genes:
        g_hot = X_hot[:, gi]
        g_non = X_non[:, gi]
        m_hot = float(g_hot.mean())
        m_non = float(g_non.mean())
        if use_log1p:
            lin_hot = float(np.expm1(g_hot).mean())
            lin_non = float(np.expm1(g_non).mean())
            log2fc = float(np.log2((lin_hot + pc) / (lin_non + pc)))
        else:
            log2fc = float(np.log2((m_hot + pc) / (m_non + pc)))

        if np.all(g_hot == g_hot[0]) and np.all(g_non == g_non[0]) and g_hot[0] == g_non[0]:
            stat, pval = 0.0, 1.0
        elif method == "mannwhitneyu":
            res = mannwhitneyu(g_hot, g_non, alternative="two-sided")
            stat, pval = float(res.statistic), float(res.pvalue)
        else:
            res = ttest_ind(g_hot, g_non, equal_var=False)
            stat, pval = float(res.statistic), float(res.pvalue)

        records.append({
            "gene": var_names[gi],
            "mean_hotspot": m_hot,
            "mean_non_hotspot": m_non,
            "diff_mean": m_hot - m_non,
            "log2FC": log2fc,
            "pct_hotspot": float(pct_hot[gi]),
            "pct_non_hotspot": float(pct_non[gi]),
            "n_hotspot": int(hotspot_idx.size),
            "n_non_hotspot": int(non_hotspot_idx.size),
            "statistic": stat,
            "pvalue": pval,
        })

    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["bh_fdr"] = bh_fdr(df["pvalue"].to_numpy())
    df["neg_log10_fdr"] = -np.log10(np.maximum(df["bh_fdr"].to_numpy(), 1e-300))
    return df.sort_values(["bh_fdr", "pvalue"], ascending=[True, True], kind="stable").reset_index(drop=True)


def compute_distance_expression_profile(
    adatas: Any | Mapping[str, Any],
    *,
    gene: str,
    cluster_key: str,
    target_cluster: str,
    reference_cluster: Optional[str] = None,
    interface: Optional[InterfaceGeometry | Mapping[str, InterfaceGeometry]] = None,
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    bins: Sequence[float] = (0.0, 25.0, 50.0, 100.0, 200.0, np.inf),
    bin_labels: Optional[Sequence[str]] = None,
    layer: Optional[str] = None,
) -> pd.DataFrame:
    """Compute binned mean (+/- SEM) expression of one gene vs boundary distance across >=1 samples.

    Distance is measured either to the shared `InterfaceGeometry` polyline(s) if provided,
    or as nearest-neighbor Euclidean distance from `target_cluster` cells to `reference_cluster` cells.
    """
    if isinstance(adatas, Mapping):
        sample_map = {str(k): v for k, v in adatas.items()}
    else:
        sample_map = {"Sample": adatas}

    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bins must be a strictly increasing 1D sequence of >=2 edges.")
    n_bins = edges.size - 1
    if bin_labels is None:
        labels_out = []
        for a, b in zip(edges[:-1], edges[1:]):
            if np.isinf(b):
                labels_out.append(f"≥{int(a) if float(a).is_integer() else a:g}")
            else:
                a_s = f"{int(a)}" if float(a).is_integer() else f"{a:g}"
                b_s = f"{int(b)}" if float(b).is_integer() else f"{b:g}"
                labels_out.append(f"{a_s}–{b_s}")
    else:
        if len(bin_labels) != n_bins:
            raise ValueError("bin_labels length must equal len(bins) - 1.")
        labels_out = [str(x) for x in bin_labels]

    rows: List[Dict[str, Any]] = []
    for sample_name, adata in sample_map.items():
        coords, _ = resolve_spatial_coordinates(
            adata, spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel
        )
        clu = adata.obs[cluster_key].astype(str).to_numpy()
        tgt_mask = clu == str(target_cluster)
        if not np.any(tgt_mask):
            continue
        tgt_coords = coords[tgt_mask]
        expr = _gene_expression_vector(adata, gene, layer=layer)[tgt_mask]

        iface = interface[sample_name] if isinstance(interface, Mapping) else interface
        if iface is not None:
            dists = point_to_interface_distance(tgt_coords, iface)
        elif reference_cluster is not None:
            ref_coords = coords[clu == str(reference_cluster)]
            if ref_coords.size == 0:
                continue
            dists, _ = cKDTree(ref_coords).query(tgt_coords, k=1)
        else:
            raise ValueError("Provide either 'interface' or 'reference_cluster' to define boundary distance.")

        bin_ids = np.searchsorted(edges[1:-1], dists, side="right")
        for bi in range(n_bins):
            vals = expr[(bin_ids == bi) & np.isfinite(dists)]
            n_c = int(vals.size)
            mean_v = float(vals.mean()) if n_c > 0 else np.nan
            sd_v = float(vals.std(ddof=1)) if n_c > 1 else 0.0
            sem_v = sd_v / np.sqrt(n_c) if n_c > 1 else np.nan
            rows.append({
                "sample": sample_name,
                "gene": str(gene),
                "target_cluster": str(target_cluster),
                "bin_index": bi,
                "bin_label": labels_out[bi],
                "bin_low": float(edges[bi]),
                "bin_high": float(edges[bi + 1]),
                "n_cells": n_c,
                "mean_expression": mean_v,
                "sem_expression": sem_v,
            })

    return pd.DataFrame(rows)


def summarize_directions(
    result: RunResult | pd.DataFrame,
    *,
    only_significant: bool = True,
    only_local_significant: bool = False,
    sample_label: Optional[str] = None,
) -> pd.DataFrame:
    """Aggregate communication counts and total transport mass per (sender -> receiver) direction."""
    df = result.summary if isinstance(result, RunResult) else result
    if df.empty:
        return pd.DataFrame(columns=[
            "sample", "sender_cluster", "receiver_cluster", "direction",
            "n_pairs", "total_transport_mass", "mean_btes",
        ])

    sub = df.copy()
    if only_local_significant and "local_significant" in sub:
        sub = sub.loc[sub["local_significant"].fillna(False).astype(bool)]
    elif only_significant and "passed_gate" in sub:
        sub = sub.loc[sub["passed_gate"].fillna(False).astype(bool)]

    # Preserve all tested directions with count 0 if none passed.
    all_dirs = df[["sender_cluster", "receiver_cluster"]].drop_duplicates().reset_index(drop=True)
    if sub.empty:
        agg = all_dirs.copy()
        agg["n_pairs"] = 0
        agg["total_transport_mass"] = 0.0
        agg["mean_btes"] = np.nan
    else:
        grouped = (
            sub.groupby(["sender_cluster", "receiver_cluster"], as_index=False)
            .agg(
                n_pairs=("BTES", "size"),
                total_transport_mass=("observed_transport_mass", "sum"),
                mean_btes=("BTES", "mean"),
            )
        )
        agg = all_dirs.merge(grouped, on=["sender_cluster", "receiver_cluster"], how="left")
        agg["n_pairs"] = agg["n_pairs"].fillna(0).astype(int)
        agg["total_transport_mass"] = agg["total_transport_mass"].fillna(0.0)

    agg["direction"] = agg["sender_cluster"].astype(str) + " → " + agg["receiver_cluster"].astype(str)
    agg.insert(0, "sample", str(sample_label) if sample_label is not None else "Sample")
    return agg


def compare_hotspot_groups(
    values: pd.DataFrame | Mapping[str, np.ndarray],
    hotspot_mask: np.ndarray,
    background_mask: Optional[np.ndarray] = None,
    *,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Compare hotspot vs non-hotspot cell groups across modules/features with mean, 95% t-CI, and Mann-Whitney U."""
    df_vals = pd.DataFrame(values) if not isinstance(values, pd.DataFrame) else values
    h_mask = np.asarray(hotspot_mask, dtype=bool)
    b_mask = (~h_mask) if background_mask is None else np.asarray(background_mask, dtype=bool)
    rows: List[Dict[str, Any]] = []
    for col in df_vals.columns:
        arr = pd.to_numeric(df_vals[col], errors="coerce").to_numpy(dtype=np.float64)
        hv = arr[h_mask & np.isfinite(arr)]
        bv = arr[b_mask & np.isfinite(arr)]
        if hv.size == 0 or bv.size == 0:
            continue
        def _mean_ci(v):
            n = v.size
            m = float(v.mean())
            if n < 2:
                return m, 0.0
            se = float(v.std(ddof=1) / np.sqrt(n))
            half = float(student_t.ppf(0.975, df=n - 1) * se)
            return m, half
        hm, hci = _mean_ci(hv)
        bm, bci = _mean_ci(bv)
        pval = float(mannwhitneyu(hv, bv, alternative=alternative).pvalue)
        rows.append({
            "feature": str(col),
            "n_hotspot": int(hv.size),
            "n_other": int(bv.size),
            "mean_hotspot": hm,
            "ci95_hotspot": hci,
            "median_hotspot": float(np.median(hv)),
            "mean_other": bm,
            "ci95_other": bci,
            "median_other": float(np.median(bv)),
            "diff_mean": hm - bm,
            "pvalue": pval,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["bh_fdr"] = bh_fdr(out["pvalue"].to_numpy())
    return out


__all__ = [
    "compute_module_scores",
    "compute_hotspot_deg",
    "compare_hotspot_groups",
    "compute_distance_expression_profile",
    "summarize_directions",
]
