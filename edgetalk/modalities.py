"""Unified modality signal builders for Ligand-Receptor, Metabolite-Sensor, and miRNA-Target."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.stats import nbinom, poisson

from .database import (
    DEFAULT_SENSOR_TYPES,
    LRDatabase,
    MetaboliteDatabase,
    MiRTalkDatabase,
    load_lr_database,
    load_metabolite_database,
    load_mirtalk_database,
)

_ENZYME_BRACKET_RE = re.compile(r"\[[^\]]*\]$")
_GENE_SYMBOL_VAR_CANDIDATES: Tuple[str, ...] = (
    "feature_name",
    "gene_symbols",
    "gene_symbol",
    "gene_name",
    "gene_short_name",
    "symbol",
    "Symbol",
    "HGNC",
    "gene",
)
_ENSEMBL_RE = re.compile(r"^ENS[A-Z]*G\d+", re.IGNORECASE)


def resolve_gene_names(
    adata: Any,
    reference_genes: Optional[set[str]] = None,
    *,
    verbose: bool = True,
) -> Tuple[Tuple[str, ...], str]:
    """Resolve gene symbols from adata.var_names, automatically falling back to adata.var symbol columns.

    Handles datasets (e.g., 10x Xenium / Ensembl-indexed h5ad) where adata.var_names stores
    Ensembl IDs (ENSG.../ENSMUSG...) while gene symbols live in adata.var['feature_name'] etc.
    Never mutates `adata`.
    """
    var_names = tuple(str(v) for v in adata.var_names)
    if reference_genes is not None:
        if any(v in reference_genes for v in var_names):
            return var_names, "var_names"
    else:
        sample = var_names[: min(50, len(var_names))]
        is_ensembl = bool(sample) and (sum(bool(_ENSEMBL_RE.match(v)) for v in sample) / len(sample) >= 0.5)
        if not is_ensembl:
            return var_names, "var_names"

    var_df = getattr(adata, "var", None)
    if var_df is not None:
        best_col: Optional[str] = None
        best_syms: Optional[Tuple[str, ...]] = None
        best_hits = 0
        for col in _GENE_SYMBOL_VAR_CANDIDATES:
            if col not in var_df.columns:
                continue
            vals = tuple("" if pd.isna(x) else str(x).strip() for x in var_df[col].tolist())
            if reference_genes is None:
                if any(vals):
                    best_col, best_syms, best_hits = col, vals, 1
                    break
            else:
                hits = sum(1 for v in set(vals) if v in reference_genes)
                if hits > best_hits:
                    best_col, best_syms, best_hits = col, vals, hits
        if best_col is not None and best_syms is not None and best_hits > 0:
            if verbose:
                example = var_names[0] if var_names else ""
                print(
                    f"[EdgeTalk] Gene symbols auto-resolved from adata.var[{best_col!r}] "
                    f"({best_hits} matched reference genes; adata.var_names example: {example!r})",
                    flush=True,
                )
            return best_syms, f"var[{best_col!r}]"

    return var_names, "var_names"


def _extract_dense_by_positions(adata: Any, positions: Sequence[int], *, layer: Optional[str] = None) -> np.ndarray:
    if not positions:
        return np.empty((adata.n_obs, 0), dtype=np.float64)
    X = adata.X if layer is None else adata.layers[layer]
    mat = X[:, list(positions)]
    if sparse.issparse(mat):
        mat = mat.toarray()
    return np.asarray(mat, dtype=np.float64)


@dataclass(frozen=True)
class MetaboliteData:
    """Observation-aligned nonnegative metabolite score matrix."""

    matrix: np.ndarray  # (n_obs, n_metabolites)
    metabolite_ids: Tuple[str, ...]
    obs_names: Tuple[str, ...]
    source: str = "mebocost_enzyme_estimate"


@dataclass(frozen=True)
class MatureMiRNAData:
    """Observation-aligned nonnegative mature-miRNA measurement matrix."""

    matrix: np.ndarray  # (n_obs, n_mirnas)
    mature_features: Tuple[str, ...]
    obs_names: Tuple[str, ...]
    source: str = "mature_measurement"


@dataclass(frozen=True)
class PreparedModality:
    """Unified full-slice interaction representation consumed by EdgeTalk core OT and stats."""

    modality: str  # "lr" | "metabolite" | "mirna"
    sender_matrix: np.ndarray  # (n_obs, n_sender_features)
    receiver_matrix: np.ndarray  # (n_obs, n_receiver_features)
    sender_features: Tuple[str, ...]
    receiver_features: Tuple[str, ...]
    pairs: pd.DataFrame  # sender_feature, receiver_feature, regulation (optional), meta cols
    interaction_mask: np.ndarray  # (n_sender_features, n_receiver_features), 1.0 or inf
    metadata: Dict[str, Any] = field(default_factory=dict)


def _scale_matrix_q95(matrix: np.ndarray) -> Tuple[np.ndarray, float]:
    """Scale nonnegative matrix by its 95th percentile of strictly positive entries."""
    arr = np.asarray(matrix, dtype=np.float64)
    pos = arr[arr > 0.0]
    if pos.size == 0:
        return arr.copy(), 1.0
    scale = float(np.quantile(pos, 0.95, method="linear"))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return arr / scale, scale


def _extract_dense(adata: Any, features: Sequence[str], *, layer: Optional[str] = None) -> np.ndarray:
    if not features:
        return np.empty((adata.n_obs, 0), dtype=np.float64)
    mat = adata[:, list(features)].X if layer is None else adata[:, list(features)].layers[layer]
    if sparse.issparse(mat):
        mat = mat.toarray()
    return np.asarray(mat, dtype=np.float64)


def _build_mask(
    sender_features: Sequence[str],
    receiver_features: Sequence[str],
    pairs: Sequence[Tuple[str, str]],
) -> np.ndarray:
    mask = np.full((len(sender_features), len(receiver_features)), np.inf, dtype=np.float64)
    s_map = {f: i for i, f in enumerate(sender_features)}
    r_map = {f: j for j, f in enumerate(receiver_features)}
    for s, r in pairs:
        si, rj = s_map.get(s), r_map.get(r)
        if si is not None and rj is not None:
            mask[si, rj] = 1.0
    return mask


# ---------------------------------------------------------------------------
# 1. Ligand-Receptor (LR) modality
# ---------------------------------------------------------------------------


def prepare_lr_modality(
    adata: Any,
    *,
    species: str = "human",
    database: Optional[LRDatabase | pd.DataFrame | str] = None,
    min_cells: int = 10,
    min_mean_expression: float = 0.0,
    ligands: Optional[Sequence[str]] = None,
    receptors: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> PreparedModality:
    """Prepare full-slice LR expression matrices and feasibility mask."""
    db = database if isinstance(database, LRDatabase) else load_lr_database(species, custom_db=database)
    db_genes = set(db.interactions["ligand"]).union(db.interactions["receptor"])
    var_names, gene_source = resolve_gene_names(adata, db_genes, verbose=verbose)
    var_set = set(var_names)
    var_idx: Dict[str, int] = {}
    for i, g in enumerate(var_names):
        var_idx.setdefault(g, i)

    lig_allow = set(map(str, ligands)) if ligands is not None else set(db.interactions["ligand"])
    rec_allow = set(map(str, receptors)) if receptors is not None else set(db.interactions["receptor"])

    cand_pairs = [
        (s, r)
        for s, r in db.interactions[["ligand", "receptor"]].itertuples(index=False, name=None)
        if s in var_set and r in var_set and s in lig_allow and r in rec_allow
    ]
    cand_genes = sorted({g for pair in cand_pairs for g in pair})
    if not cand_genes:
        raise ValueError(
            f"No ligand-receptor pairs overlap adata gene names (checked var_names[:5]={list(adata.var_names[:5])}, "
            f"var.columns={list(adata.var.columns)})."
        )

    # Global expression filter matching reference core.py.
    X = adata.X
    col_pos = [var_idx[g] for g in cand_genes]
    sub = X[:, col_pos]
    if sparse.issparse(sub):
        sub_csc = sub.tocsc()
        n_pos = np.diff(sub_csc.indptr)
        means = np.asarray(sub_csc.mean(axis=0)).ravel()
    else:
        arr = np.asarray(sub, dtype=np.float64)
        n_pos = np.count_nonzero(arr > 0, axis=0)
        means = arr.mean(axis=0)
    keep = {
        g
        for g, cnt, mn in zip(cand_genes, n_pos, means)
        if int(cnt) >= int(min_cells) and float(mn) >= float(min_mean_expression)
    }

    valid_pairs = [(s, r) for s, r in cand_pairs if s in keep and r in keep]
    if not valid_pairs:
        raise ValueError("No ligand-receptor pairs passed global expression filtering.")

    s_feats = tuple(sorted({s for s, _ in valid_pairs}))
    r_feats = tuple(sorted({r for _, r in valid_pairs}))
    pairs_df = pd.DataFrame(valid_pairs, columns=["sender_feature", "receiver_feature"])
    pairs_df["regulation"] = ""

    return PreparedModality(
        modality="lr",
        sender_matrix=_extract_dense_by_positions(adata, [var_idx[g] for g in s_feats]),
        receiver_matrix=_extract_dense_by_positions(adata, [var_idx[g] for g in r_feats]),
        sender_features=s_feats,
        receiver_features=r_feats,
        pairs=pairs_df,
        interaction_mask=_build_mask(s_feats, r_feats, valid_pairs),
        metadata={"species": db.species, "database": db.source, "min_cells": int(min_cells), "gene_source": gene_source},
    )


# ---------------------------------------------------------------------------
# 2. Metabolite-Sensor (M-S) modality
# ---------------------------------------------------------------------------


def _parse_reaction_genes(gene_field: str) -> Tuple[str, ...]:
    genes = []
    for token in str(gene_field).split("; "):
        cleaned = _ENZYME_BRACKET_RE.sub("", token.strip()).strip()
        if cleaned:
            genes.append(cleaned)
    return tuple(genes)


class MebocostEstimator:
    """Estimate per-cell nonnegative metabolite levels from MEBOCOST enzyme reactions."""

    def __init__(self, species: str = "human", *, method: str = "mean") -> None:
        if method not in ("mean", "median"):
            raise ValueError("method must be 'mean' or 'median'.")
        self.species = species
        self.method = method

    def estimate(
        self,
        adata: Any,
        *,
        database: Optional[MetaboliteDatabase] = None,
        verbose: bool = True,
    ) -> MetaboliteData:
        db = database or load_metabolite_database(self.species)

        # Group observed enzymes by HMDB_ID and direction (product vs substrate).
        prod_by_met: Dict[str, List[str]] = {}
        sub_by_met: Dict[str, List[str]] = {}
        met_order: List[str] = []
        seen_mets = set()
        all_enzymes: set[str] = set()

        for hmdb, gene_str, direction in db.reactions[["HMDB_ID", "gene", "direction"]].itertuples(index=False, name=None):
            if hmdb not in seen_mets:
                seen_mets.add(hmdb)
                met_order.append(hmdb)
            genes = _parse_reaction_genes(gene_str)
            all_enzymes.update(genes)
            if direction == "product":
                prod_by_met.setdefault(hmdb, []).extend(genes)
            elif direction == "substrate":
                sub_by_met.setdefault(hmdb, []).extend(genes)

        var_names, _ = resolve_gene_names(adata, all_enzymes, verbose=verbose)
        var_positions: Dict[str, List[int]] = {}
        for idx, name in enumerate(var_names):
            var_positions.setdefault(name, []).append(idx)

        X = adata.X
        X_csc = X.tocsc() if sparse.issparse(X) else None
        X_arr = None if X_csc is not None else np.asarray(X, dtype=np.float64)

        def _pool_expr(gene_list: Sequence[str]) -> Optional[np.ndarray]:
            unique_genes = list(dict.fromkeys(gene_list))
            cols = []
            for g in unique_genes:
                if g in var_positions:
                    cols.extend(var_positions[g])
            if not cols:
                return None
            if X_csc is not None:
                mat = X_csc[:, cols].toarray().astype(np.float64, copy=False)
            else:
                mat = X_arr[:, cols]
            return mat.mean(axis=1) if self.method == "mean" else np.median(mat, axis=1)

        kept_ids: List[str] = []
        cols_out: List[np.ndarray] = []
        for hmdb in met_order:
            p_vec = _pool_expr(prod_by_met.get(hmdb, ()))
            if p_vec is None:
                continue  # MEBOCOST rule: omit metabolites without observed production enzymes.
            s_vec = _pool_expr(sub_by_met.get(hmdb, ()))
            raw = p_vec if s_vec is None else (p_vec - s_vec)
            kept_ids.append(hmdb)
            cols_out.append(np.maximum(raw, 0.0))

        if not cols_out:
            raise ValueError(
                "No MEBOCOST metabolites have observed production enzymes in adata "
                f"(checked var_names[:5]={list(adata.var_names[:5])}, var.columns={list(adata.var.columns)})."
            )
        matrix = np.column_stack(cols_out).astype(np.float64, copy=False)
        return MetaboliteData(
            matrix=matrix,
            metabolite_ids=tuple(kept_ids),
            obs_names=tuple(str(o) for o in adata.obs_names),
        )


def load_metabolite_data_from_adata(
    adata: Any,
    obsm_key: str = "edgetalk_metabolite_scores",
) -> MetaboliteData:
    """Read precomputed metabolite scores stored in adata.obsm[obsm_key] (DataFrame or array)."""
    if obsm_key not in adata.obsm:
        raise KeyError(f"obsm[{obsm_key!r}] not found in adata.")
    raw = adata.obsm[obsm_key]
    if isinstance(raw, pd.DataFrame):
        met_ids = tuple(str(c).strip().upper() for c in raw.columns)
        mat = np.maximum(np.asarray(raw.to_numpy(), dtype=np.float64), 0.0)
    else:
        meta = adata.uns.get("edgetalk_metabolite_ids") or adata.uns.get("metabolite_ids")
        if meta is None:
            raise ValueError("Array obsm metabolite matrix requires adata.uns['edgetalk_metabolite_ids'].")
        met_ids = tuple(str(c).strip().upper() for c in meta)
        mat = np.maximum(np.asarray(raw, dtype=np.float64), 0.0)
    return MetaboliteData(
        matrix=mat,
        metabolite_ids=met_ids,
        obs_names=tuple(str(o) for o in adata.obs_names),
        source=f"adata.obsm[{obsm_key!r}]",
    )


def prepare_metabolite_modality(
    adata: Any,
    *,
    species: str = "human",
    sensor_types: Optional[str | Sequence[str]] = DEFAULT_SENSOR_TYPES,
    metabolite_data: Optional[MetaboliteData] = None,
    metabolite_obsm_key: Optional[str] = None,
    database: Optional[MetaboliteDatabase] = None,
    verbose: bool = True,
) -> PreparedModality:
    """Prepare full-slice Q95-scaled metabolite-sensor matrices and feasibility mask."""
    db = database or load_metabolite_database(species, sensor_types=sensor_types)
    if metabolite_data is None:
        if metabolite_obsm_key is not None and metabolite_obsm_key in adata.obsm:
            metabolite_data = load_metabolite_data_from_adata(adata, metabolite_obsm_key)
        else:
            metabolite_data = MebocostEstimator(species=db.species).estimate(adata, database=db, verbose=verbose)

    obs_names = tuple(str(o) for o in adata.obs_names)
    if metabolite_data.obs_names != obs_names:
        raise ValueError("metabolite_data.obs_names must match adata.obs_names exactly.")

    met_idx = {m: i for i, m in enumerate(metabolite_data.metabolite_ids)}
    sensor_ref = set(db.sensors["sensor"].astype(str))
    var_names, gene_source = resolve_gene_names(adata, sensor_ref, verbose=False)
    var_idx: Dict[str, int] = {}
    for i, g in enumerate(var_names):
        var_idx.setdefault(g, i)

    pair_rows = db.sensors.drop_duplicates(["metabolite_id", "sensor"], keep="first")
    keep_mask = [
        (m in met_idx) and (s in var_idx)
        for m, s in pair_rows[["metabolite_id", "sensor"]].itertuples(index=False, name=None)
    ]
    pair_rows = pair_rows.loc[keep_mask].reset_index(drop=True)
    if pair_rows.empty:
        raise ValueError(
            "No MEBOCOST metabolite-sensor pairs overlap the input data "
            f"(checked var_names[:5]={list(adata.var_names[:5])}, var.columns={list(adata.var.columns)})."
        )

    valid_pairs = list(pair_rows[["metabolite_id", "sensor"]].itertuples(index=False, name=None))
    sel_mets = {m for m, _ in valid_pairs}
    s_feats = tuple(m for m in metabolite_data.metabolite_ids if m in sel_mets)
    r_feats = tuple(sorted({s for _, s in valid_pairs}))

    s_cols = np.asarray([met_idx[m] for m in s_feats], dtype=np.int64)
    s_mat_scaled, s_q95 = _scale_matrix_q95(np.maximum(metabolite_data.matrix[:, s_cols], 0.0))
    r_mat_scaled, r_q95 = _scale_matrix_q95(_extract_dense_by_positions(adata, [var_idx[s] for s in r_feats]))

    pairs_df = pd.DataFrame({
        "sender_feature": pair_rows["metabolite_id"].astype(str),
        "receiver_feature": pair_rows["sensor"].astype(str),
        "metabolite_name": pair_rows["metabolite_name"].astype(str),
        "sensor_type": pair_rows["sensor_type"].astype(str),
        "regulation": "",
    })

    return PreparedModality(
        modality="metabolite",
        sender_matrix=s_mat_scaled,
        receiver_matrix=r_mat_scaled,
        sender_features=s_feats,
        receiver_features=r_feats,
        pairs=pairs_df,
        interaction_mask=_build_mask(s_feats, r_feats, valid_pairs),
        metadata={
            "species": db.species,
            "database": db.source,
            "sensor_types": db.sensor_types,
            "sender_scale_q95": s_q95,
            "receiver_scale_q95": r_q95,
            "metabolite_source": metabolite_data.source,
            "gene_source": gene_source,
        },
    )


# ---------------------------------------------------------------------------
# 3. miRNA-Target modality (mature measurement or host-gene proxy)
# ---------------------------------------------------------------------------


def _expand_collapsed_mature(name: str) -> Tuple[str, ...]:
    if "/" not in name:
        return (name,)
    parts = [p.strip() for p in name.split("/") if p.strip()]
    if not parts:
        return ()
    m = re.match(r"^([a-z]{3}-(?:miR|let)-)", parts[0])
    prefix = m.group(1) if m else ""
    out = []
    for idx, p in enumerate(parts):
        out.append(p if (idx == 0 or re.match(r"^[a-z]{3}-", p)) else prefix + p)
    return tuple(dict.fromkeys(out))


def _screen_negative_block(
    counts: csr_matrix,
    positions: np.ndarray,
    library: np.ndarray,
    indices: np.ndarray,
    threshold: float,
) -> np.ndarray:
    total = float(library.sum())
    result = np.zeros((len(library), len(indices)), dtype=np.float64)
    if total <= 0.0 or len(indices) == 0:
        return result
    for start in range(0, len(indices), 128):
        chunk = slice(start, start + 128)
        cols = indices[chunk]
        obs = np.rint(counts[:, positions[cols]].toarray().astype(np.float64))
        ref_chunk = obs.sum(axis=0) / total
        expected = library[:, None] * ref_chunk
        shortfall = expected - obs
        expected_sq = np.square(expected).sum(axis=0)
        excess_var = (np.square(shortfall) - obs).sum(axis=0)
        phi = np.maximum(
            0.0,
            np.divide(excess_var, expected_sq, out=np.zeros_like(expected_sq), where=expected_sq > 0),
        )
        screened = np.maximum(shortfall, 0.0) / library[:, None]
        row, col = np.where((obs == 0) & (shortfall > 0))
        if len(row):
            mean_v, phi_v = expected[row, col], phi[col]
            use_pois = phi_v == 0
            lt = np.empty(len(row), dtype=np.float64)
            if np.any(use_pois):
                lt[use_pois] = poisson.cdf(0, mean_v[use_pois])
            use_nb = ~use_pois
            if np.any(use_nb):
                lt[use_nb] = nbinom.cdf(0, 1.0 / phi_v[use_nb], 1.0 / (1.0 + mean_v[use_nb] * phi_v[use_nb]))
            rejected = ~(lt <= threshold)
            screened[row[rejected], col[rejected]] = 0.0
        result[:, chunk] = screened
    return result


def prepare_mirna_modality(
    adata: Any,
    *,
    species: str = "mouse",
    cluster_key: Optional[str] = None,
    mature: Optional[MatureMiRNAData] = None,
    gene_proxy: bool = False,
    rna_count_adata: Optional[Any] = None,
    rna_count_layer: Optional[str] = None,
    target_lower_tail_threshold: Optional[float] = 0.05,
    target_reference_scope: str = "within_cluster",
    min_target_detection: float = 0.10,
    database: Optional[MiRTalkDatabase] = None,
    verbose: bool = True,
) -> PreparedModality:
    """Prepare full-slice Q95-scaled joint positive+negative miRNA-target matrices."""
    if (mature is None) == (not gene_proxy):
        raise ValueError("Provide either 'mature=MatureMiRNAData(...)' or 'gene_proxy=True'.")
    if target_reference_scope not in ("within_cluster", "slice"):
        raise ValueError("target_reference_scope must be 'within_cluster' or 'slice'.")

    count_obj = adata if rna_count_adata is None else rna_count_adata
    if tuple(str(o) for o in count_obj.obs_names) != tuple(str(o) for o in adata.obs_names):
        raise ValueError("rna_count_adata.obs_names must match adata.obs_names.")
    raw_counts = count_obj.X if rna_count_layer is None else count_obj.layers[rna_count_layer]
    counts = csr_matrix(raw_counts, dtype=np.float64)
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0):
        raise ValueError("RNA count matrix must contain finite nonnegative counts.")

    full_db = database or load_mirtalk_database(species)
    count_var_names, gene_source = resolve_gene_names(
        count_obj, set(full_db.interactions["target_gene"].astype(str)), verbose=verbose
    )
    db = database or load_mirtalk_database(species, target_genes=list(count_var_names))
    interactions = db.interactions

    # Match senders (mature or host-gene proxy).
    if mature is not None:
        if mature.obs_names != tuple(str(o) for o in adata.obs_names):
            raise ValueError("mature.obs_names must match adata.obs_names.")
        desired = tuple(dict.fromkeys(interactions["miRNA_mature"].tolist()))
        db_set = set(desired)
        exact = {f for f in mature.mature_features if f in db_set}
        map_rows = []
        for f in desired:
            if f in exact:
                map_rows.append({"sender_feature": f, "miRNA_mature": f})
        for f in mature.mature_features:
            if f in exact or "/" not in f:
                continue
            for member in _expand_collapsed_mature(f):
                if member in db_set:
                    map_rows.append({"sender_feature": f, "miRNA_mature": member})
        if not map_rows:
            raise ValueError("No mature miRNA features matched miRTalkDB.")
        map_df = pd.DataFrame(map_rows)
        map_df["_mo"] = np.arange(len(map_df))
        rel = interactions.copy()
        rel["_ro"] = np.arange(len(rel))
        merged = rel.merge(map_df, on="miRNA_mature", how="inner", sort=False)
        merged = merged.sort_values(["_ro", "_mo"], kind="stable")
        runtime = merged[["sender_feature", "target_gene", "regulation", "miRNA_mature"]].drop_duplicates(
            ["sender_feature", "target_gene", "regulation"], keep="first"
        ).reset_index(drop=True)
        mat_idx = {f: i for i, f in enumerate(mature.mature_features)}
        source_mode = "mature"
    else:
        sender_var_names, _ = resolve_gene_names(
            adata, set(db.source_mappings["gene"].astype(str)), verbose=False
        )
        sender_var_idx: Dict[str, int] = {}
        for i, g in enumerate(sender_var_names):
            sender_var_idx.setdefault(g, i)
        maps = db.source_mappings.loc[
            db.source_mappings["gene"].isin(sender_var_idx), ["miRNA_mature", "gene"]
        ].drop_duplicates(["miRNA_mature", "gene"], keep="first")
        if maps.empty:
            raise ValueError("No miRNA host genes matched adata gene names.")
        maps = maps.copy()
        maps["_mo"] = np.arange(len(maps))
        rel = interactions.copy()
        rel["_ro"] = np.arange(len(rel))
        merged = rel.merge(maps, on="miRNA_mature", how="inner", sort=False)
        merged = merged.sort_values(["_ro", "_mo"], kind="stable").rename(columns={"gene": "sender_feature"})
        runtime = merged[["sender_feature", "target_gene", "regulation", "miRNA_mature"]].drop_duplicates(
            ["sender_feature", "target_gene", "regulation"], keep="first"
        ).reset_index(drop=True)
        source_mode = "gene_proxy"

    # Filter target genes to >= min_target_detection among library_size > 0 spots.
    count_var_idx: Dict[str, int] = {}
    for i, g in enumerate(count_var_names):
        count_var_idx.setdefault(g, i)
    runtime = runtime.loc[runtime["target_gene"].isin(count_var_idx)].reset_index(drop=True)
    lib_size = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
    measured = lib_size > 0
    n_measured = int(np.count_nonzero(measured))
    if n_measured < 2:
        raise ValueError("At least two measured spots (library_size > 0) are required for miRNA mode.")

    cand_targets = tuple(dict.fromkeys(runtime["target_gene"].tolist()))
    cand_pos = np.asarray([count_var_idx[g] for g in cand_targets], dtype=np.int64)
    det_counts = np.asarray((counts[measured][:, cand_pos] > 0).sum(axis=0)).ravel()
    det_frac = det_counts / float(n_measured)
    kept_targets = tuple(g for g, fr in zip(cand_targets, det_frac) if fr >= float(min_target_detection))
    if not kept_targets:
        raise ValueError("No miRNA target genes passed the detection fraction filter.")

    kept_set = set(kept_targets)
    runtime = runtime.loc[runtime["target_gene"].isin(kept_set)].reset_index(drop=True)

    # Order targets: positive targets first, then negative targets (disjoint by DB conflict removal).
    pos_df = runtime.loc[runtime["regulation"] == "positive"]
    neg_df = runtime.loc[runtime["regulation"] == "negative"]
    pos_targets = tuple(dict.fromkeys(pos_df["target_gene"].tolist()))
    neg_targets = tuple(dict.fromkeys(neg_df["target_gene"].tolist()))
    ordered_targets = pos_targets + neg_targets
    target_positions = np.asarray([count_var_idx[g] for g in ordered_targets], dtype=np.int64)
    is_neg = np.array([False] * len(pos_targets) + [True] * len(neg_targets), dtype=bool)

    # Build raw receiver target scores (positive: fraction C/s; negative: within-cluster/slice deficit + optional NB zero screening).
    t_counts = counts[:, target_positions]
    scores = t_counts.toarray().astype(np.float64, copy=False)
    np.divide(scores, lib_size[:, None], out=scores, where=measured[:, None])
    scores[~measured] = 0.0

    ref_groups = None
    if target_reference_scope == "within_cluster":
        if cluster_key is None or cluster_key not in adata.obs:
            raise ValueError("cluster_key is required when target_reference_scope='within_cluster'.")
        ref_groups = adata.obs[cluster_key].astype(str).to_numpy()

    neg_idx = np.flatnonzero(is_neg)
    if neg_idx.size > 0:
        if target_lower_tail_threshold is not None:
            # Exact NB/Poisson zero-only lower-tail screening.
            frac = np.flatnonzero(np.abs(counts.data - np.rint(counts.data)) > 1e-6)
            frac_rows = np.unique(np.searchsorted(counts.indptr[1:], frac, side="right")) if frac.size else np.empty(0, dtype=np.int64)
            valid = measured.copy()
            valid[frac_rows] = False
            scores[:, neg_idx] = 0.0
            if ref_groups is None:
                scores[np.ix_(valid, neg_idx)] = _screen_negative_block(
                    counts[valid], target_positions, lib_size[valid], neg_idx, float(target_lower_tail_threshold)
                )
            else:
                for grp in dict.fromkeys(ref_groups.tolist()):
                    g_rows = np.flatnonzero((ref_groups == grp) & valid)
                    if len(g_rows) < 2:
                        continue
                    scores[np.ix_(g_rows, neg_idx)] = _screen_negative_block(
                        counts[g_rows], target_positions, lib_size[g_rows], neg_idx, float(target_lower_tail_threshold)
                    )
        else:
            # Unscreened deficit.
            if ref_groups is None:
                ref = np.asarray(t_counts[:, neg_idx].sum(axis=0), dtype=np.float64).ravel() / max(float(lib_size.sum()), 1.0)
                scores[:, neg_idx] = np.maximum(ref - scores[:, neg_idx], 0.0)
            else:
                for grp in dict.fromkeys(ref_groups.tolist()):
                    g_rows = np.flatnonzero((ref_groups == grp) & measured)
                    if len(g_rows) == 0:
                        continue
                    g_tot = max(float(lib_size[g_rows].sum()), 1.0)
                    g_ref = np.asarray(t_counts[g_rows][:, neg_idx].sum(axis=0), dtype=np.float64).ravel() / g_tot
                    scores[np.ix_(g_rows, neg_idx)] = np.maximum(g_ref - scores[np.ix_(g_rows, neg_idx)], 0.0)
            scores[~measured] = 0.0

    # Full-slice independent Q95 scaling on sender matrix AND combined receiver target scores.
    s_feats = tuple(dict.fromkeys(runtime["sender_feature"].tolist()))
    if mature is not None:
        s_cols = np.asarray([mat_idx[f] for f in s_feats], dtype=np.int64)
        s_raw = np.maximum(mature.matrix[:, s_cols], 0.0)
    else:
        s_raw = np.maximum(_extract_dense_by_positions(adata, [sender_var_idx[f] for f in s_feats]), 0.0)

    s_mat_scaled, s_q95 = _scale_matrix_q95(s_raw)
    r_mat_scaled, r_q95 = _scale_matrix_q95(scores)

    # Order pairs: positive first then negative, preserving source order.
    ordered_runtime = pd.concat([pos_df, neg_df], ignore_index=True)
    valid_pairs = list(ordered_runtime[["sender_feature", "target_gene"]].itertuples(index=False, name=None))
    pairs_df = pd.DataFrame({
        "sender_feature": ordered_runtime["sender_feature"].astype(str),
        "receiver_feature": ordered_runtime["target_gene"].astype(str),
        "regulation": ordered_runtime["regulation"].astype(str),
        "miRNA_mature": ordered_runtime["miRNA_mature"].astype(str),
    })

    return PreparedModality(
        modality="mirna",
        sender_matrix=s_mat_scaled,
        receiver_matrix=r_mat_scaled,
        sender_features=s_feats,
        receiver_features=ordered_targets,
        pairs=pairs_df,
        interaction_mask=_build_mask(s_feats, ordered_targets, valid_pairs),
        metadata={
            "species": db.species,
            "database": db.source,
            "source_mode": source_mode,
            "target_reference_scope": target_reference_scope,
            "target_lower_tail_threshold": target_lower_tail_threshold,
            "sender_scale_q95": s_q95,
            "receiver_scale_q95": r_q95,
            "gene_source": gene_source,
        },
    )


__all__ = [
    "MetaboliteData",
    "MatureMiRNAData",
    "PreparedModality",
    "MebocostEstimator",
    "resolve_gene_names",
    "load_metabolite_data_from_adata",
    "prepare_lr_modality",
    "prepare_metabolite_modality",
    "prepare_mirna_modality",
]
