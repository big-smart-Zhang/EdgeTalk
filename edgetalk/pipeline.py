"""Unified three-modality EdgeTalk pipeline and structured result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz

from .database import DEFAULT_SENSOR_TYPES
from .modalities import (
    MatureMiRNAData,
    MetaboliteData,
    PreparedModality,
    prepare_lr_modality,
    prepare_metabolite_modality,
    prepare_mirna_modality,
)
from .ot import compute_btes, solve_joint_ot
from .spatial import (
    SpatialCoordInfo,
    SpatialGraph,
    build_spatial_graph,
    compute_spatial_cost,
    format_spatial_summary,
    prepare_b2_geometry,
    resolve_spatial_coordinates,
    validate_spatial_scale,
)
from .stats import direct_edge_support_test, evaluate_gate, test_b2


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_") or "item"


@dataclass
class DirectionResult:
    """Complete output for one (sender_cluster -> receiver_cluster) direction."""

    sender_cluster: str
    receiver_cluster: str
    modality: str
    sender_obs_indices: np.ndarray
    receiver_obs_indices: np.ndarray
    summary: pd.DataFrame  # All pairs with observed/null mass, BTES, support raw/BH, Neff, B2
    transport_matrices: Dict[Tuple[str, str], csr_matrix] = field(default_factory=dict)  # BTES > 0 pairs
    b2_results: Dict[Tuple[str, str], Dict[str, Any]] = field(default_factory=dict)  # gate-passing pairs

    @property
    def positive_btes(self) -> pd.DataFrame:
        return self.summary.loc[np.isfinite(self.summary["BTES"]) & (self.summary["BTES"] > 0)].reset_index(drop=True)

    @property
    def significant(self) -> pd.DataFrame:
        return self.summary.loc[self.summary["passed_gate"].fillna(False)].reset_index(drop=True)

    @property
    def local_significant(self) -> pd.DataFrame:
        return self.summary.loc[self.summary["local_significant"].fillna(False)].reset_index(drop=True)


@dataclass
class RunResult:
    """Multi-direction EdgeTalk run output with disk save/load support."""

    modality: str
    cluster_key: str
    spatial_key: str
    parameters: Dict[str, Any]
    directions: Dict[Tuple[str, str], DirectionResult] = field(default_factory=dict)

    @property
    def summary(self) -> pd.DataFrame:
        frames = [d.summary for d in self.directions.values() if not d.summary.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    @property
    def significant(self) -> pd.DataFrame:
        df = self.summary
        return df.loc[df["passed_gate"].fillna(False)].reset_index(drop=True) if not df.empty else df

    @property
    def local_significant(self) -> pd.DataFrame:
        df = self.summary
        return df.loc[df["local_significant"].fillna(False)].reset_index(drop=True) if not df.empty else df

    def get_direction(self, sender_cluster: str, receiver_cluster: str) -> DirectionResult:
        return self.directions[(str(sender_cluster), str(receiver_cluster))]

    def get_transport(self, sender_cluster: str, receiver_cluster: str, sender_feature: str, receiver_feature: str) -> csr_matrix:
        return self.get_direction(sender_cluster, receiver_cluster).transport_matrices[(str(sender_feature), str(receiver_feature))]

    def get_b2_components(self, sender_cluster: str, receiver_cluster: str, sender_feature: str, receiver_feature: str) -> List[Dict[str, Any]]:
        b2 = self.get_direction(sender_cluster, receiver_cluster).b2_results.get((str(sender_feature), str(receiver_feature)))
        return [] if b2 is None else list(b2.get("components", []))

    def save(self, output_dir: str | Path) -> Path:
        """Persist summary CSV, BTES>0 transport matrices (.npz), and B2 local components."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        self.summary.to_csv(root / "summary.csv", index=False)

        manifest = {
            "modality": self.modality,
            "cluster_key": self.cluster_key,
            "spatial_key": self.spatial_key,
            "parameters": self.parameters,
            "directions": [],
        }

        for (s_clu, r_clu), d_res in self.directions.items():
            d_slug = f"{_safe_name(s_clu)}__to__{_safe_name(r_clu)}"
            d_dir = root / "directions" / d_slug
            t_dir = d_dir / "transport"
            b_dir = d_dir / "b2"
            t_dir.mkdir(parents=True, exist_ok=True)
            b_dir.mkdir(parents=True, exist_ok=True)

            d_res.summary.to_csv(d_dir / "summary.csv", index=False)
            np.savez_compressed(
                d_dir / "obs_indices.npz",
                sender_obs_indices=d_res.sender_obs_indices,
                receiver_obs_indices=d_res.receiver_obs_indices,
            )

            t_index = {}
            for (sf, rf), mat in d_res.transport_matrices.items():
                fname = f"{_safe_name(sf)}__{_safe_name(rf)}.npz"
                save_npz(t_dir / fname, mat, compressed=True)
                t_index[f"{sf}::{rf}"] = fname

            b2_index = {}
            for (sf, rf), b2 in d_res.b2_results.items():
                p_slug = f"{_safe_name(sf)}__{_safe_name(rf)}"
                p_dir = b_dir / p_slug
                p_dir.mkdir(parents=True, exist_ok=True)
                comp_meta = []
                for comp in b2.get("components", []):
                    c_file = f"component_{comp['scan_rank']:02d}.npz"
                    np.savez_compressed(
                        p_dir / c_file,
                        node_ids=comp["node_ids"],
                        sender_local_indices=comp["sender_local_indices"],
                        receiver_local_indices=comp["receiver_local_indices"],
                        sender_obs_indices=comp["sender_obs_indices"],
                        receiver_obs_indices=comp["receiver_obs_indices"],
                        edge_sender_local=comp["edge_sender_local"],
                        edge_receiver_local=comp["edge_receiver_local"],
                        edge_weights=comp["edge_weights"],
                    )
                    comp_meta.append({
                        "scan_rank": int(comp["scan_rank"]),
                        "statistic": float(comp["statistic"]),
                        "pvalue": float(comp["pvalue"]),
                        "n_nodes": int(comp["n_nodes"]),
                        "n_sender": int(comp["n_sender"]),
                        "n_receiver": int(comp["n_receiver"]),
                        "total_mass": float(comp["total_mass"]),
                        "mass_fraction": float(comp["mass_fraction"]),
                        "file": c_file,
                    })
                meta_json = {
                    "sender_feature": sf,
                    "receiver_feature": rf,
                    "global_pvalue": None if not np.isfinite(b2["global_pvalue"]) else float(b2["global_pvalue"]),
                    "observed_max_statistic": float(b2["observed_max_statistic"]),
                    "significant": bool(b2["significant"]),
                    "n_components": int(b2["n_components"]),
                    "components": comp_meta,
                }
                (p_dir / "complete.json").write_text(json.dumps(meta_json, indent=2) + "\n")
                b2_index[f"{sf}::{rf}"] = p_slug

            manifest["directions"].append({
                "sender_cluster": s_clu,
                "receiver_cluster": r_clu,
                "dir": d_slug,
                "n_btes_positive_transport": len(t_index),
                "n_b2_tested": len(b2_index),
                "transport_index": t_index,
                "b2_index": b2_index,
            })

        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return root

    @classmethod
    def load(cls, output_dir: str | Path) -> "RunResult":
        """Reload a saved RunResult from disk."""
        root = Path(output_dir)
        manifest = json.loads((root / "manifest.json").read_text())
        directions: Dict[Tuple[str, str], DirectionResult] = {}
        for entry in manifest["directions"]:
            d_dir = root / "directions" / entry["dir"]
            sum_csv = d_dir / "summary.csv"
            try:
                summary = pd.read_csv(sum_csv) if sum_csv.is_file() else pd.DataFrame()
            except pd.errors.EmptyDataError:
                summary = pd.DataFrame()
            idx_npz = np.load(d_dir / "obs_indices.npz")
            t_mats = {}
            for key, fname in entry.get("transport_index", {}).items():
                sf, rf = key.split("::", 1)
                t_mats[(sf, rf)] = load_npz(d_dir / "transport" / fname).tocsr()
            b2_res = {}
            for key, p_slug in entry.get("b2_index", {}).items():
                sf, rf = key.split("::", 1)
                p_dir = d_dir / "b2" / p_slug
                meta = json.loads((p_dir / "complete.json").read_text())
                comps = []
                for cm in meta.get("components", []):
                    arrs = np.load(p_dir / cm["file"])
                    c_dict = {k: v for k, v in cm.items() if k != "file"}
                    for ak in arrs.files:
                        c_dict[ak] = arrs[ak]
                    comps.append(c_dict)
                b2_res[(sf, rf)] = {
                    "global_pvalue": float("nan") if meta["global_pvalue"] is None else float(meta["global_pvalue"]),
                    "observed_max_statistic": float(meta["observed_max_statistic"]),
                    "significant": bool(meta["significant"]),
                    "n_components": int(meta["n_components"]),
                    "components": comps,
                }
            directions[(entry["sender_cluster"], entry["receiver_cluster"])] = DirectionResult(
                sender_cluster=entry["sender_cluster"],
                receiver_cluster=entry["receiver_cluster"],
                modality=manifest["modality"],
                sender_obs_indices=idx_npz["sender_obs_indices"],
                receiver_obs_indices=idx_npz["receiver_obs_indices"],
                summary=summary,
                transport_matrices=t_mats,
                b2_results=b2_res,
            )
        return cls(
            modality=manifest["modality"],
            cluster_key=manifest["cluster_key"],
            spatial_key=manifest["spatial_key"],
            parameters=manifest["parameters"],
            directions=directions,
        )


# Default modality hyperparameters matching the 5 validated studies.
_MODALITY_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "lr": {
        "dis_thr": 200.0,
        "graph_max_edge_length_scale": 1.0,
        "support_permutations": 100_000,
        "support_seed": 123,
        "b2_seed": 123,
    },
    "metabolite": {
        "dis_thr": 500.0,
        "graph_max_edge_length_scale": 1.0,
        "support_permutations": 100_000,
        "support_seed": 1,
        "b2_seed": 123,
    },
    "mirna": {
        "dis_thr": None,
        "graph_max_edge_length_scale": None,
        "support_permutations": 100_000,
        "support_seed": 1,
        "b2_seed": 123,
    },
}


class EdgeTalk:
    """Unified spatial boundary cell-cell communication analyzer across LR, M-S, and miRNA."""

    def __init__(
        self,
        adata: Any,
        *,
        cluster_key: str,
        modality: str = "lr",
        species: str = "human",
        spatial_key: Optional[str] = None,
        spatial_unit: str = "auto",
        um_per_pixel: Optional[float] = None,
        dis_thr: Optional[float] | object = "auto",
        k_for_graph: int = 10,
        graph_max_edge_length: Optional[float] = None,
        graph_max_edge_length_scale: Optional[float] | object = "auto",
        graph_max_edge_length_percentile: float = 50.0,
        eps_p: float = 0.1,
        penalty_coef: float = 0.1,
        ot_tolerance: float = 1e-5,
        max_iter: int = 10000,
        support_adjustment: str = "bh",
        support_permutations: Optional[int] = None,
        support_distance_bins: int = 20,
        support_seed: Optional[int] = None,
        p_cutoff: float = 0.05,
        min_neff: float = 10.0,
        min_neff_fraction: float = 0.001,
        run_b2: bool = True,
        b2_n_null: int = 999,
        b2_seed: Optional[int] = None,
        b2_distance_bins: int = 20,
        n_jobs: int = 1,
        verbose: bool = True,
        # Modality-specific preparation options
        min_cells: int = 10,
        min_mean_expression: float = 0.0,
        database: Optional[Any] = None,
        sensor_types: Optional[str | Sequence[str]] = DEFAULT_SENSOR_TYPES,
        metabolite_data: Optional[MetaboliteData] = None,
        metabolite_obsm_key: Optional[str] = None,
        mature_mirna: Optional[MatureMiRNAData] = None,
        mirna_gene_proxy: bool = False,
        rna_count_adata: Optional[Any] = None,
        rna_count_layer: Optional[str] = None,
        mirna_lower_tail_threshold: Optional[float] = 0.05,
        mirna_reference_scope: str = "within_cluster",
        mirna_min_target_detection: float = 0.10,
    ) -> None:
        mod = str(modality).strip().lower()
        if mod not in _MODALITY_DEFAULTS:
            raise ValueError("modality must be one of 'lr', 'metabolite', or 'mirna'.")
        if support_adjustment not in ("bh", "raw"):
            raise ValueError("support_adjustment must be 'bh' or 'raw'.")
        if cluster_key not in adata.obs:
            raise KeyError(f"cluster_key {cluster_key!r} not found in adata.obs.")

        defaults = _MODALITY_DEFAULTS[mod]
        self.adata = adata
        self.modality = mod
        self.cluster_key = str(cluster_key)
        self.species = str(species)
        self.spatial_unit = str(spatial_unit)
        self.um_per_pixel = None if um_per_pixel is None else float(um_per_pixel)
        self.coords, self.spatial_key, self.coord_info = resolve_spatial_coordinates(
            adata,
            spatial_key,
            spatial_unit=spatial_unit,
            um_per_pixel=um_per_pixel,
            return_info=True,
        )
        raw_series = adata.obs[self.cluster_key]
        is_na = pd.isna(raw_series).to_numpy(dtype=bool)
        str_vals = raw_series.astype(str).str.strip().to_numpy(dtype=str)
        is_missing = is_na | (str_vals == "") | np.isin(np.char.lower(str_vals), ("nan", "none", "<na>"))
        self.labels = np.where(is_missing, "", str_vals)
        self.n_missing_labels = int(np.count_nonzero(is_missing))

        self.dis_thr = defaults["dis_thr"] if dis_thr == "auto" else (None if dis_thr is None else float(dis_thr))
        self.verbose = bool(verbose)
        validate_spatial_scale(self.coord_info, self.dis_thr)
        self._log(format_spatial_summary(self.coord_info, self.dis_thr))
        if self.n_missing_labels > 0:
            n_valid = int(len(self.labels) - self.n_missing_labels)
            n_clusters = len({c for c in self.labels.tolist() if c})
            self._log(
                f"[EdgeTalk] Excluded {self.n_missing_labels:,} cell(s) with missing {self.cluster_key!r} labels "
                f"({n_valid:,} labeled cells retained across {n_clusters} clusters)"
            )
        edge_scale = (
            defaults["graph_max_edge_length_scale"]
            if graph_max_edge_length_scale == "auto"
            else graph_max_edge_length_scale
        )
        self.eps_p = float(eps_p)
        self.penalty_coef = float(penalty_coef)
        self.ot_tolerance = float(ot_tolerance)
        self.max_iter = int(max_iter)
        self.support_adjustment = support_adjustment
        self.support_permutations = int(
            defaults["support_permutations"] if support_permutations is None else support_permutations
        )
        self.support_distance_bins = int(support_distance_bins)
        self.support_seed = int(defaults["support_seed"] if support_seed is None else support_seed)
        self.p_cutoff = float(p_cutoff)
        self.min_neff = float(min_neff)
        self.min_neff_fraction = float(min_neff_fraction)
        self.run_b2 = bool(run_b2)
        self.b2_n_null = int(b2_n_null)
        self.b2_seed = int(defaults["b2_seed"] if b2_seed is None else b2_seed)
        self.b2_distance_bins = int(b2_distance_bins)
        self.n_jobs = int(n_jobs)

        # Build shared global spatial graph & direct-edge support plan.
        t0 = time.perf_counter()
        self.graph: SpatialGraph = build_spatial_graph(
            self.coords,
            k=int(k_for_graph),
            max_edge_length=graph_max_edge_length,
            max_edge_length_scale=edge_scale,
            max_edge_length_percentile=float(graph_max_edge_length_percentile),
        )
        max_e = "unpruned" if self.graph.max_edge_length is None else f"max_edge={self.graph.max_edge_length:.2f} μm"
        self._log(
            f"[EdgeTalk] [Init 1/2] Spatial graph ready: {adata.n_obs:,} cells, "
            f"{self.graph.edge_source.size:,} edges (k={self.graph.k}, {max_e}) [{time.perf_counter() - t0:.1f}s]"
        )

        # Prepare unified full-slice modality matrices & interaction mask.
        t1 = time.perf_counter()
        if mod == "lr":
            self.prepared: PreparedModality = prepare_lr_modality(
                adata,
                species=species,
                database=database,
                min_cells=min_cells,
                min_mean_expression=min_mean_expression,
                verbose=self.verbose,
            )
        elif mod == "metabolite":
            self.prepared = prepare_metabolite_modality(
                adata,
                species=species,
                sensor_types=sensor_types,
                metabolite_data=metabolite_data,
                metabolite_obsm_key=metabolite_obsm_key,
                database=database,
                verbose=self.verbose,
            )
        else:
            self.prepared = prepare_mirna_modality(
                adata,
                species=species,
                cluster_key=self.cluster_key,
                mature=mature_mirna,
                gene_proxy=mirna_gene_proxy,
                rna_count_adata=rna_count_adata,
                rna_count_layer=rna_count_layer,
                target_lower_tail_threshold=mirna_lower_tail_threshold,
                target_reference_scope=mirna_reference_scope,
                min_target_detection=mirna_min_target_detection,
                database=database,
                verbose=self.verbose,
            )
        self._log(
            f"[EdgeTalk] [Init 2/2] Modality {mod!r} ready ({self.species}): "
            f"{len(self.prepared.pairs):,} candidate pairs "
            f"({len(self.prepared.sender_features):,} senders × {len(self.prepared.receiver_features):,} receivers) "
            f"[{time.perf_counter() - t1:.1f}s]"
        )

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def _default_directions(self) -> List[Tuple[str, str]]:
        clusters = sorted(c for c in set(self.labels.tolist()) if c)
        if len(clusters) < 2:
            raise ValueError(
                f"At least 2 non-missing clusters in adata.obs[{self.cluster_key!r}] are required "
                f"(found {len(clusters)}: {clusters}; excluded {self.n_missing_labels:,} missing-label cells)."
            )
        return [(s, r) for s in clusters for r in clusters if s != r]

    def run_direction(
        self,
        sender_cluster: str,
        receiver_cluster: str,
        *,
        _dir_label: Optional[str] = None,
    ) -> DirectionResult:
        """Run the full unified pipeline for one directed (sender -> receiver) cluster pair."""
        s_clu, r_clu = str(sender_cluster), str(receiver_cluster)
        s_idx = np.flatnonzero(self.labels == s_clu).astype(np.int64)
        r_idx = np.flatnonzero(self.labels == r_clu).astype(np.int64)
        if s_idx.size == 0 or r_idx.size == 0:
            raise ValueError(f"Empty cluster in direction {s_clu!r} -> {r_clu!r}.")

        prefix = f"Direction {_dir_label}: " if _dir_label else "Direction: "
        self._log(f"[EdgeTalk] {prefix}{s_clu} ({s_idx.size:,}) → {r_clu} ({r_idx.size:,})")

        t_ot = time.perf_counter()
        M_sp_raw = compute_spatial_cost(
            self.graph,
            s_idx,
            r_idx,
            dis_thr=self.dis_thr,
            normalize_globally=False,
            n_jobs=self.n_jobs,
        )
        if M_sp_raw.nnz > 0:
            if self.dis_thr is not None and np.isfinite(float(self.dis_thr)) and float(self.dis_thr) > 0:
                scale = float(self.dis_thr)
            else:
                scale = float(M_sp_raw.data.max())
            M_sp = (
                csr_matrix((M_sp_raw.data / scale, M_sp_raw.indices, M_sp_raw.indptr), shape=M_sp_raw.shape, copy=False)
                if scale > 0
                else M_sp_raw
            )
        else:
            M_sp = M_sp_raw
        obs_mats, null_masses = solve_joint_ot(
            self.prepared.sender_matrix[s_idx],
            self.prepared.receiver_matrix[r_idx],
            self.prepared.interaction_mask,
            M_sp,
            eps_p=self.eps_p,
            penalty_coef=self.penalty_coef,
            max_iter=self.max_iter,
            tol=self.ot_tolerance,
            max_workers=self.n_jobs,
        )

        s_map = {f: i for i, f in enumerate(self.prepared.sender_features)}
        r_map = {f: j for j, f in enumerate(self.prepared.receiver_features)}

        rows: List[Dict[str, Any]] = []
        btes_pos_transport: Dict[Tuple[str, str], csr_matrix] = {}

        for rec in self.prepared.pairs.to_dict(orient="records"):
            sf = str(rec["sender_feature"])
            rf = str(rec["receiver_feature"])
            key_ij = (s_map[sf], r_map[rf])
            if key_ij not in null_masses or key_ij not in obs_mats:
                continue
            mat = obs_mats[key_ij]
            obs_mass = float(mat.sum())
            null_mass = float(null_masses[key_ij])
            btes = compute_btes(obs_mass, null_mass)
            row = {
                "sender_cluster": s_clu,
                "receiver_cluster": r_clu,
                "modality": self.modality,
                "sender_feature": sf,
                "receiver_feature": rf,
                "regulation": str(rec.get("regulation", "")),
                "observed_transport_mass": obs_mass,
                "null_transport_mass": null_mass,
                "BTES": btes,
            }
            for extra_col in ("metabolite_name", "sensor_type", "miRNA_mature"):
                if extra_col in rec:
                    row[extra_col] = rec[extra_col]
            rows.append(row)
            if np.isfinite(btes) and btes > 0.0 and mat is not None:
                btes_pos_transport[(sf, rf)] = mat.tocsr()

        if not rows:
            self._log(f"  [1/4] OT & BTES done: 0 active pairs [{time.perf_counter() - t_ot:.1f}s]")
            return DirectionResult(
                sender_cluster=s_clu,
                receiver_cluster=r_clu,
                modality=self.modality,
                sender_obs_indices=s_idx,
                receiver_obs_indices=r_idx,
                summary=pd.DataFrame(),
            )

        df = pd.DataFrame(rows)
        df = df.sort_values("BTES", ascending=False, na_position="last", kind="stable").reset_index(drop=True)

        # Support test (BH + raw) on BTES > 0 pairs (grouped by regulation for miRNA).
        pos_mask = np.isfinite(df["BTES"]) & (df["BTES"] > 0.0)
        n_pos = int(np.count_nonzero(pos_mask))
        self._log(
            f"  [1/4] OT & BTES ({len(df):,} pairs) ... {n_pos:,} BTES>0 [{time.perf_counter() - t_ot:.1f}s]"
        )
        t_sup = time.perf_counter()
        support_frames: List[pd.DataFrame] = []
        if np.any(pos_mask):
            pos_df = df.loc[pos_mask]
            groups = (
                [("positive", pos_df.loc[pos_df["regulation"] == "positive"]), ("negative", pos_df.loc[pos_df["regulation"] == "negative"])]
                if self.modality == "mirna"
                else [("", pos_df)]
            )
            for reg, grp_df in groups:
                if grp_df.empty:
                    continue
                pair_list = list(grp_df[["sender_feature", "receiver_feature"]].itertuples(index=False, name=None))
                sup = direct_edge_support_test(
                    self.prepared.sender_matrix,
                    self.prepared.receiver_matrix,
                    self.prepared.sender_features,
                    self.prepared.receiver_features,
                    pair_list,
                    labels=self.labels,
                    graph=self.graph,
                    sender_cluster=s_clu,
                    receiver_cluster=r_clu,
                    distance_bins=self.support_distance_bins,
                    n_permutations=self.support_permutations,
                    seed=self.support_seed,
                    n_jobs=self.n_jobs,
                )
                sup["regulation"] = reg
                support_frames.append(sup)

        if support_frames:
            sup_all = pd.concat(support_frames, ignore_index=True)
            df = df.merge(sup_all, on=["sender_feature", "receiver_feature", "regulation"], how="left", sort=False)
        else:
            for col in (
                "support_status", "support_total", "support_null_mean", "support_null_sd",
                "support_delta", "support_fold_enrichment", "support_z",
                "support_p_analytic", "support_p_mc", "support_p_bh",
            ):
                df[col] = np.nan

        decision_col = "support_p_bh" if self.support_adjustment == "bh" else "support_p_mc"
        df["support_p_decision"] = df[decision_col]

        # Dual-end OT-Neff and unified gate for all BTES > 0 pairs.
        n_s, n_r = int(s_idx.size), int(r_idx.size)
        s_neff_col = np.full(len(df), np.nan, dtype=float)
        r_neff_col = np.full(len(df), np.nan, dtype=float)
        s_thr_col = np.full(len(df), max(self.min_neff, self.min_neff_fraction * n_s), dtype=float)
        r_thr_col = np.full(len(df), max(self.min_neff, self.min_neff_fraction * n_r), dtype=float)
        passed_sup = np.full(len(df), False, dtype=bool)
        passed_neff = np.full(len(df), False, dtype=bool)
        passed_gate = np.full(len(df), False, dtype=bool)

        for idx, row in enumerate(df.itertuples(index=False)):
            key = (str(row.sender_feature), str(row.receiver_feature))
            mat = btes_pos_transport.get(key)
            if mat is None:
                continue
            gate = evaluate_gate(
                float(row.BTES),
                float(row.support_p_decision) if pd.notna(row.support_p_decision) else float("nan"),
                mat,
                n_s,
                n_r,
                p_cutoff=self.p_cutoff,
                min_neff=self.min_neff,
                min_neff_fraction=self.min_neff_fraction,
            )
            s_neff_col[idx] = gate["sender_neff"]
            r_neff_col[idx] = gate["receiver_neff"]
            passed_sup[idx] = gate["passed_support"]
            passed_neff[idx] = gate["passed_neff"]
            passed_gate[idx] = gate["passed_gate"]

        df["sender_neff"] = s_neff_col
        df["receiver_neff"] = r_neff_col
        df["sender_neff_threshold"] = s_thr_col
        df["receiver_neff_threshold"] = r_thr_col
        df["passed_support"] = passed_sup
        df["passed_neff"] = passed_neff
        df["passed_gate"] = passed_gate
        n_sup = int(np.count_nonzero(passed_sup))
        n_gate = int(np.count_nonzero(passed_gate))
        self._log(
            f"  [2/4] Support ({self.support_adjustment}, {self.support_permutations} perms) & [3/4] dual-end OT-Neff "
            f"... {n_sup:,} support-pass, {n_gate:,} passed gate [{time.perf_counter() - t_sup:.1f}s]"
        )

        # Shared B2 local hotspot test for all gate-passing pairs.
        local_p = np.full(len(df), np.nan, dtype=float)
        local_stat = np.full(len(df), np.nan, dtype=float)
        local_sig = np.array([False] * len(df), dtype=bool)
        local_ncomp = np.zeros(len(df), dtype=np.int64)
        local_status = np.array(["not_tested"] * len(df), dtype=object)
        b2_results: Dict[Tuple[str, str], Dict[str, Any]] = {}

        if self.run_b2 and n_gate > 0:
            t_b2 = time.perf_counter()
            b2_geom = prepare_b2_geometry(
                self.coords,
                self.graph,
                s_idx,
                r_idx,
                dis_thr=self.dis_thr,
                n_distance_bins=self.b2_distance_bins,
                precomputed_distances=M_sp_raw,
                n_jobs=self.n_jobs,
            )
            gate_indices = np.flatnonzero(passed_gate)
            milestones = (
                {max(1, int(round(n_gate * f))) for f in (0.25, 0.5, 0.75)}
                if n_gate >= 12
                else set()
            )
            for done_i, idx in enumerate(gate_indices, start=1):
                sf = str(df.at[idx, "sender_feature"])
                rf = str(df.at[idx, "receiver_feature"])
                mat = btes_pos_transport[(sf, rf)]
                b2 = test_b2(
                    mat,
                    b2_geom,
                    n_null=self.b2_n_null,
                    seed=self.b2_seed,
                    p_cutoff=self.p_cutoff,
                    n_jobs=self.n_jobs,
                )
                local_p[idx] = b2["global_pvalue"]
                local_stat[idx] = b2["observed_max_statistic"]
                local_sig[idx] = bool(b2["significant"])
                local_ncomp[idx] = int(b2["n_components"])
                local_status[idx] = "tested"
                b2_results[(sf, rf)] = b2
                if done_i in milestones and done_i < n_gate:
                    self._log(f"  [4/4] B2 scan progress: {done_i}/{n_gate} pairs [{time.perf_counter() - t_b2:.1f}s]")
            n_loc = int(np.count_nonzero(local_sig))
            n_comp = int(local_ncomp.sum())
            self._log(
                f"  [4/4] B2 local scan ({n_gate:,} pairs, {self.b2_n_null} nulls) "
                f"... {n_loc:,} local-significant ({n_comp:,} components) [{time.perf_counter() - t_b2:.1f}s]"
            )
        elif not self.run_b2:
            self._log("  [4/4] B2 local scan skipped (run_b2=False)")
        else:
            self._log("  [4/4] B2 local scan skipped (0 pairs passed gate)")

        df["local_pvalue"] = local_p
        df["observed_max_statistic"] = local_stat
        df["local_significant"] = local_sig
        df["n_local_components"] = local_ncomp
        df["local_status"] = local_status

        return DirectionResult(
            sender_cluster=s_clu,
            receiver_cluster=r_clu,
            modality=self.modality,
            sender_obs_indices=s_idx,
            receiver_obs_indices=r_idx,
            summary=df,
            transport_matrices=btes_pos_transport,
            b2_results=b2_results,
        )

    def run(
        self,
        directions: Optional[Sequence[Tuple[str, str]]] = None,
        *,
        output_dir: Optional[str | Path] = None,
    ) -> RunResult:
        """Run unified EdgeTalk across one or more (sender_cluster, receiver_cluster) directions."""
        t_all = time.perf_counter()
        dir_list = list(directions) if directions is not None else self._default_directions()
        n_dirs = len(dir_list)
        results: Dict[Tuple[str, str], DirectionResult] = {}
        for di, (s_clu, r_clu) in enumerate(dir_list, start=1):
            results[(str(s_clu), str(r_clu))] = self.run_direction(s_clu, r_clu, _dir_label=f"{di}/{n_dirs}")

        run_res = RunResult(
            modality=self.modality,
            cluster_key=self.cluster_key,
            spatial_key=self.spatial_key,
            parameters={
                "species": self.species,
                "spatial_unit": self.spatial_unit,
                "um_per_pixel": self.um_per_pixel,
                "spatial_coordinates": self.coord_info.to_dict(),
                "gene_source": self.prepared.metadata.get("gene_source", "var_names"),
                "excluded_missing_label_cells": self.n_missing_labels,
                "dis_thr": self.dis_thr,
                "eps_p": self.eps_p,
                "penalty_coef": self.penalty_coef,
                "ot_tolerance": self.ot_tolerance,
                "max_iter": self.max_iter,
                "support_adjustment": self.support_adjustment,
                "support_permutations": self.support_permutations,
                "support_distance_bins": self.support_distance_bins,
                "support_seed": self.support_seed,
                "p_cutoff": self.p_cutoff,
                "min_neff": self.min_neff,
                "min_neff_fraction": self.min_neff_fraction,
                "run_b2": self.run_b2,
                "b2_n_null": self.b2_n_null,
                "b2_seed": self.b2_seed,
                "b2_distance_bins": self.b2_distance_bins,
                "graph_k": self.graph.k,
                "graph_max_edge_length": self.graph.max_edge_length,
            },
            directions=results,
        )
        if output_dir is not None:
            saved = run_res.save(output_dir)
            self._log(f"[EdgeTalk] Saved results to {saved}")
        self._log(
            f"[EdgeTalk] Finished {n_dirs} direction(s): {len(run_res.summary):,} pairs tested, "
            f"{len(run_res.significant):,} passed gate, {len(run_res.local_significant):,} B2 local-significant "
            f"[total {time.perf_counter() - t_all:.1f}s]"
        )
        return run_res


__all__ = [
    "DirectionResult",
    "RunResult",
    "EdgeTalk",
]
