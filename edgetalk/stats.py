"""Statistical inference: distance-stratified support test, dual-end Neff, and B2 hotspots."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import math
from multiprocessing import get_context
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

from .spatial import ProductGraphGeometry, SpatialGraph, cg_solve, cg_solve_batch


def bh_fdr(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, preserving NaN entries."""
    p = np.asarray(pvalues, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    restored = np.empty_like(adj)
    restored[order] = np.minimum(adj, 1.0)
    q[valid] = restored
    return q


def _distance_bins(distance: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray]:
    cutpoints = np.unique(np.quantile(distance, np.linspace(0.0, 1.0, int(n_bins) + 1)))
    if len(cutpoints) < 2:
        return np.zeros(len(distance), dtype=np.int16), np.asarray([distance.min(), distance.max()])
    labels = np.searchsorted(cutpoints[1:-1], distance, side="right").astype(np.int16)
    return labels, cutpoints


def _stratified_moments(
    values: np.ndarray,
    bin_labels: np.ndarray,
    n_global: np.ndarray,
    n_observed: np.ndarray,
) -> Tuple[float, float]:
    sums = np.bincount(bin_labels, weights=values, minlength=len(n_global))
    sums_sq = np.bincount(bin_labels, weights=values * values, minlength=len(n_global))
    means = sums / np.maximum(n_global, 1)
    sample_var = np.maximum(
        (sums_sq - sums * sums / np.maximum(n_global, 1)) / np.maximum(n_global - 1, 1),
        0.0,
    )
    expected = float(np.dot(n_observed, means))
    variance = float(np.sum(n_observed * (1.0 - n_observed / np.maximum(n_global, 1)) * sample_var))
    return expected, max(variance, 0.0)


def _stratified_support_mc_exceedances(
    bin_labels: np.ndarray,
    n_observed: np.ndarray,
    V_global_csr: csr_matrix,
    obs_vec: np.ndarray,
    *,
    n_permutations: int,
    seed: int,
    n_jobs: int = 1,
) -> np.ndarray:
    """Exact chunked sparse stratified without-replacement Monte Carlo exceedance counts.

    Streams permutations in bounded-memory chunks (`M_chunk @ V_bin_csr`) so even
    100,000+ permutations on 400k-cell slices stay within ~100–200 MB RAM while
    remaining 100% deterministic across `n_jobs` via `SeedSequence.spawn`.
    """
    n_valid = int(obs_vec.size)
    if n_valid == 0 or int(n_permutations) <= 0:
        return np.zeros(n_valid, dtype=np.int64)

    const_sum = np.zeros(n_valid, dtype=np.float64)
    active_bins: List[Tuple[csr_matrix, int, int, bool, Optional[np.ndarray]]] = []
    for bin_id, n_sample in enumerate(n_observed.astype(int)):
        if n_sample <= 0:
            continue
        candidates = np.flatnonzero(bin_labels == bin_id)
        n_bin = int(candidates.size)
        if n_bin == 0:
            continue
        V_b = V_global_csr[candidates]
        if n_sample >= n_bin:
            const_sum += np.asarray(V_b.sum(axis=0), dtype=np.float64).ravel()
        elif n_sample > n_bin // 2:
            bin_sum = np.asarray(V_b.sum(axis=0), dtype=np.float64).ravel()
            active_bins.append((V_b, n_bin, n_bin - n_sample, True, bin_sum))
        else:
            active_bins.append((V_b, n_bin, n_sample, False, None))

    if not active_bins:
        return np.full(n_valid, int(n_permutations), dtype=np.int64)

    max_keff = max(keff for _, _, keff, _, _ in active_bins)
    chunk_size = max(1, min(250, 2_000_000 // max(max_keff, 1)))
    chunk_sizes: List[int] = []
    rem = int(n_permutations)
    while rem > 0:
        b = min(chunk_size, rem)
        chunk_sizes.append(b)
        rem -= b

    child_seeds = np.random.SeedSequence(int(seed)).spawn(len(chunk_sizes))

    def _eval_chunk(task: Tuple[np.random.SeedSequence, int]) -> np.ndarray:
        c_seed, B = task
        rng = np.random.default_rng(c_seed)
        totals = np.broadcast_to(const_sum, (B, n_valid)).copy()
        for V_b, n_bin, k_eff, is_comp, bin_sum in active_bins:
            cols = np.empty(B * k_eff, dtype=np.int32)
            for row_i in range(B):
                cols[row_i * k_eff : (row_i + 1) * k_eff] = rng.choice(
                    n_bin, k_eff, replace=False, shuffle=False
                )
            indptr = np.arange(0, (B + 1) * k_eff, k_eff, dtype=np.int32)
            data = np.ones(B * k_eff, dtype=np.float64)
            M = csr_matrix((data, cols, indptr), shape=(B, n_bin), copy=False)
            prod = (M @ V_b).toarray()
            if is_comp and bin_sum is not None:
                totals += bin_sum[None, :] - prod
            else:
                totals += prod
        return np.count_nonzero(totals >= obs_vec[None, :], axis=0).astype(np.int64)

    tasks = list(zip(child_seeds, chunk_sizes))
    if int(n_jobs) <= 1 or len(tasks) == 1:
        counts = sum((_eval_chunk(t) for t in tasks), np.zeros(n_valid, dtype=np.int64))
    else:
        with ThreadPoolExecutor(max_workers=min(int(n_jobs), len(tasks))) as pool:
            counts = np.sum(list(pool.map(_eval_chunk, tasks)), axis=0, dtype=np.int64)
    return counts


def direct_edge_support_test(
    sender_matrix: np.ndarray,
    receiver_matrix: np.ndarray,
    sender_features: Sequence[str],
    receiver_features: Sequence[str],
    pairs: Sequence[Tuple[str, str]],
    *,
    labels: Sequence[str],
    graph: SpatialGraph,
    sender_cluster: str,
    receiver_cluster: str,
    distance_bins: int = 20,
    n_permutations: int = 100_000,
    seed: int = 123,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Distance-stratified direct-edge Monte Carlo support test outputting both raw and BH p-values."""
    cols = [
        "sender_feature", "receiver_feature", "support_status", "support_total",
        "support_null_mean", "support_null_sd", "support_delta",
        "support_fold_enrichment", "support_z", "support_p_analytic",
        "support_p_mc", "support_p_bh",
    ]
    unique_pairs = list(dict.fromkeys((str(s), str(r)) for s, r in pairs))
    if not unique_pairs:
        return pd.DataFrame(columns=cols)

    lab = np.asarray(labels, dtype=str)
    src = graph.edge_source
    dst = graph.edge_target
    dist = graph.edge_distance
    obs_idx = np.flatnonzero((lab[src] == str(sender_cluster)) & (lab[dst] == str(receiver_cluster)))

    if obs_idx.size == 0 or src.size == 0:
        rows = [
            {
                "sender_feature": s, "receiver_feature": r,
                "support_status": "not_testable_no_direct_edges",
                "support_total": np.nan, "support_null_mean": np.nan, "support_null_sd": np.nan,
                "support_delta": np.nan, "support_fold_enrichment": np.nan, "support_z": np.nan,
                "support_p_analytic": np.nan, "support_p_mc": np.nan, "support_p_bh": np.nan,
            }
            for s, r in unique_pairs
        ]
        return pd.DataFrame(rows, columns=cols)

    s_idx = {str(f): i for i, f in enumerate(sender_features)}
    r_idx = {str(f): i for i, f in enumerate(receiver_features)}
    bin_labels, _ = _distance_bins(dist, int(distance_bins))
    n_bins = int(bin_labels.max()) + 1
    n_global = np.bincount(bin_labels, minlength=n_bins).astype(float)
    n_obs = np.bincount(bin_labels[obs_idx], minlength=n_bins).astype(float)

    s_mat = sender_matrix.tocsc() if sparse.issparse(sender_matrix) else np.asarray(sender_matrix, dtype=float)
    r_mat = receiver_matrix.tocsc() if sparse.issparse(receiver_matrix) else np.asarray(receiver_matrix, dtype=float)
    s_cache: Dict[str, np.ndarray] = {}
    r_cache: Dict[str, np.ndarray] = {}
    for s_f, r_f in unique_pairs:
        if s_f in s_idx and s_f not in s_cache:
            col = s_mat[:, s_idx[s_f]]
            s_cache[s_f] = col.toarray().ravel().astype(float) if sparse.issparse(col) else np.asarray(col, dtype=float).ravel()
        if r_f in r_idx and r_f not in r_cache:
            col = r_mat[:, r_idx[r_f]]
            r_cache[r_f] = col.toarray().ravel().astype(float) if sparse.issparse(col) else np.asarray(col, dtype=float).ravel()

    n_edges = int(src.size)
    rows: List[Dict[str, Any]] = []
    valid_row_positions: List[int] = []
    obs_list: List[float] = []
    csc_data: List[np.ndarray] = []
    csc_indices: List[np.ndarray] = []
    csc_indptr: List[int] = [0]
    do_mc = int(n_permutations) > 0

    for row_pos, (s_f, r_f) in enumerate(unique_pairs):
        if s_f not in s_cache or r_f not in r_cache:
            rows.append({
                "sender_feature": s_f, "receiver_feature": r_f,
                "support_status": "missing_feature",
                "support_total": np.nan, "support_null_mean": np.nan, "support_null_sd": np.nan,
                "support_delta": np.nan, "support_fold_enrichment": np.nan, "support_z": np.nan,
                "support_p_analytic": np.nan, "support_p_mc": np.nan,
            })
            continue

        vals = s_cache[s_f][src] * r_cache[r_f][dst]
        obs = float(vals[obs_idx].sum())
        exp, var = _stratified_moments(vals, bin_labels, n_global, n_obs)
        sd = math.sqrt(var)
        z = (obs - exp) / sd if sd > 0 else np.nan
        p_an = float(norm.sf(z)) if np.isfinite(z) else (0.0 if obs > exp else 1.0)
        rows.append({
            "sender_feature": s_f,
            "receiver_feature": r_f,
            "support_status": "ok",
            "support_total": obs,
            "support_null_mean": exp,
            "support_null_sd": sd,
            "support_delta": obs - exp,
            "support_fold_enrichment": obs / exp if exp > 0 else np.nan,
            "support_z": z,
            "support_p_analytic": p_an,
            "support_p_mc": np.nan,
        })
        if do_mc:
            valid_row_positions.append(row_pos)
            obs_list.append(obs)
            nz = np.flatnonzero(vals != 0.0).astype(np.int32)
            csc_indices.append(nz)
            csc_data.append(vals[nz].astype(np.float64, copy=False))
            csc_indptr.append(csc_indptr[-1] + int(nz.size))

    if do_mc and valid_row_positions:
        all_data = np.concatenate(csc_data) if csc_data else np.empty(0, dtype=np.float64)
        all_indices = np.concatenate(csc_indices) if csc_indices else np.empty(0, dtype=np.int32)
        V_global_csr = sparse.csc_matrix(
            (all_data, all_indices, np.asarray(csc_indptr, dtype=np.int64)),
            shape=(n_edges, len(valid_row_positions)),
        ).tocsr()
        exceed = _stratified_support_mc_exceedances(
            bin_labels,
            n_obs,
            V_global_csr,
            np.asarray(obs_list, dtype=np.float64),
            n_permutations=int(n_permutations),
            seed=int(seed),
            n_jobs=int(n_jobs),
        )
        denom = float(int(n_permutations) + 1)
        for pos, cnt in zip(valid_row_positions, exceed.tolist()):
            rows[pos]["support_p_mc"] = (1.0 + float(cnt)) / denom

    df = pd.DataFrame(rows)
    base_p = df["support_p_mc"] if do_mc else df["support_p_analytic"]
    df["support_p_bh"] = bh_fdr(base_p)
    return df.loc[:, cols]


def effective_count(weights: np.ndarray) -> float:
    """Kish effective sample size (sum w)^2 / sum(w^2) of nonnegative marginal weights."""
    v = np.asarray(weights, dtype=float).ravel()
    sq = float(v @ v)
    return float(v.sum()) ** 2 / sq if sq > 0.0 else 0.0


def evaluate_gate(
    btes: float,
    support_p: float,
    transport: csr_matrix,
    n_sender: int,
    n_receiver: int,
    *,
    p_cutoff: float = 0.05,
    min_neff: float = 10.0,
    min_neff_fraction: float = 0.001,
) -> Dict[str, Any]:
    """Evaluate dual-end OT-Neff and the unified global significance gate."""
    mat = csr_matrix(transport)
    if mat.shape != (n_sender, n_receiver):
        raise ValueError("Transport matrix shape does not match (n_sender, n_receiver).")
    s_neff = effective_count(np.asarray(mat.sum(axis=1)).ravel())
    r_neff = effective_count(np.asarray(mat.sum(axis=0)).ravel())
    s_thr = max(float(min_neff), float(min_neff_fraction) * n_sender)
    r_thr = max(float(min_neff), float(min_neff_fraction) * n_receiver)
    passed_support = bool(np.isfinite(support_p) and support_p < float(p_cutoff))
    passed_neff = bool(s_neff > s_thr and r_neff > r_thr)
    passed = bool(np.isfinite(btes) and btes > 0.0 and passed_support and passed_neff)
    return {
        "sender_neff": s_neff,
        "receiver_neff": r_neff,
        "sender_neff_threshold": s_thr,
        "receiver_neff_threshold": r_thr,
        "passed_support": passed_support,
        "passed_neff": passed_neff,
        "passed_gate": passed,
    }


def _score_smoothed_b2(
    smoothed: np.ndarray,
    smoothed_expected: np.ndarray,
    inv_opportunity: np.ndarray,
    inv_total_mass: float,
    adjacency: csr_matrix,
    *,
    intensity_quantile: float = 0.80,
    return_components: bool = True,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Threshold smoothed 4D field and extract positive-residual hotspot components."""
    residual = smoothed - smoothed_expected
    intensity = smoothed * inv_opportunity
    thr = float(np.quantile(intensity, intensity_quantile))
    active_ids = np.flatnonzero((intensity >= thr) & (residual > 0.0))
    if active_ids.size == 0:
        return 0.0, []

    n_comp, comp_lab = connected_components(
        adjacency[active_ids][:, active_ids], directed=False, return_labels=True
    )
    scores = np.bincount(comp_lab, weights=residual[active_ids] * inv_total_mass, minlength=n_comp)
    max_val = float(scores.max())
    if not return_components:
        return max_val, []
    order = np.argsort(-scores, kind="stable")
    comps = [
        {"node_ids": active_ids[comp_lab == cid], "statistic": float(scores[cid])}
        for cid in order
    ]
    return max_val, comps


def _scan_b2_components(
    node_mass: np.ndarray,
    smoothed_expected: np.ndarray,
    total_mass: float,
    geometry: ProductGraphGeometry,
    *,
    intensity_quantile: float = 0.80,
    return_components: bool = True,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Smooth node mass on 4D product graph and extract positive-residual hotspot components."""
    if total_mass <= 0.0 or geometry.n_nodes == 0:
        return 0.0, []
    if geometry.dense_inverse is not None:
        smoothed = geometry.dense_inverse @ np.asarray(node_mass, dtype=np.float64)
    else:
        smoothed = cg_solve(geometry.smoothing_operator, node_mass)
    inv_opp = 1.0 / np.maximum(geometry.smoothed_opportunity, 1e-14)
    return _score_smoothed_b2(
        smoothed,
        smoothed_expected,
        inv_opp,
        1.0 / float(total_mass),
        geometry.adjacency,
        intensity_quantile=intensity_quantile,
        return_components=return_components,
    )


def _prepare_b2_bin_specs(
    geometry: ProductGraphGeometry,
    edge_weights: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Pre-group per-bin sampling plans into sparse-choice and dense-contiguous-reduceat branches."""
    sparse_bins: List[Tuple[np.ndarray, np.ndarray]] = []
    dense_bins: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    has_indptr = geometry.bin_indptr is not None and len(geometry.bin_indptr) == geometry.n_bins + 1

    for b in range(geometry.n_bins):
        if has_indptr:
            s0 = int(geometry.bin_indptr[b])
            s1 = int(geometry.bin_indptr[b + 1])
            n_bin = s1 - s0
            if n_bin == 0:
                continue
            w_in_bin = edge_weights[s0:s1]
            nz = w_in_bin > 0.0
            k = int(np.count_nonzero(nz))
            if k == 0:
                continue
            npool = geometry.edge_to_node[s0:s1]
            if k > int(0.35 * n_bin):
                change = np.empty(n_bin, dtype=bool)
                change[0] = True
                change[1:] = npool[1:] != npool[:-1]
                starts = np.flatnonzero(change)
                uniq_nodes = npool[starts]
                dense_bins.append((uniq_nodes, starts, w_in_bin.copy()))
            else:
                sparse_bins.append((npool, w_in_bin[nz].copy()))
        else:
            pos_in_bin = np.flatnonzero(geometry.edge_bins == b)
            n_bin = int(pos_in_bin.size)
            if n_bin == 0:
                continue
            w_in_bin = edge_weights[pos_in_bin]
            nz = w_in_bin > 0.0
            k = int(np.count_nonzero(nz))
            if k == 0:
                continue
            npool = geometry.edge_to_node[pos_in_bin]
            if k > int(0.35 * n_bin):
                order = np.argsort(npool, kind="quicksort")
                npool_s = npool[order]
                change = np.empty(n_bin, dtype=bool)
                change[0] = True
                change[1:] = npool_s[1:] != npool_s[:-1]
                starts = np.flatnonzero(change)
                uniq_nodes = npool_s[starts]
                dense_bins.append((uniq_nodes, starts, w_in_bin[order].copy()))
            else:
                sparse_bins.append((npool, w_in_bin[nz].copy()))
    return sparse_bins, dense_bins


_B2_BATCH_CTX: Dict[str, Any] = {}


def _b2_batch_worker(batch_seeds: List[int]) -> np.ndarray:
    """Evaluate one batch of B2 null permutations using adaptive sampling + batched CG."""
    ctx = _B2_BATCH_CTX
    n_nodes = ctx["n_nodes"]
    dense_bins = ctx["dense_bins"]
    sparse_bins = ctx["sparse_bins"]
    b_len = len(batch_seeds)
    rhs_batch = np.zeros((n_nodes, b_len), dtype=np.float64)
    for col_i, s_int in enumerate(batch_seeds):
        rng = np.random.default_rng(s_int)
        col = np.zeros(n_nodes, dtype=np.float64)
        if dense_bins:
            for uniq_nodes, starts, w_full in dense_bins:
                w_perm = rng.permutation(w_full)
                col[uniq_nodes] += np.add.reduceat(w_perm, starts)
        if sparse_bins:
            sel_nodes: List[np.ndarray] = []
            sel_weights: List[np.ndarray] = []
            for npool, w_pos in sparse_bins:
                idx = rng.choice(npool.size, size=w_pos.size, replace=False)
                sel_nodes.append(npool[idx])
                sel_weights.append(w_pos)
            all_nodes = sel_nodes[0] if len(sel_nodes) == 1 else np.concatenate(sel_nodes)
            all_w = sel_weights[0] if len(sel_weights) == 1 else np.concatenate(sel_weights)
            if dense_bins:
                col += np.bincount(all_nodes, weights=all_w, minlength=n_nodes)
            else:
                col = np.bincount(all_nodes, weights=all_w, minlength=n_nodes)
        rhs_batch[:, col_i] = col

    geom = ctx["geometry"]
    smoothed_batch = cg_solve_batch(
        geom.smoothing_operator,
        rhs_batch,
        operator_f32=geom.smoothing_operator_f32,
        dense_inverse=geom.dense_inverse,
    )
    del rhs_batch
    smoothed_expected = ctx["smoothed_expected"]
    inv_opp = ctx["inv_opp"]
    inv_total_mass = ctx["inv_total_mass"]
    intensity_quantile = ctx["intensity_quantile"]
    adjacency = geom.adjacency
    out = np.empty(b_len, dtype=np.float64)
    for col_i in range(b_len):
        stat, _ = _score_smoothed_b2(
            smoothed_batch[:, col_i],
            smoothed_expected,
            inv_opp,
            inv_total_mass,
            adjacency,
            intensity_quantile=intensity_quantile,
            return_components=False,
        )
        out[col_i] = stat
    return out


def test_b2(
    transport: csr_matrix,
    geometry: ProductGraphGeometry,
    *,
    n_null: int = 999,
    seed: int = 123,
    p_cutoff: float = 0.05,
    min_sender_cells: int = 3,
    min_receiver_cells: int = 3,
    intensity_quantile: float = 0.80,
    n_jobs: int = 1,
) -> Dict[str, Any]:
    """Run shared B2 local spatial hotspot test on one transport matrix."""
    if geometry.n_nodes == 0 or geometry.edge_rows.size == 0:
        return {"global_pvalue": float("nan"), "observed_max_statistic": 0.0, "significant": False, "n_components": 0, "components": []}

    mat = csr_matrix(transport)
    edge_weights = np.asarray(mat[geometry.edge_rows, geometry.edge_cols]).ravel().astype(np.float64)
    total_mass = float(edge_weights.sum())
    if total_mass <= 0.0:
        return {"global_pvalue": float("nan"), "observed_max_statistic": 0.0, "significant": False, "n_components": 0, "components": []}

    bin_count = np.bincount(geometry.edge_bins, minlength=geometry.n_bins)
    bin_mass = np.bincount(geometry.edge_bins, weights=edge_weights, minlength=geometry.n_bins)
    bin_mean = bin_mass / np.maximum(bin_count, 1)
    expected_node = np.bincount(
        geometry.edge_to_node, weights=bin_mean[geometry.edge_bins], minlength=geometry.n_nodes
    )
    obs_node_mass = np.bincount(geometry.edge_to_node, weights=edge_weights, minlength=geometry.n_nodes)
    # Solve expected + observed simultaneously.
    init_sol = cg_solve_batch(
        geometry.smoothing_operator,
        np.column_stack((expected_node, obs_node_mass)),
        operator_f32=geometry.smoothing_operator_f32,
        dense_inverse=geometry.dense_inverse,
    )
    smoothed_expected = init_sol[:, 0]
    inv_opp = 1.0 / np.maximum(geometry.smoothed_opportunity, 1e-14)
    inv_total_mass = 1.0 / total_mass
    obs_max, raw_comps = _score_smoothed_b2(
        init_sol[:, 1],
        smoothed_expected,
        inv_opp,
        inv_total_mass,
        geometry.adjacency,
        intensity_quantile=intensity_quantile,
        return_components=True,
    )

    sparse_bins, dense_bins = _prepare_b2_bin_specs(geometry, edge_weights)
    n_null_int = int(n_null)
    child_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(int(seed)).spawn(n_null_int)]

    # Deterministic batch size depending only on n_nodes (guarantees identical results across n_jobs).
    n_nodes = int(geometry.n_nodes)
    if geometry.dense_inverse is not None:
        batch_size = min(max(n_null_int, 1), 256)
    else:
        batch_size = max(16, min(64, int(16_000_000 // max(n_nodes, 1))))
    seed_batches = [child_seeds[i : i + batch_size] for i in range(0, n_null_int, batch_size)]

    _B2_BATCH_CTX.clear()
    _B2_BATCH_CTX.update({
        "n_nodes": n_nodes,
        "sparse_bins": sparse_bins,
        "dense_bins": dense_bins,
        "geometry": geometry,
        "smoothed_expected": smoothed_expected,
        "inv_opp": inv_opp,
        "inv_total_mass": inv_total_mass,
        "intensity_quantile": intensity_quantile,
    })

    if not seed_batches:
        null_stats = np.empty(0, dtype=np.float64)
    elif int(n_jobs) <= 1 or len(seed_batches) == 1:
        null_stats = np.concatenate([_b2_batch_worker(sb) for sb in seed_batches])
    else:
        # Coarse-batch fork pool eliminates both GIL contention (sampling / CSR slicing / quantile)
        # and the 999-message per-null IPC overhead, while sharing read-only geometry via OS COW.
        n_workers = min(int(n_jobs), len(seed_batches))
        try:
            mp_ctx = get_context("fork")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
                null_stats = np.concatenate(list(pool.map(_b2_batch_worker, seed_batches)))
        except (ValueError, RuntimeError):
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                null_stats = np.concatenate(list(pool.map(_b2_batch_worker, seed_batches)))
    _B2_BATCH_CTX.clear()

    global_p = float((1 + np.count_nonzero(null_stats >= obs_max)) / (n_null_int + 1))

    # Filter significant local hotspot components (preserving original 1-based scan_rank).
    sig_components: List[Dict[str, Any]] = []
    for scan_rank, comp in enumerate(raw_comps, start=1):
        p_comp = float((1 + np.count_nonzero(null_stats >= comp["statistic"])) / (n_null_int + 1))
        if p_comp > float(p_cutoff):
            continue
        node_set = np.zeros(geometry.n_nodes, dtype=bool)
        node_set[comp["node_ids"]] = True
        edge_mask = node_set[geometry.edge_to_node] & (edge_weights > 0.0)
        if not np.any(edge_mask):
            continue
        s_local = np.unique(geometry.edge_rows[edge_mask])
        r_local = np.unique(geometry.edge_cols[edge_mask])
        if s_local.size < int(min_sender_cells) or r_local.size < int(min_receiver_cells):
            continue
        s_obs = geometry.sender_indices[s_local]
        r_obs = geometry.receiver_indices[r_local]
        sig_components.append({
            "scan_rank": scan_rank,
            "statistic": float(comp["statistic"]),
            "pvalue": p_comp,
            "n_nodes": int(comp["node_ids"].size),
            "n_sender": int(s_obs.size),
            "n_receiver": int(r_obs.size),
            "total_mass": float(edge_weights[edge_mask].sum()),
            "mass_fraction": float(edge_weights[edge_mask].sum() / total_mass),
            "node_ids": comp["node_ids"].astype(np.int64),
            "sender_local_indices": s_local.astype(np.int64),
            "receiver_local_indices": r_local.astype(np.int64),
            "sender_obs_indices": s_obs.astype(np.int64),
            "receiver_obs_indices": r_obs.astype(np.int64),
            "edge_sender_local": geometry.edge_rows[edge_mask].astype(np.int64),
            "edge_receiver_local": geometry.edge_cols[edge_mask].astype(np.int64),
            "edge_weights": edge_weights[edge_mask].astype(float),
        })

    return {
        "global_pvalue": global_p,
        "observed_max_statistic": float(obs_max),
        "significant": bool(len(sig_components) > 0),
        "n_components": len(sig_components),
        "components": sig_components,
    }


__all__ = [
    "bh_fdr",
    "direct_edge_support_test",
    "effective_count",
    "evaluate_gate",
    "test_b2",
]
