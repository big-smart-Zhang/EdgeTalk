"""Spatial graph, shortest-path OT cost, B2 product geometry, and region interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from contourpy import contour_generator
from scipy import sparse
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SpatialGraph:
    """Global kNN spatial graph and direct-edge support plan."""

    adjacency: csr_matrix  # directed kNN edge lengths
    undirected: csr_matrix  # symmetrized maximum(G, G.T)
    edge_source: np.ndarray  # int64 direct-edge sources
    edge_target: np.ndarray  # int64 direct-edge targets
    edge_distance: np.ndarray  # float64 direct-edge lengths
    k: int
    max_edge_length: Optional[float]


@dataclass(frozen=True)
class ProductGraphGeometry:
    """Precomputed B2 product-space patch graph for one cluster direction."""

    sender_indices: np.ndarray
    receiver_indices: np.ndarray
    sender_coords: np.ndarray
    receiver_coords: np.ndarray
    edge_rows: np.ndarray
    edge_cols: np.ndarray
    edge_distances: np.ndarray
    edge_bins: np.ndarray
    n_bins: int
    patch_scale: float
    origin: np.ndarray
    node_keys: np.ndarray  # (n_nodes, 4) int64
    edge_to_node: np.ndarray
    n_nodes: int
    node_opportunity: np.ndarray
    adjacency: csr_matrix
    smoothing_operator: csr_matrix  # I + 10 * L_norm
    smoothed_opportunity: np.ndarray
    accessible_cutoff: float


@dataclass(frozen=True)
class InterfaceGeometry:
    """Two-region density-equality interface contours and grid metadata."""

    sender_label: str
    receiver_label: str
    contours: List[np.ndarray]  # list of (K, 2) polyline arrays in coordinate units
    x_grid: np.ndarray
    y_grid: np.ndarray
    sender_density: np.ndarray
    receiver_density: np.ndarray
    density_diff: np.ndarray
    sigma: float


def cg_solve(operator: csr_matrix, rhs: np.ndarray, *, tol: float = 2e-6, maxiter: int = 100) -> np.ndarray:
    """Solve SPD linear system via SciPy CG across SciPy <=1.11 (tol) and >=1.12 (rtol)."""
    from scipy.sparse.linalg import cg

    b = np.asarray(rhs, dtype=np.float64)
    try:
        sol, info = cg(operator, b, rtol=tol, atol=0.0, maxiter=maxiter)
    except TypeError:
        sol, info = cg(operator, b, tol=tol, atol=0.0, maxiter=maxiter)
    if info:
        raise RuntimeError(f"B2 CG solver failed to converge: info={info}")
    return np.asarray(sol, dtype=np.float64)


def resolve_spatial_coordinates(
    adata: Any,
    spatial_key: str = "spatial_um",
) -> Tuple[np.ndarray, str]:
    """Return 2D finite spatial coordinates from adata.obsm."""
    candidates = [spatial_key, "spatial_um", "spatial"]
    for key in candidates:
        if key in adata.obsm:
            coords = np.asarray(adata.obsm[key], dtype=float)
            if coords.ndim != 2 or coords.shape[0] != adata.n_obs or coords.shape[1] < 2:
                raise ValueError(f"obsm[{key!r}] must have shape (n_obs, >=2).")
            coords = coords[:, :2]
            if not np.isfinite(coords).all():
                raise ValueError(f"obsm[{key!r}] contains non-finite values.")
            return coords, key
    raise KeyError(f"Spatial coordinates not found in adata.obsm (tried {candidates}).")


def build_spatial_graph(
    coords: np.ndarray,
    *,
    k: int = 10,
    max_edge_length: Optional[float] = None,
    max_edge_length_scale: Optional[float] = 1.0,
    max_edge_length_percentile: float = 50.0,
) -> SpatialGraph:
    """Build global kNN spatial graph with optional quantile edge pruning."""
    coords = np.asarray(coords, dtype=float)[:, :2]
    n_obs = coords.shape[0]
    if n_obs < 2:
        raise ValueError("At least two spatial observations are required.")
    k_eff = min(int(k), n_obs - 1)
    dists, nbrs = cKDTree(coords).query(coords, k=k_eff + 1)
    d = dists[:, 1:]
    idx = nbrs[:, 1:]

    resolved_max = max_edge_length
    if resolved_max is None and max_edge_length_scale is not None:
        finite = d[np.isfinite(d) & (d > 0)]
        if finite.size:
            base = float(np.percentile(finite, float(max_edge_length_percentile)))
            resolved_max = base * float(max_edge_length_scale)

    rows = np.repeat(np.arange(n_obs, dtype=np.int32), k_eff)
    cols = idx.reshape(-1).astype(np.int32)
    weights = d.reshape(-1).astype(float)
    valid = np.isfinite(weights) & (weights > 0)
    if resolved_max is not None:
        valid &= weights <= float(resolved_max)

    adj = csr_matrix((weights[valid], (rows[valid], cols[valid])), shape=(n_obs, n_obs))
    undir = adj.maximum(adj.T).tocsr()
    coo = undir.tocoo()
    return SpatialGraph(
        adjacency=adj,
        undirected=undir,
        edge_source=coo.row.astype(np.int64),
        edge_target=coo.col.astype(np.int64),
        edge_distance=coo.data.astype(float),
        k=k_eff,
        max_edge_length=None if resolved_max is None else float(resolved_max),
    )


def _chunked_dijkstra_submatrix(
    graph: csr_matrix,
    sender_indices: np.ndarray,
    receiver_indices: np.ndarray,
    *,
    limit: float,
    chunk_size: int = 256,
    cast_float32: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute finite reachable (row, col, dist) triplets in bounded memory chunks."""
    n_s, n_r = len(sender_indices), len(receiver_indices)
    if n_s == 0 or n_r == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    vals_list: List[np.ndarray] = []

    if n_s <= n_r:
        for start in range(0, n_s, chunk_size):
            stop = min(start + chunk_size, n_s)
            sub = dijkstra(graph, directed=False, indices=sender_indices[start:stop], limit=limit)[:, receiver_indices]
            ok = np.isfinite(sub)
            if np.isfinite(limit):
                ok &= sub <= limit
            rr, cc = np.nonzero(ok)
            if rr.size:
                rows_list.append(rr.astype(np.int64) + start)
                cols_list.append(cc.astype(np.int64))
                v = sub[rr, cc].astype(np.float32).astype(np.float64) if cast_float32 else sub[rr, cc].astype(np.float64)
                vals_list.append(v)
    else:
        for start in range(0, n_r, chunk_size):
            stop = min(start + chunk_size, n_r)
            sub = dijkstra(graph, directed=False, indices=receiver_indices[start:stop], limit=limit)[:, sender_indices]
            ok = np.isfinite(sub)
            if np.isfinite(limit):
                ok &= sub <= limit
            cc_local, rr = np.nonzero(ok)
            if rr.size:
                rows_list.append(rr.astype(np.int64))
                cols_list.append(cc_local.astype(np.int64) + start)
                v = sub[cc_local, rr].astype(np.float32).astype(np.float64) if cast_float32 else sub[cc_local, rr].astype(np.float64)
                vals_list.append(v)

    if not vals_list:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)
    if n_s > n_r:
        # Match row-major order (sender, receiver) deterministically.
        order = np.argsort(rows * n_r + cols, kind="stable")
        rows, cols, vals = rows[order], cols[order], vals[order]
    return rows, cols, vals


def compute_spatial_cost(
    graph: SpatialGraph,
    sender_indices: np.ndarray,
    receiver_indices: np.ndarray,
    *,
    dis_thr: Optional[float] = 200.0,
    normalize_globally: bool = True,
) -> csr_matrix:
    """Compute sparse normalized shortest-path OT cost matrix M_sp (n_sender x n_receiver)."""
    sender_indices = np.asarray(sender_indices, dtype=np.int64)
    receiver_indices = np.asarray(receiver_indices, dtype=np.int64)
    n_s, n_r = len(sender_indices), len(receiver_indices)
    if n_s == 0 or n_r == 0:
        return csr_matrix((n_s, n_r), dtype=float)

    limit = np.inf if dis_thr is None else float(dis_thr)
    rows, cols, vals = _chunked_dijkstra_submatrix(
        graph.undirected, sender_indices, receiver_indices, limit=limit, cast_float32=False,
    )
    if rows.size == 0:
        return csr_matrix((n_s, n_r), dtype=float)

    if normalize_globally:
        if dis_thr is not None and np.isfinite(limit) and limit > 0:
            vals = vals / limit
        else:
            max_val = float(vals.max())
            if max_val > 0:
                vals = vals / max_val
    return csr_matrix((vals, (rows, cols)), shape=(n_s, n_r))


def prepare_b2_geometry(
    coords: np.ndarray,
    graph: SpatialGraph,
    sender_indices: np.ndarray,
    receiver_indices: np.ndarray,
    *,
    dis_thr: Optional[float] = 200.0,
    n_distance_bins: int = 20,
    smoothing_lambda: float = 10.0,
) -> ProductGraphGeometry:
    """Build exact B2 4D product-space patch geometry for one direction."""
    sender_indices = np.asarray(sender_indices, dtype=np.int64)
    receiver_indices = np.asarray(receiver_indices, dtype=np.int64)
    s_coords = np.asarray(coords[sender_indices], dtype=float)
    r_coords = np.asarray(coords[receiver_indices], dtype=float)
    cutoff = float("inf") if dis_thr is None else float(dis_thr)

    pos_edges = graph.adjacency.data[graph.adjacency.data > 0]
    med_edge = float(np.median(pos_edges)) if pos_edges.size else 1.0
    patch_scale = min(4.0 * med_edge, cutoff / 2.0) if np.isfinite(cutoff) else 4.0 * med_edge
    patch_scale = max(patch_scale, 1e-9)

    limit = cutoff if np.isfinite(cutoff) else np.inf
    edge_rows, edge_cols, edge_dists = _chunked_dijkstra_submatrix(
        graph.undirected, sender_indices, receiver_indices, limit=limit, cast_float32=True,
    )

    if edge_dists.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=float)
        return ProductGraphGeometry(
            sender_indices=sender_indices,
            receiver_indices=receiver_indices,
            sender_coords=s_coords,
            receiver_coords=r_coords,
            edge_rows=empty_i,
            edge_cols=empty_i,
            edge_distances=empty_f,
            edge_bins=empty_i,
            n_bins=0,
            patch_scale=patch_scale,
            origin=np.zeros(2, dtype=float),
            node_keys=np.empty((0, 4), dtype=np.int64),
            edge_to_node=empty_i,
            n_nodes=0,
            node_opportunity=empty_f,
            adjacency=csr_matrix((0, 0), dtype=float),
            smoothing_operator=csr_matrix((0, 0), dtype=float),
            smoothed_opportunity=empty_f,
            accessible_cutoff=cutoff,
        )

    # Distance quantile bins matching reference local_geometry.py.
    cutpoints = np.unique(np.quantile(edge_dists, np.linspace(0.0, 1.0, int(n_distance_bins) + 1)))
    if cutpoints.size < 2:
        edge_bins = np.zeros(edge_dists.size, dtype=np.int64)
        n_bins = 1
    else:
        edge_bins = np.searchsorted(cutpoints[1:-1], edge_dists, side="right").astype(np.int64)
        n_bins = int(edge_bins.max()) + 1

    origin = np.minimum(s_coords.min(axis=0), r_coords.min(axis=0))
    s_bins = np.floor((s_coords - origin) / patch_scale).astype(np.int64)
    r_bins = np.floor((r_coords - origin) / patch_scale).astype(np.int64)
    raw_keys = np.column_stack((s_bins[edge_rows], r_bins[edge_cols]))
    node_keys, edge_to_node = np.unique(raw_keys, axis=0, return_inverse=True)
    n_nodes = node_keys.shape[0]
    node_opportunity = np.bincount(edge_to_node, minlength=n_nodes).astype(float)

    # 4D Chebyshev-1 adjacency on product-space patch lattice.
    key_to_id = {tuple(row): idx for idx, row in enumerate(node_keys.tolist())}
    u_list: List[int] = []
    v_list: List[int] = []
    offsets = [
        (dx, dy, dz, dw)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        for dw in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0 and dw == 0)
    ]
    for nid, (a, b, c, d_) in enumerate(node_keys.tolist()):
        for dx, dy, dz, dw in offsets:
            nbr = key_to_id.get((a + dx, b + dy, c + dz, d_ + dw))
            if nbr is not None and nbr > nid:
                u_list.append(nid)
                v_list.append(nbr)

    u_arr = np.asarray(u_list, dtype=np.int64)
    v_arr = np.asarray(v_list, dtype=np.int64)
    if u_arr.size:
        adj_rows = np.concatenate([u_arr, v_arr])
        adj_cols = np.concatenate([v_arr, u_arr])
        adj = csr_matrix((np.ones(adj_rows.size, dtype=float), (adj_rows, adj_cols)), shape=(n_nodes, n_nodes))
        deg = np.asarray(adj.sum(axis=1)).ravel()
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-30)), 0.0)
        d_mat = sparse.diags(inv_sqrt)
        norm_adj = d_mat @ adj @ d_mat
        lap = sparse.eye(n_nodes, format="csr") - norm_adj
    else:
        adj = csr_matrix((n_nodes, n_nodes), dtype=float)
        lap = csr_matrix((n_nodes, n_nodes), dtype=float)

    smoothing_op = (sparse.eye(n_nodes, format="csr") + float(smoothing_lambda) * lap).tocsr()
    smoothed_opp = cg_solve(smoothing_op, node_opportunity)

    return ProductGraphGeometry(
        sender_indices=sender_indices,
        receiver_indices=receiver_indices,
        sender_coords=s_coords,
        receiver_coords=r_coords,
        edge_rows=edge_rows,
        edge_cols=edge_cols,
        edge_distances=edge_dists,
        edge_bins=edge_bins,
        n_bins=n_bins,
        patch_scale=patch_scale,
        origin=origin,
        node_keys=node_keys,
        edge_to_node=edge_to_node.astype(np.int64),
        n_nodes=n_nodes,
        node_opportunity=node_opportunity,
        adjacency=adj.tocsr(),
        smoothing_operator=smoothing_op,
        smoothed_opportunity=np.asarray(smoothed_opp, dtype=float),
        accessible_cutoff=cutoff,
    )


def compute_pooled_field(
    pooled_xy: np.ndarray,
    pooled_values: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    *,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
) -> Tuple[np.ma.MaskedArray, np.ndarray, np.ndarray]:
    """Gaussian pooled-mean field (numerator / denominator) matching COAD/IS hotspot maps.

    All cells in `pooled_xy` (including zero-mass / zero-expression cells) contribute to
    both numerator and denominator histograms; `valid` masks unsupported blank pixels.
    """
    xy = np.asarray(pooled_xy, dtype=float)
    vals = np.asarray(pooled_values, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) != len(vals):
        raise ValueError("pooled_xy and pooled_values must have matching lengths.")
    if sigma_um <= 0 or grid_um <= 0 or min_local_density < 0:
        raise ValueError("sigma_um and grid_um must be > 0, min_local_density >= 0.")
    if mask_mode not in ("pooled_density", "occupied_grid"):
        raise ValueError("mask_mode must be 'pooled_density' or 'occupied_grid'.")
    raw_count = np.histogram2d(xy[:, 1], xy[:, 0], bins=(y_edges, x_edges))[0]
    den = gaussian_filter(raw_count, float(sigma_um) / float(grid_um), mode="constant")
    weighted = gaussian_filter(
        np.histogram2d(xy[:, 1], xy[:, 0], bins=(y_edges, x_edges), weights=vals)[0],
        float(sigma_um) / float(grid_um),
        mode="constant",
    )
    valid = (raw_count > 0) if mask_mode == "occupied_grid" else (den > float(min_local_density))
    mean = np.divide(weighted, den, out=np.zeros_like(weighted), where=den > 0)
    return np.ma.masked_where(~valid, mean), valid, den


def extract_interface(
    coords: np.ndarray,
    labels: Sequence[str],
    sender_label: str,
    receiver_label: str,
    *,
    grid_um: float = 10.0,
    sigma_um: float = 20.0,
    max_gap_um: float = 60.0,
    min_length_um: float = 65.0,
) -> InterfaceGeometry:
    """Extract the exact supported two-region Gaussian density-equality interface.

    Uses the exact `distance_transform_edt` dual-side support mask from EdgeTalk's
    manuscript hotspot and cluster-interface figures so communication hotspots,
    gene/module hotspots, cell-type maps, and distance analyses share identical
    boundary vertices.
    """
    xy = np.asarray(coords, dtype=float)[:, :2]
    lab = np.asarray(labels, dtype=str)
    s_xy = xy[lab == str(sender_label)]
    r_xy = xy[lab == str(receiver_label)]
    if s_xy.size == 0 or r_xy.size == 0:
        raise ValueError(f"Both {sender_label!r} and {receiver_label!r} must have >=1 cell.")
    if min(float(grid_um), float(sigma_um), float(max_gap_um), float(min_length_um)) <= 0:
        raise ValueError("Interface parameters must be positive.")

    step = float(grid_um)
    low = np.floor(xy.min(axis=0) / step) * step - 2.0 * step
    high = np.ceil(xy.max(axis=0) / step) * step + 2.0 * step
    x_edges = np.arange(low[0], high[0] + step, step)
    y_edges = np.arange(low[1], high[1] + step, step)
    x_grid = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_grid = 0.5 * (y_edges[:-1] + y_edges[1:])

    h_s = np.histogram2d(s_xy[:, 1], s_xy[:, 0], bins=(y_edges, x_edges))[0]
    h_r = np.histogram2d(r_xy[:, 1], r_xy[:, 0], bins=(y_edges, x_edges))[0]
    d_s = gaussian_filter(h_s, float(sigma_um) / step, mode="constant")
    d_r = gaussian_filter(h_r, float(sigma_um) / step, mode="constant")

    dist_s = distance_transform_edt(h_s == 0, sampling=step)
    dist_r = distance_transform_edt(h_r == 0, sampling=step)
    supported = (dist_s <= float(max_gap_um)) & (dist_r <= float(max_gap_um)) & (d_s > 0) & (d_r > 0)
    diff = np.ma.masked_where(~supported, d_s - d_r)

    cg = contour_generator(x=x_grid, y=y_grid, z=diff, name="serial", line_type="Separate")
    contours: List[np.ndarray] = []
    for line in cg.lines(0.0):
        if len(line) < 2:
            continue
        pts = np.asarray(line, dtype=float)
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if length >= float(min_length_um):
            contours.append(pts)

    return InterfaceGeometry(
        sender_label=str(sender_label),
        receiver_label=str(receiver_label),
        contours=contours,
        x_grid=x_grid,
        y_grid=y_grid,
        sender_density=d_s,
        receiver_density=d_r,
        density_diff=np.where(supported, d_s - d_r, np.nan),
        sigma=float(sigma_um),
    )


def point_to_interface_distance(
    points: np.ndarray,
    interface: InterfaceGeometry,
) -> np.ndarray:
    """Compute exact Euclidean distance from each 2D point to interface polylines."""
    pts = np.asarray(points, dtype=float)[:, :2]
    if not interface.contours:
        return np.full(pts.shape[0], np.nan, dtype=float)

    starts = []
    ends = []
    for line in interface.contours:
        if len(line) >= 2:
            starts.append(line[:-1])
            ends.append(line[1:])
    if not starts:
        return np.full(pts.shape[0], np.nan, dtype=float)

    a = np.vstack(starts)  # (S, 2)
    b = np.vstack(ends)    # (S, 2)
    ab = b - a
    ab_len2 = np.sum(ab * ab, axis=1)
    ab_len2_safe = np.where(ab_len2 > 0, ab_len2, 1.0)

    out = np.full(pts.shape[0], np.inf, dtype=float)
    chunk = 4096
    for i0 in range(0, pts.shape[0], chunk):
        p = pts[i0 : i0 + chunk]  # (C, 2)
        ap = p[:, None, :] - a[None, :, :]  # (C, S, 2)
        t = np.sum(ap * ab[None, :, :], axis=2) / ab_len2_safe[None, :]
        t = np.clip(t, 0.0, 1.0)
        proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
        d2 = np.sum((p[:, None, :] - proj) ** 2, axis=2)
        out[i0 : i0 + chunk] = np.sqrt(np.min(d2, axis=1))
    return out


__all__ = [
    "SpatialGraph",
    "ProductGraphGeometry",
    "InterfaceGeometry",
    "resolve_spatial_coordinates",
    "build_spatial_graph",
    "compute_spatial_cost",
    "prepare_b2_geometry",
    "compute_pooled_field",
    "extract_interface",
    "point_to_interface_distance",
]
