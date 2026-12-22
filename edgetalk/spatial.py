"""Spatial graph, shortest-path OT cost, B2 product geometry, and region interfaces."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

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
    smoothing_operator_f32: Optional[csr_matrix] = None
    dense_inverse: Optional[np.ndarray] = None
    bin_indptr: Optional[np.ndarray] = None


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


def cg_solve_batch(
    operator: csr_matrix,
    rhs_matrix: np.ndarray,
    *,
    tol: float = 2e-6,
    maxiter: int = 100,
    operator_f32: Optional[csr_matrix] = None,
    dense_inverse: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve SPD linear system A X = B for multiple RHS columns simultaneously.

    Uses exact dense inverse GEMM for small product graphs (n_nodes <= 1500) and
    mixed-precision batched SpMM CG (float32 warm-start + exact float64 residual
    verification and polish to `tol`) for larger graphs.
    """
    B_mat = np.ascontiguousarray(rhs_matrix, dtype=np.float64)
    if B_mat.ndim == 1:
        B_mat = B_mat[:, None]
    n_nodes, n_rhs = B_mat.shape
    if n_nodes == 0 or n_rhs == 0:
        return np.zeros((n_nodes, n_rhs), dtype=np.float64)
    if dense_inverse is not None:
        return np.ascontiguousarray(dense_inverse @ B_mat, dtype=np.float64)

    b_norm2 = np.sum(B_mat * B_mat, axis=0)
    tol2 = (float(tol) * float(tol)) * b_norm2
    nonzero_cols = b_norm2 > 0.0
    if not np.any(nonzero_cols):
        return np.zeros((n_nodes, n_rhs), dtype=np.float64)

    # Stage 1: float32 batched CG warm-start (halves SpMM memory bandwidth & doubles SIMD width).
    if operator_f32 is not None and float(tol) >= 1e-7:
        B32 = np.ascontiguousarray(B_mat, dtype=np.float32)
        X32 = np.zeros_like(B32)
        R32 = B32.copy()
        P32 = R32.copy()
        rs_old = np.sum(R32 * R32, axis=0, dtype=np.float64)
        tol32 = min(float(tol) * 0.75, 1.5e-6) if float(tol) >= 1e-6 else 1e-5
        tol2_32 = (tol32 * tol32) * np.maximum(rs_old, 1e-30)
        active32 = nonzero_cols & (rs_old > tol2_32)
        max_f32 = min(int(maxiter), 45)
        for _ in range(max_f32):
            if not np.any(active32):
                break
            AP32 = operator_f32 @ P32
            pAp = np.sum(P32 * AP32, axis=0, dtype=np.float64)
            good = active32 & (pAp > 0.0)
            alpha = np.where(good, rs_old / np.maximum(pAp, 1e-300), 0.0).astype(np.float32)
            X32 += P32 * alpha
            R32 -= AP32 * alpha
            rs_new = np.sum(R32 * R32, axis=0, dtype=np.float64)
            beta = np.where(good & (rs_old > 0.0), rs_new / np.maximum(rs_old, 1e-300), 0.0).astype(np.float32)
            P32 = R32 + P32 * beta
            rs_old = rs_new
            active32 = good & (rs_old > tol2_32)
        X = np.ascontiguousarray(X32, dtype=np.float64)
        del B32, X32, R32, P32
        R = B_mat - (operator @ X)
    else:
        X = np.zeros((n_nodes, n_rhs), dtype=np.float64)
        R = B_mat.copy()

    # Stage 2: exact float64 residual verification & batched CG polish to `tol`.
    rs_old = np.sum(R * R, axis=0)
    active = nonzero_cols & (rs_old > tol2)
    if np.any(active):
        P = R.copy()
        for _ in range(int(maxiter)):
            if not np.any(active):
                break
            idx = np.flatnonzero(active)
            if idx.size >= int(0.75 * n_rhs):
                AP = operator @ P
                pAp = np.sum(P * AP, axis=0)
                good = active & (pAp > 0.0)
                alpha = np.where(good, rs_old / np.maximum(pAp, 1e-300), 0.0)
                X += P * alpha
                R -= AP * alpha
                rs_new = np.sum(R * R, axis=0)
                beta = np.where(good & (rs_old > 0.0), rs_new / np.maximum(rs_old, 1e-300), 0.0)
                P = R + P * beta
                rs_old = rs_new
                active = good & (rs_old > tol2)
            else:
                Pa = np.ascontiguousarray(P[:, idx])
                AP = operator @ Pa
                pAp = np.sum(Pa * AP, axis=0)
                good = pAp > 0.0
                alpha = np.where(good, rs_old[idx] / np.maximum(pAp, 1e-300), 0.0)
                X[:, idx] += Pa * alpha
                R[:, idx] -= AP * alpha
                rs_new = np.sum(R[:, idx] * R[:, idx], axis=0)
                beta = np.where(good & (rs_old[idx] > 0.0), rs_new / np.maximum(rs_old[idx], 1e-300), 0.0)
                P[:, idx] = R[:, idx] + Pa * beta
                rs_old[idx] = rs_new
                active[idx] = good & (rs_new > tol2[idx])
        if np.any(active):
            raise RuntimeError(
                f"B2 batched CG solver failed to converge for {int(np.count_nonzero(active))}/{n_rhs} RHS columns."
            )
    return X


@dataclass(frozen=True)
class SpatialCoordInfo:
    """Resolved spatial coordinate provenance and scale summary (always converted to μm)."""

    spatial_key: str
    source_unit: str  # "um", "nm", "mm", "pixel"
    scale_to_um: float
    detection_method: str
    extent_um: Tuple[float, float]
    median_nn_um: float
    min_nn_um: float
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spatial_key": self.spatial_key,
            "source_unit": self.source_unit,
            "scale_to_um": float(self.scale_to_um),
            "detection_method": self.detection_method,
            "extent_um": [float(self.extent_um[0]), float(self.extent_um[1])],
            "median_nn_um": None if not np.isfinite(self.median_nn_um) else float(self.median_nn_um),
            "min_nn_um": None if not np.isfinite(self.min_nn_um) else float(self.min_nn_um),
            "detail": self.detail,
        }


_UNIT_SCALE_TO_UM: Dict[str, float] = {"um": 1.0, "nm": 1e-3, "mm": 1e3}
_AUTO_KEY_PRIORITY: Tuple[str, ...] = ("spatial_um", "spatial_nm", "spatial_mm", "spatial")
_UNS_UNIT_KEYS: Tuple[str, ...] = ("edgetalk_spatial_unit", "spatial_unit", "coord_unit")


def _normalize_unit(unit: str) -> str:
    raw = str(unit).strip().lower()
    aliases = {
        "auto": "auto",
        "um": "um",
        "µm": "um",
        "μm": "um",
        "micron": "um",
        "microns": "um",
        "micrometer": "um",
        "micrometers": "um",
        "nm": "nm",
        "nanometer": "nm",
        "nanometers": "nm",
        "mm": "mm",
        "millimeter": "mm",
        "millimeters": "mm",
        "pixel": "pixel",
        "pixels": "pixel",
        "px": "pixel",
    }
    if raw not in aliases:
        raise ValueError(
            f"Unsupported spatial_unit={unit!r}. Expected one of 'auto', 'um', 'nm', 'mm', or 'pixel'."
        )
    return aliases[raw]


def _infer_unit_from_key(key: str) -> Optional[str]:
    low = str(key).strip().lower()
    if low == "spatial_um" or low.endswith("_um"):
        return "um"
    if low == "spatial_nm" or low.endswith("_nm"):
        return "nm"
    if low == "spatial_mm" or low.endswith("_mm"):
        return "mm"
    return None


def _compute_coord_stats(coords: np.ndarray) -> Dict[str, Any]:
    xy = np.asarray(coords, dtype=float)[:, :2]
    xmin, ymin = float(xy[:, 0].min()), float(xy[:, 1].min())
    xmax, ymax = float(xy[:, 0].max()), float(xy[:, 1].max())
    span_x, span_y = xmax - xmin, ymax - ymin
    if xy.shape[0] >= 2:
        dists, _ = cKDTree(xy).query(xy, k=2)
        nn = dists[:, 1]
        pos = nn[np.isfinite(nn) & (nn > 0)]
        if pos.size:
            med_nn = float(np.median(pos))
            min_nn = float(np.min(pos))
            p05_nn = float(np.percentile(pos, 5.0))
            p95_nn = float(np.percentile(pos, 95.0))
        else:
            med_nn = min_nn = p05_nn = p95_nn = 0.0
    else:
        med_nn = min_nn = p05_nn = p95_nn = float("nan")
    return {
        "n_obs": int(xy.shape[0]),
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "span_x": span_x,
        "span_y": span_y,
        "median_nn": med_nn,
        "min_nn": min_nn,
        "p05_nn": p05_nn,
        "p95_nn": p95_nn,
    }


def _extract_uns_explicit_unit(adata: Any) -> Optional[Tuple[str, str]]:
    uns = getattr(adata, "uns", None)
    if not isinstance(uns, Mapping):
        return None
    for k in _UNS_UNIT_KEYS:
        if k in uns and uns[k] is not None:
            val = _normalize_unit(str(uns[k]))
            if val in _UNIT_SCALE_TO_UM:
                return val, f"adata.uns[{k!r}]={uns[k]!r}"
    return None


def _verify_visium_hex_lattice_pitch(
    adata: Any,
    raw_coords: np.ndarray,
    spot_diameter_fullres: float,
    coord_key: str,
    lib_id: str,
) -> Optional[Tuple[float, str]]:
    """Verify standard 10x Visium hexagonal array (100 μm center-to-center pitch) via array_row/array_col.

    Returns (um_per_pixel, detail) if strictly verified, or None if lattice columns are absent/unverified.
    Raises ValueError if lattice is verified but inconsistent with spot_diameter_fullres (anti-double-scaling).
    """
    obs = getattr(adata, "obs", None)
    if obs is None or "array_row" not in obs or "array_col" not in obs:
        return None
    try:
        rows = np.asarray(obs["array_row"], dtype=float)
        cols = np.asarray(obs["array_col"], dtype=float)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(rows).all() and np.isfinite(cols).all()):
        return None
    if not (np.all(np.abs(rows - np.round(rows)) < 1e-6) and np.all(np.abs(cols - np.round(cols)) < 1e-6)):
        return None
    ri = np.round(rows).astype(np.int64)
    ci = np.round(cols).astype(np.int64)
    # 10x Visium hexagonal grid parity: (array_row + array_col) is even for valid spots.
    if float(np.mean(((ri + ci) % 2) == 0)) < 0.99:
        return None

    lookup: Dict[Tuple[int, int], int] = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(ri, ci))}
    offsets = ((0, 2), (1, 1), (1, -1))
    dists: List[float] = []
    for i, (r, c) in enumerate(zip(ri, ci)):
        p0 = raw_coords[i]
        for dr, dc in offsets:
            j = lookup.get((int(r + dr), int(c + dc)))
            if j is not None:
                d = float(np.hypot(raw_coords[j, 0] - p0[0], raw_coords[j, 1] - p0[1]))
                if np.isfinite(d) and d > 0:
                    dists.append(d)
    if len(dists) < 10:
        return None
    arr = np.asarray(dists, dtype=float)
    pitch_px = float(np.median(arr))
    q25, q75 = float(np.percentile(arr, 25.0)), float(np.percentile(arr, 75.0))
    if pitch_px <= 0 or (q75 - q25) / pitch_px >= 0.05:
        return None

    ratio = pitch_px / float(spot_diameter_fullres)
    if not (1.35 <= ratio <= 2.35):
        raise ValueError(
            f"Verified 10x Visium lattice pitch ({pitch_px:.3g} in obsm[{coord_key!r}]) is inconsistent with "
            f"adata.uns['spatial'][{lib_id!r}]['scalefactors']['spot_diameter_fullres']={spot_diameter_fullres:g} "
            f"(ratio pitch/spot_diameter={ratio:.2f}; expected ~1.54–1.82 for unscaled fullres pixels).\n"
            f"Your coordinates may already be converted to μm or scaled to hires pixels.\n"
            f"To avoid double-scaling, please specify explicitly:\n"
            f"  - If already in μm: EdgeTalk(adata, ..., spatial_unit='um')\n"
            f"  - If in pixels:     EdgeTalk(adata, ..., um_per_pixel=<actual_um_per_pixel>)"
        )
    scale = 100.0 / pitch_px
    detail = f"{lib_id}: verified 10x Visium hex lattice (100 μm / pitch={pitch_px:.3g} px, n_edges={len(dists)})"
    return scale, detail


def _extract_visium_scalefactor_scale(
    adata: Any,
    raw_coords: np.ndarray,
    raw_stats: Mapping[str, Any],
    coord_key: str,
) -> Tuple[Optional[Tuple[float, str, str]], str]:
    """Inspect adata.uns['spatial'][*]['scalefactors'] for verifiable pixel->μm conversion.

    Priority (no hardcoded 55 μm or 65 μm spot-diameter fallback):
      1. Explicit `microns_per_pixel`.
      2. Explicit, definition-matched physical & pixel diameter pair
         (`spot_diameter_um`/`spot_diameter_fullres`, `bin_size_um`/`bin_size_fullres`, or `bin_size_um`/`spot_diameter_fullres`).
      3. Verified 10x Visium hexagonal array lattice geometry (`array_row`/`array_col`, 100 μm pitch).
      4. Otherwise return None and require explicit `um_per_pixel`.
    """
    uns = getattr(adata, "uns", None)
    if not isinstance(uns, Mapping) or "spatial" not in uns or not isinstance(uns["spatial"], Mapping):
        return None, 'adata.uns["spatial"] not found (no Visium/Space Ranger scalefactors)'

    spatial_uns = uns["spatial"]
    entries: List[Tuple[str, float, str, str]] = []
    unmatched_sdf_libs: List[str] = []
    visium_lattice_candidates: List[Tuple[str, float]] = []

    matched_diameter_pairs = (
        ("spot_diameter_um", "spot_diameter_fullres"),
        ("bin_size_um", "bin_size_fullres"),
        ("bin_size_um", "spot_diameter_fullres"),
    )

    for lib_id, lib_val in spatial_uns.items():
        if not isinstance(lib_val, Mapping):
            continue
        sf = lib_val.get("scalefactors")
        if not isinstance(sf, Mapping):
            continue

        # Priority 1: Explicit microns_per_pixel
        mpp = sf.get("microns_per_pixel")
        if mpp is not None:
            try:
                mpp_f = float(mpp)
            except (TypeError, ValueError):
                mpp_f = float("nan")
            if np.isfinite(mpp_f) and mpp_f > 0:
                entries.append(
                    (str(lib_id), mpp_f, "visium_microns_per_pixel", f"{lib_id}: microns_per_pixel={mpp_f:g}")
                )
                continue

        # Priority 2: Explicitly recorded, definition-matched physical & pixel diameter
        matched = False
        for phys_k, px_k in matched_diameter_pairs:
            if sf.get(phys_k) is not None and sf.get(px_k) is not None:
                try:
                    phys_f, px_f = float(sf[phys_k]), float(sf[px_k])
                except (TypeError, ValueError):
                    phys_f, px_f = float("nan"), float("nan")
                if np.isfinite(phys_f) and phys_f > 0 and np.isfinite(px_f) and px_f > 0:
                    entries.append(
                        (
                            str(lib_id),
                            phys_f / px_f,
                            "explicit_diameter_ratio",
                            f"{lib_id}: {phys_k}={phys_f:g} μm / {px_k}={px_f:g} px",
                        )
                    )
                    matched = True
                    break
        if matched:
            continue

        # Record standard Visium lattice candidate (only if spot_diameter_fullres exists without bin_size_um)
        sdf = sf.get("spot_diameter_fullres")
        if sdf is not None:
            try:
                sdf_f = float(sdf)
            except (TypeError, ValueError):
                sdf_f = float("nan")
            if np.isfinite(sdf_f) and sdf_f > 0:
                unmatched_sdf_libs.append(f"{lib_id} (spot_diameter_fullres={sdf_f:g})")
                if "bin_size_um" not in sf and "tissue_hires_scalef" in sf:
                    visium_lattice_candidates.append((str(lib_id), sdf_f))

    if entries:
        scales = [e[1] for e in entries]
        if len(entries) > 1 and (max(scales) - min(scales)) / max(scales) > 0.01:
            lines = [
                "Multiple spatial libraries in adata.uns['spatial'] have different pixel scales:",
                *[f"  - {lib_id} : {sc:.6g} μm/pixel ({det})" for lib_id, sc, _, det in entries],
                "",
                "A single global `um_per_pixel` cannot convert all slices simultaneously.",
                "Please convert each slice to μm first and store the combined coordinates in `adata.obsm['spatial_um']`:",
                f"  coords_um = np.zeros_like(adata.obsm[{coord_key!r}], dtype=float)",
                "  scale_map = {" + ", ".join(f"{lib_id!r}: {sc:.6g}" for lib_id, sc, _, _ in entries) + "}",
                "  for lib_id, scale in scale_map.items():",
                "      m = adata.obs['library_id'].astype(str) == lib_id",
                f"      coords_um[m] = adata.obsm[{coord_key!r}][m] * scale",
                "  adata.obsm['spatial_um'] = coords_um",
            ]
            raise ValueError("\n".join(lines))

        lib_id, scale, method, detail = entries[0]
        med_nn = float(raw_stats["median_nn"])
        if np.isfinite(med_nn) and med_nn > 0:
            nn_um = med_nn * scale
            if not (0.5 <= nn_um <= 500.0):
                raise ValueError(
                    f"Metadata scale ({detail}, {scale:g} μm/pixel) yields an implausible median NN distance "
                    f"of {nn_um:.3g} μm for adata.obsm[{coord_key!r}] (raw median NN={med_nn:.3g}).\n"
                    f"Your coordinates may already be converted to μm. Please pass `spatial_unit='um'` "
                    f"or an explicit `um_per_pixel=<value>`."
                )
        return (scale, method, detail), detail

    # Priority 3: Verified 10x Visium hexagonal lattice geometry (single library only, 100 μm center-to-center pitch)
    if len(visium_lattice_candidates) == 1 and len(spatial_uns) == 1:
        lib_id, sdf_f = visium_lattice_candidates[0]
        lattice_res = _verify_visium_hex_lattice_pitch(adata, raw_coords, sdf_f, coord_key, lib_id)
        if lattice_res is not None:
            scale, detail = lattice_res
            return (scale, "visium_hex_lattice_geometry", detail), detail

    if unmatched_sdf_libs:
        return (
            None,
            "adata.uns['spatial'] has spot_diameter_fullres ("
            + ", ".join(unmatched_sdf_libs)
            + ") without explicit physical diameter (spot_diameter_um) or verified Visium array_row/array_col hex lattice; "
            "refusing to assume 55 vs 65 μm",
        )
    return None, 'adata.uns["spatial"] present but lacks microns_per_pixel or matched physical/pixel diameter metadata'


def _format_unknown_unit_error(
    adata: Any,
    coord_key: str,
    raw_stats: Mapping[str, Any],
    metadata_note: str,
    *,
    pixel_requested: bool = False,
) -> str:
    avail_obsm = list(adata.obsm.keys())
    span_x, span_y = float(raw_stats["span_x"]), float(raw_stats["span_y"])
    med_nn = float(raw_stats["median_nn"])
    p05_nn, p95_nn = float(raw_stats["p05_nn"]), float(raw_stats["p95_nn"])

    header = (
        f"spatial_unit='pixel' was specified for adata.obsm[{coord_key!r}], "
        f"but `um_per_pixel` was not provided and no verifiable pixel scale was found in metadata."
        if pixel_requested
        else "EdgeTalk could not automatically determine the unit of spatial coordinates."
    )

    hint_lines: List[str] = []
    if np.isfinite(med_nn):
        if max(span_x, span_y) < 50.0 and med_nn < 0.2:
            hint_lines.append(
                "  Hint                 : Coordinate span (<50) and median NN (<0.2) are very small — "
                "check if coordinates are in millimeters (`spatial_unit='mm'`) or normalized [0, 1] units."
            )
        elif med_nn > 150.0 and max(span_x, span_y) > 30000.0:
            hint_lines.append(
                "  Hint                 : Coordinate values are very large — "
                "coordinates are likely raw image pixels (`um_per_pixel=...`) or nanometers (`spatial_unit='nm'`)."
            )

    lines = [
        header,
        "",
        "[1] Detected input",
        f"  Coordinate key       : adata.obsm[{coord_key!r}] ({raw_stats['n_obs']:,} cells)",
        f"  Available obsm keys  : {avail_obsm}",
        f"  Metadata checked     : {metadata_note}",
        f"  Coordinate span      : X = {span_x:,.2f} ([{raw_stats['xmin']:,.2f}, {raw_stats['xmax']:,.2f}]), "
        f"Y = {span_y:,.2f} ([{raw_stats['ymin']:,.2f}, {raw_stats['ymax']:,.2f}])",
        f"  Nearest-neighbor (NN): median = {med_nn:.3g} (5th–95th percentile: {p05_nn:.3g} – {p95_nn:.3g})",
        *hint_lines,
        "",
        "[2] How to check your platform & choose 1 parameter",
        "  - 10x Xenium / Vizgen MERFISH / Slide-seq (exported in μm):",
        "      Native cell centroids are typically already in μm (single-cell median NN ~5–20 μm).",
        '      -> Pass: spatial_unit="um"',
        "  - 10x Visium / Visium HD (Space Ranger):",
        "      Raw tissue_positions are in full-resolution image pixels.",
        "      Check Space Ranger `spatial/scalefactors_json.json`:",
        "        * If `microns_per_pixel` is present -> pass: um_per_pixel=<microns_per_pixel>",
        "        * Otherwise verify physical spot/pitch size from your array spec (e.g., 100 μm Visium hex pitch / pitch_px,",
        "          or <verified_spot_diameter_um> / spot_diameter_fullres) -> pass: um_per_pixel=<value>",
        "      (Or preserve `array_row`/`array_col` and `adata.uns['spatial']` from `scanpy.read_visium(...)` for verified auto-conversion.)",
        "  - BGI Stereo-seq (SAW / Stereopy):",
        "      Raw DNB / cellbin pitch is 0.5 μm/DNB -> pass: um_per_pixel=0.5",
        "      For binN index coordinates, use um_per_pixel = 0.5 * N (e.g., bin50 -> 25.0).",
        "  - NanoString CosMx SMI:",
        "      `_px` columns are pixels (~0.12028 μm/px; verify in RunSummary/FOV config) -> um_per_pixel=0.12028",
        '      `_mm` columns are millimeters -> spatial_unit="mm".',
        "  - Millimeter / nanometer coordinates:",
        '      -> pass: spatial_unit="mm" (×1000) or spatial_unit="nm" (÷1000).',
        "",
        "[3] Fix in one line (Python / CLI)",
        "  # Option A — if already in micrometers:",
        '  EdgeTalk(adata, cluster_key="cell_type", spatial_unit="um")',
        "  # CLI: edgetalk run ... --spatial-unit um",
        "",
        "  # Option B — if in pixels / grid units (replace 0.5 with your actual μm-per-pixel):",
        '  EdgeTalk(adata, cluster_key="cell_type", um_per_pixel=0.5)',
        "  # CLI: edgetalk run ... --um-per-pixel 0.5",
        "",
        '  # Option C (Recommended if running multiple plots/analyses) — save once to obsm["spatial_um"]:',
        f'  adata.obsm["spatial_um"] = adata.obsm[{coord_key!r}] * 0.5  # or * 1.0 if already in μm',
    ]
    return "\n".join(lines)


def resolve_spatial_coordinates(
    adata: Any,
    spatial_key: Optional[str] = None,
    *,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    return_info: bool = False,
) -> Tuple[np.ndarray, str] | Tuple[np.ndarray, str, SpatialCoordInfo]:
    """Return 2D finite spatial coordinates converted to micrometers (μm).

    Three-tier resolution (never mutates `adata.obsm`):
    1. Coordinate name: `spatial_um`, `spatial_nm` (÷1000), `spatial_mm` (×1000).
       When `spatial_key=None`, searches `spatial_um -> spatial_nm -> spatial_mm -> spatial`.
       When `spatial_key` is explicitly provided, uses that key strictly with no silent fallback.
    2. Reliable AnnData metadata: explicit unit in `adata.uns` or verifiable Visium/Visium HD
       `adata.uns["spatial"][*]["scalefactors"]` (with multi-library & anti-double-scaling checks).
    3. Explicit user parameter: `spatial_unit="um"|"nm"|"mm"|"pixel"` or `um_per_pixel=<float>`.
    """
    unit_arg = _normalize_unit(spatial_unit)
    if um_per_pixel is not None:
        try:
            upp = float(um_per_pixel)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"um_per_pixel must be a positive finite number, got {um_per_pixel!r}.") from exc
        if not np.isfinite(upp) or upp <= 0.0:
            raise ValueError(f"um_per_pixel must be a positive finite number, got {um_per_pixel!r}.")
    else:
        upp = None

    avail_keys = list(adata.obsm.keys())
    if spatial_key is not None:
        if spatial_key not in adata.obsm:
            raise KeyError(
                f"Specified spatial_key={spatial_key!r} not found in adata.obsm.\n"
                f"Available keys in adata.obsm: {avail_keys}.\n"
                f"Check the key name or omit `spatial_key` (default None) to auto-detect."
            )
        resolved_key = str(spatial_key)
    else:
        resolved_key = ""
        for cand in _AUTO_KEY_PRIORITY:
            if cand in adata.obsm:
                resolved_key = cand
                break
        if not resolved_key:
            raise KeyError(
                f"No standard spatial coordinates found in adata.obsm (checked {list(_AUTO_KEY_PRIORITY)}).\n"
                f"Available keys in adata.obsm: {avail_keys}.\n"
                f'Pass `spatial_key="<your_key>"` together with `spatial_unit="um"` or `um_per_pixel=<float>`.'
            )

    raw_coords = np.asarray(adata.obsm[resolved_key], dtype=float)
    if raw_coords.ndim != 2 or raw_coords.shape[0] != adata.n_obs or raw_coords.shape[1] < 2:
        raise ValueError(f"obsm[{resolved_key!r}] must have shape ({adata.n_obs}, >=2), got {raw_coords.shape}.")
    raw_coords = raw_coords[:, :2]
    if not np.isfinite(raw_coords).all():
        raise ValueError(f"obsm[{resolved_key!r}] contains non-finite (NaN/Inf) coordinate values.")

    key_unit = _infer_unit_from_key(resolved_key)
    raw_stats = _compute_coord_stats(raw_coords)
    uns_unit = _extract_uns_explicit_unit(adata)

    if upp is not None:
        if unit_arg in _UNIT_SCALE_TO_UM:
            raise ValueError(
                f"Conflicting arguments: spatial_unit={unit_arg!r} cannot be combined with um_per_pixel={upp:g}.\n"
                f"If coordinates are in {unit_arg}, omit `um_per_pixel`; "
                f"if coordinates are in pixels, set `spatial_unit='pixel'` or leave `spatial_unit='auto'`."
            )
        if unit_arg == "auto" and key_unit in _UNIT_SCALE_TO_UM:
            raise ValueError(
                f"Coordinate key {resolved_key!r} already specifies unit {key_unit!r}, "
                f"which conflicts with um_per_pixel={upp:g}.\n"
                f"Omit `um_per_pixel` to use {resolved_key!r} directly, or pass `spatial_unit='pixel'` to override."
            )
        source_unit, scale, method, detail = "pixel", upp, "explicit_um_per_pixel", f"{upp:g} μm/pixel"
    elif unit_arg in _UNIT_SCALE_TO_UM:
        if key_unit is not None and key_unit != unit_arg:
            warnings.warn(
                f"Explicit spatial_unit={unit_arg!r} overrides unit inferred from key name {resolved_key!r} ({key_unit!r}).",
                UserWarning,
                stacklevel=2,
            )
        source_unit = unit_arg
        scale = _UNIT_SCALE_TO_UM[unit_arg]
        method = "explicit_unit"
        detail = f"spatial_unit={unit_arg!r}"
    elif unit_arg == "pixel":
        visium_res, meta_note = _extract_visium_scalefactor_scale(adata, raw_coords, raw_stats, resolved_key)
        if visium_res is not None:
            scale, method, detail = visium_res
            source_unit = "pixel"
        else:
            raise ValueError(
                _format_unknown_unit_error(adata, resolved_key, raw_stats, meta_note, pixel_requested=True)
            )
    else:
        # unit_arg == "auto" and um_per_pixel is None
        if key_unit in _UNIT_SCALE_TO_UM:
            if uns_unit is not None and uns_unit[0] != key_unit:
                raise ValueError(
                    f"Conflicting spatial unit metadata: coordinate key {resolved_key!r} implies {key_unit!r}, "
                    f"but {uns_unit[1]} implies {uns_unit[0]!r}.\n"
                    f"Please resolve the ambiguity by passing `spatial_unit={key_unit!r}` or `spatial_unit={uns_unit[0]!r}`."
                )
            source_unit = key_unit
            scale = _UNIT_SCALE_TO_UM[key_unit]
            method = "coordinate_name"
            detail = f"obsm[{resolved_key!r}]"
        elif uns_unit is not None:
            source_unit = uns_unit[0]
            scale = _UNIT_SCALE_TO_UM[source_unit]
            method = "anndata_uns_unit"
            detail = uns_unit[1]
        else:
            visium_res, meta_note = _extract_visium_scalefactor_scale(adata, raw_coords, raw_stats, resolved_key)
            if visium_res is not None:
                scale, method, detail = visium_res
                source_unit = "pixel"
            else:
                raise ValueError(_format_unknown_unit_error(adata, resolved_key, raw_stats, meta_note))

    coords_um = raw_coords if scale == 1.0 else (raw_coords * scale)
    info = SpatialCoordInfo(
        spatial_key=resolved_key,
        source_unit=source_unit,
        scale_to_um=float(scale),
        detection_method=method,
        extent_um=(float(raw_stats["span_x"]) * scale, float(raw_stats["span_y"]) * scale),
        median_nn_um=float(raw_stats["median_nn"]) * scale if np.isfinite(raw_stats["median_nn"]) else float("nan"),
        min_nn_um=float(raw_stats["min_nn"]) * scale if np.isfinite(raw_stats["min_nn"]) else float("nan"),
        detail=detail,
    )
    if return_info:
        return coords_um, resolved_key, info
    return coords_um, resolved_key


def validate_spatial_scale(info: SpatialCoordInfo, dis_thr: Optional[float]) -> None:
    """Post-conversion spatial scale QC against the OT distance cutoff (in μm)."""
    if dis_thr is None:
        return
    thr = float(dis_thr)
    if np.isfinite(info.min_nn_um) and info.min_nn_um > 0 and thr < info.min_nn_um:
        raise ValueError(
            f"Spatial scale check failed: OT distance cutoff dis_thr={thr:g} μm is smaller than the minimum "
            f"nearest-neighbor distance ({info.min_nn_um:.3g} μm; median NN={info.median_nn_um:.3g} μm) "
            f"after converting obsm[{info.spatial_key!r}] ({info.source_unit}, scale={info.scale_to_um:g}).\n"
            f"No cross-cell edges can exist within {thr:g} μm.\n"
            f"Please check whether raw coordinates are in pixels (`um_per_pixel=...`) or nanometers (`spatial_unit='nm'`), "
            f"or increase `dis_thr` for low-density spot arrays."
        )
    if np.isfinite(info.median_nn_um) and info.median_nn_um > 0 and thr < info.median_nn_um:
        warnings.warn(
            f"OT distance cutoff dis_thr={thr:g} μm is smaller than median nearest-neighbor distance "
            f"({info.median_nn_um:.3g} μm); most cells will have no reachable neighbors. "
            f"Verify coordinate unit ({info.source_unit}, scale={info.scale_to_um:g}) or increase `dis_thr`.",
            UserWarning,
            stacklevel=2,
        )
    max_ext = max(info.extent_um)
    if max_ext > 0 and thr > 5.0 * max_ext:
        warnings.warn(
            f"Converted tissue extent ({info.extent_um[0]:.2f} × {info.extent_um[1]:.2f} μm) is much smaller "
            f"than dis_thr={thr:g} μm. Check whether raw coordinates are actually in millimeters (`spatial_unit='mm'`).",
            UserWarning,
            stacklevel=2,
        )


def format_spatial_summary(info: SpatialCoordInfo, dis_thr: Optional[float] = None) -> str:
    """Format concise human-readable spatial coordinate summary for EdgeTalk initialization."""
    cutoff_txt = "unbounded (None)" if dis_thr is None else f"{float(dis_thr):g} μm"
    if info.spatial_key == "spatial_um" and info.scale_to_um == 1.0:
        return f"[EdgeTalk] Using spatial_um (μm), OT cutoff = {cutoff_txt}"
    if info.source_unit == "pixel":
        unit_txt = f"pixel → μm ({info.scale_to_um:g} μm/pixel)"
    elif info.scale_to_um == 1.0:
        unit_txt = "μm (1.0×)"
    else:
        unit_txt = f"{info.source_unit} → μm ({info.scale_to_um:g}×)"
    med_txt = f"{info.median_nn_um:.2f} μm" if np.isfinite(info.median_nn_um) else "NA"
    return "\n".join([
        "[EdgeTalk] Spatial coordinates",
        f"  Source       {info.spatial_key}",
        f"  Unit         {unit_txt}",
        f"  Detection    {info.detection_method} ({info.detail})",
        f"  Extent       {info.extent_um[0]:.1f} × {info.extent_um[1]:.1f} μm",
        f"  Median NN    {med_txt}",
        f"  OT cutoff    {cutoff_txt}",
    ])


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
    n_jobs: int = 1,
    sort_row_major: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute finite reachable (row, col, dist) triplets in bounded memory chunks."""
    n_s, n_r = len(sender_indices), len(receiver_indices)
    if n_s == 0 or n_r == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    n_workers = max(1, int(n_jobs))
    eff_chunk = min(int(chunk_size), 128) if n_workers > 1 else int(chunk_size)

    if n_s <= n_r:
        starts = list(range(0, n_s, eff_chunk))

        def _chunk_s(start: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
            stop = min(start + eff_chunk, n_s)
            sub = dijkstra(graph, directed=False, indices=sender_indices[start:stop], limit=limit)[:, receiver_indices]
            ok = np.isfinite(sub)
            if np.isfinite(limit):
                ok &= sub <= limit
            rr, cc = np.nonzero(ok)
            if not rr.size:
                return None
            v = sub[rr, cc].astype(np.float32).astype(np.float64) if cast_float32 else sub[rr, cc].astype(np.float64)
            return rr.astype(np.int64) + start, cc.astype(np.int64), v

        if n_workers > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(starts))) as pool:
                chunks = [c for c in pool.map(_chunk_s, starts) if c is not None]
        else:
            chunks = [c for s0 in starts if (c := _chunk_s(s0)) is not None]
    else:
        starts = list(range(0, n_r, eff_chunk))

        def _chunk_r(start: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
            stop = min(start + eff_chunk, n_r)
            sub = dijkstra(graph, directed=False, indices=receiver_indices[start:stop], limit=limit)[:, sender_indices]
            ok = np.isfinite(sub)
            if np.isfinite(limit):
                ok &= sub <= limit
            cc_local, rr = np.nonzero(ok)
            if not rr.size:
                return None
            v = sub[cc_local, rr].astype(np.float32).astype(np.float64) if cast_float32 else sub[cc_local, rr].astype(np.float64)
            return rr.astype(np.int64), cc_local.astype(np.int64) + start, v

        if n_workers > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(starts))) as pool:
                chunks = [c for c in pool.map(_chunk_r, starts) if c is not None]
        else:
            chunks = [c for s0 in starts if (c := _chunk_r(s0)) is not None]

    if not chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    rows = np.concatenate([c[0] for c in chunks])
    cols = np.concatenate([c[1] for c in chunks])
    vals = np.concatenate([c[2] for c in chunks])
    if sort_row_major and n_s > n_r:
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
    n_jobs: int = 1,
) -> csr_matrix:
    """Compute sparse normalized shortest-path OT cost matrix M_sp (n_sender x n_receiver)."""
    sender_indices = np.asarray(sender_indices, dtype=np.int64)
    receiver_indices = np.asarray(receiver_indices, dtype=np.int64)
    n_s, n_r = len(sender_indices), len(receiver_indices)
    if n_s == 0 or n_r == 0:
        return csr_matrix((n_s, n_r), dtype=float)

    limit = np.inf if dis_thr is None else float(dis_thr)
    # CSR construction sorts (row, col) in O(nnz) C++, avoiding an O(nnz log nnz) argsort.
    rows, cols, vals = _chunked_dijkstra_submatrix(
        graph.undirected,
        sender_indices,
        receiver_indices,
        limit=limit,
        cast_float32=False,
        n_jobs=n_jobs,
        sort_row_major=False,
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
    mat = csr_matrix((vals, (rows, cols)), shape=(n_s, n_r))
    mat.sort_indices()
    return mat


def prepare_b2_geometry(
    coords: np.ndarray,
    graph: SpatialGraph,
    sender_indices: np.ndarray,
    receiver_indices: np.ndarray,
    *,
    dis_thr: Optional[float] = 200.0,
    n_distance_bins: int = 20,
    smoothing_lambda: float = 10.0,
    precomputed_distances: Optional[csr_matrix] = None,
    n_jobs: int = 1,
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
    if precomputed_distances is not None:
        dist_mat = precomputed_distances.tocsr()
        if not dist_mat.has_sorted_indices:
            dist_mat.sort_indices()
        coo = dist_mat.tocoo()
        edge_rows = coo.row.astype(np.int32 if len(sender_indices) < 2**31 else np.int64, copy=False)
        edge_cols = coo.col.astype(np.int32 if len(receiver_indices) < 2**31 else np.int64, copy=False)
        edge_dists = coo.data.astype(np.float32).astype(np.float64)
    else:
        edge_rows, edge_cols, edge_dists = _chunked_dijkstra_submatrix(
            graph.undirected,
            sender_indices,
            receiver_indices,
            limit=limit,
            cast_float32=True,
            n_jobs=n_jobs,
            sort_row_major=False,
        )
        if len(sender_indices) < 2**31:
            edge_rows = edge_rows.astype(np.int32, copy=False)
        if len(receiver_indices) < 2**31:
            edge_cols = edge_cols.astype(np.int32, copy=False)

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
            adjacency=csr_matrix((0, 0), dtype=np.int8),
            smoothing_operator=csr_matrix((0, 0), dtype=float),
            smoothed_opportunity=empty_f,
            accessible_cutoff=cutoff,
            smoothing_operator_f32=None,
            dense_inverse=None,
            bin_indptr=np.zeros(1, dtype=np.int64),
        )

    # Distance quantile bins matching reference local_geometry.py.
    cutpoints = np.unique(np.quantile(edge_dists, np.linspace(0.0, 1.0, int(n_distance_bins) + 1)))
    if cutpoints.size < 2:
        edge_bins = np.zeros(edge_dists.size, dtype=np.int16)
        n_bins = 1
    else:
        eb = np.searchsorted(cutpoints[1:-1], edge_dists, side="right")
        n_bins = int(eb.max()) + 1
        edge_bins = eb.astype(np.int16 if n_bins < 32767 else np.int32, copy=False)

    origin = np.minimum(s_coords.min(axis=0), r_coords.min(axis=0))
    s_bins = np.floor((s_coords - origin) / patch_scale).astype(np.int64)
    r_bins = np.floor((r_coords - origin) / patch_scale).astype(np.int64)
    max_bin_coord = int(max(s_bins.max(), r_bins.max()))
    min_bin_coord = int(min(s_bins.min(), r_bins.min()))
    if min_bin_coord >= 0 and max_bin_coord < 65536:
        # 1D uint64 bit-packing preserves exact lexicographic order of (s_x, s_y, r_x, r_y)
        # while running 10x+ faster and using 4x less RAM than 2D void-struct np.unique.
        s_pack = (s_bins[:, 0].astype(np.uint64) << np.uint64(48)) | (s_bins[:, 1].astype(np.uint64) << np.uint64(32))
        r_pack = (r_bins[:, 0].astype(np.uint64) << np.uint64(16)) | r_bins[:, 1].astype(np.uint64)
        packed = s_pack[edge_rows] | r_pack[edge_cols]
        uniq_packed, edge_to_node_raw = np.unique(packed, return_inverse=True)
        del packed
        node_keys = np.column_stack((
            (uniq_packed >> np.uint64(48)) & np.uint64(0xFFFF),
            (uniq_packed >> np.uint64(32)) & np.uint64(0xFFFF),
            (uniq_packed >> np.uint64(16)) & np.uint64(0xFFFF),
            uniq_packed & np.uint64(0xFFFF),
        )).astype(np.int64)
    else:
        raw_keys = np.column_stack((s_bins[edge_rows], r_bins[edge_cols]))
        node_keys, edge_to_node_raw = np.unique(raw_keys, axis=0, return_inverse=True)
        del raw_keys

    n_nodes = int(node_keys.shape[0])
    edge_to_node = edge_to_node_raw.astype(np.int32 if n_nodes < 2**31 else np.int64, copy=False)
    del edge_to_node_raw
    node_opportunity = np.bincount(edge_to_node, minlength=n_nodes).astype(float)

    # Group edges once by (edge_bins, edge_to_node) so test_b2 gets zero-copy contiguous
    # bin slices already sorted by node_id (enabling contiguous reduceat on dense bins).
    if n_nodes < 2**32 and n_bins < 2**31:
        grp_key = (edge_bins.astype(np.uint64) << np.uint64(32)) | edge_to_node.astype(np.uint64)
        grp_order = np.argsort(grp_key, kind="quicksort")
        del grp_key
    else:
        grp_order = np.lexsort((edge_to_node, edge_bins))
    edge_rows = edge_rows[grp_order]
    edge_cols = edge_cols[grp_order]
    edge_dists = edge_dists[grp_order]
    edge_bins = edge_bins[grp_order]
    edge_to_node = edge_to_node[grp_order]
    del grp_order
    bin_counts = np.bincount(edge_bins, minlength=n_bins).astype(np.int64)
    bin_indptr = np.empty(n_bins + 1, dtype=np.int64)
    bin_indptr[0] = 0
    np.cumsum(bin_counts, out=bin_indptr[1:])

    # 4D Chebyshev-1 adjacency on product-space patch lattice via C++ cKDTree (L_inf <= 1).
    if n_nodes > 1:
        nbr_pairs = cKDTree(node_keys.astype(np.float64)).query_pairs(r=1.01, p=np.inf, output_type="ndarray")
        if nbr_pairs.size:
            id_dtype = np.int32 if n_nodes < 2**31 else np.int64
            u_arr = nbr_pairs[:, 0].astype(id_dtype, copy=False)
            v_arr = nbr_pairs[:, 1].astype(id_dtype, copy=False)
        else:
            u_arr = np.empty(0, dtype=np.int32)
            v_arr = np.empty(0, dtype=np.int32)
    else:
        u_arr = np.empty(0, dtype=np.int32)
        v_arr = np.empty(0, dtype=np.int32)

    lam = float(smoothing_lambda)
    if u_arr.size:
        adj_rows = np.concatenate([u_arr, v_arr])
        adj_cols = np.concatenate([v_arr, u_arr])
        adj = csr_matrix((np.ones(adj_rows.size, dtype=np.int8), (adj_rows, adj_cols)), shape=(n_nodes, n_nodes))
        deg = np.bincount(adj_rows, minlength=n_nodes).astype(np.float64)
        inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-30)), 0.0)
        off_vals = (-lam) * inv_sqrt[adj_rows] * inv_sqrt[adj_cols]
        diag_idx = np.arange(n_nodes, dtype=adj_rows.dtype)
        diag_vals = np.full(n_nodes, 1.0 + lam, dtype=np.float64)
        op_rows = np.concatenate([adj_rows, diag_idx])
        op_cols = np.concatenate([adj_cols, diag_idx])
        op_vals = np.concatenate([off_vals, diag_vals])
        del adj_rows, adj_cols, off_vals, diag_idx, diag_vals
        smoothing_op = csr_matrix((op_vals, (op_rows, op_cols)), shape=(n_nodes, n_nodes))
        del op_rows, op_cols, op_vals
    else:
        adj = csr_matrix((n_nodes, n_nodes), dtype=np.int8)
        smoothing_op = sparse.eye(n_nodes, format="csr", dtype=np.float64)

    smoothing_op.sort_indices()
    dense_inv: Optional[np.ndarray] = None
    smoothing_op_f32: Optional[csr_matrix] = None
    if 0 < n_nodes <= 1500:
        dense_inv = np.ascontiguousarray(np.linalg.inv(smoothing_op.toarray()), dtype=np.float64)
        smoothed_opp = dense_inv @ node_opportunity
    else:
        # Share CSR indices & indptr with float64 operator so float32 view only allocates data.
        smoothing_op_f32 = csr_matrix(
            (smoothing_op.data.astype(np.float32), smoothing_op.indices, smoothing_op.indptr),
            shape=smoothing_op.shape,
            copy=False,
        )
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
        edge_to_node=edge_to_node,
        n_nodes=n_nodes,
        node_opportunity=node_opportunity,
        adjacency=adj,
        smoothing_operator=smoothing_op,
        smoothed_opportunity=np.asarray(smoothed_opp, dtype=float),
        accessible_cutoff=cutoff,
        smoothing_operator_f32=smoothing_op_f32,
        dense_inverse=dense_inv,
        bin_indptr=bin_indptr,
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
    "SpatialCoordInfo",
    "ProductGraphGeometry",
    "InterfaceGeometry",
    "resolve_spatial_coordinates",
    "validate_spatial_scale",
    "format_spatial_summary",
    "build_spatial_graph",
    "cg_solve",
    "cg_solve_batch",
    "compute_spatial_cost",
    "prepare_b2_geometry",
    "compute_pooled_field",
    "extract_interface",
    "point_to_interface_distance",
]
