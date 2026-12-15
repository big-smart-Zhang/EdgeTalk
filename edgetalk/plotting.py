"""Publication-grade PDF-first spatial and downstream visualizations for EdgeTalk."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm, TwoSlopeNorm, is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
import pandas as pd
from contourpy import contour_generator
from scipy import sparse
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label as nd_label
from scipy.stats import spearmanr

from .modalities import resolve_gene_names
from .pipeline import DirectionResult
from .spatial import (
    InterfaceGeometry,
    compute_pooled_field,
    extract_interface,
    resolve_spatial_coordinates,
)

# Consistent publication-ready palette (used only when adata.uns[f"{key}_colors"] is absent).
DEFAULT_PALETTE = [
    "#1B786E", "#A16288", "#3B6998", "#C84B31", "#E69F00",
    "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#7F8C8D",
    "#8E44AD", "#2E86AB", "#F39C12", "#27AE60", "#C0392B",
    "#16A085", "#7D6608", "#5D6D7E", "#E74C3C", "#2980B9",
]


def _apply_pub_style(ax: plt.Axes) -> None:
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8, labelsize=9)


def _save_outputs(
    fig: plt.Figure,
    output: Optional[str | Path] = None,
    *,
    save_path: Optional[str | Path] = None,
    save_png: bool = True,
    dpi: int = 210,
) -> Tuple[Optional[str], Optional[str]]:
    """Save editable TrueType PDF (and optional PNG preview when `output` stem is given)."""
    target = output if output is not None else save_path
    if target is None:
        return None, None
    p = Path(target)
    p.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        if p.suffix.lower() == ".pdf":
            pdf_path = p
            fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
            png_path = None
        elif p.suffix.lower() == ".png":
            png_path = p
            fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
            pdf_path = None
        else:
            pdf_path = p.with_suffix(".pdf")
            fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
            png_path = p.with_suffix(".png") if save_png else None
            if png_path is not None:
                fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    return (None if pdf_path is None else str(pdf_path)), (None if png_path is None else str(png_path))


def _resolve_adata_palette(
    adata: Any,
    key: str,
    categories: Sequence[str],
    palette: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Resolve cell-type colors, preferring explicit palette, then adata.uns[f'{key}_colors']."""
    if palette is not None:
        cmap = dict(palette)
        for i, c in enumerate(categories):
            cmap.setdefault(c, plt.cm.tab20.colors[i % 20])
        return cmap

    if adata is not None and key in adata.obs:
        col = adata.obs[key]
        stored = adata.uns.get(f"{key}_colors")
        if stored is not None:
            if isinstance(col.dtype, pd.CategoricalDtype) and len(stored) == len(col.cat.categories):
                return dict(zip([str(c) for c in col.cat.categories], list(stored)))
            uniq = list(pd.unique(col.dropna().astype(str)))
            if len(stored) >= len(uniq):
                return dict(zip(uniq, list(stored)[: len(uniq)]))
    return {c: plt.cm.tab20.colors[i % 20] for i, c in enumerate(categories)}


def _cluster_indices(adata: Any, clusters: Any, cluster_key: str) -> np.ndarray:
    if clusters is None:
        return np.arange(adata.n_obs, dtype=np.int64)
    labels = adata.obs[cluster_key].astype(str)
    wanted = [str(clusters)] if np.isscalar(clusters) else [str(x) for x in clusters]
    idx = np.flatnonzero(labels.isin(wanted).to_numpy())
    if idx.size == 0:
        raise ValueError(f"Requested cluster(s) {wanted!r} not found in adata.obs[{cluster_key!r}].")
    return idx.astype(np.int64)


def _feature_vector(adata: Any, feature: str, *, layer: Optional[str] = None) -> np.ndarray:
    names, _ = resolve_gene_names(adata, {str(feature)}, verbose=False)
    if feature not in names:
        raise KeyError(
            f"Gene/feature {feature!r} not found in adata.var_names or standard adata.var symbol columns "
            f"(var_names[:5]={list(adata.var_names[:5])}, var.columns={list(adata.var.columns)})."
        )
    idx = names.index(feature)
    col = adata.X[:, idx] if layer is None else adata.layers[layer][:, idx]
    return col.toarray().ravel().astype(np.float64) if sparse.issparse(col) else np.asarray(col, dtype=np.float64).ravel()


# ---------------------------------------------------------------------------
# Exact COAD/IS pooled-density context, two-region interface, and B2 contours
# ---------------------------------------------------------------------------


def _disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y) <= (r * r)


def _simplify_polygon(pts: np.ndarray, tolerance: float) -> np.ndarray:
    """Pure-NumPy Ramer-Douglas-Peucker polyline simplification (equivalent to skimage.approximate_polygon)."""
    if tolerance <= 0.0 or len(pts) < 4:
        return pts
    closed = np.allclose(pts[0], pts[-1])
    work = pts[:-1] if closed else pts

    def _rdp(arr: np.ndarray) -> np.ndarray:
        if len(arr) <= 2:
            return arr
        start, end = arr[0], arr[-1]
        vec = end - start
        norm2 = float(np.dot(vec, vec))
        if norm2 <= 1e-18:
            dists = np.linalg.norm(arr - start, axis=1)
        else:
            t = np.clip(np.dot(arr - start, vec) / norm2, 0.0, 1.0)
            proj = start + t[:, None] * vec
            dists = np.linalg.norm(arr - proj, axis=1)
        idx = int(np.argmax(dists))
        if dists[idx] > tolerance:
            left = _rdp(arr[: idx + 1])
            right = _rdp(arr[idx:])
            return np.vstack([left[:-1], right])
        return np.vstack([start, end])

    simp = _rdp(work)
    if closed and len(simp) >= 3:
        simp = np.vstack([simp, simp[0]])
    return simp


def _build_pooled_context(
    adata: Any,
    cells: np.ndarray,
    values: np.ndarray,
    *,
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
) -> SimpleNamespace:
    xy, resolved_key = resolve_spatial_coordinates(
        adata, spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel
    )
    step = float(grid_um)
    low = np.floor(xy.min(axis=0) / step) * step - 2.0 * step
    high = np.ceil(xy.max(axis=0) / step) * step + 2.0 * step
    xe = np.arange(low[0], high[0] + step, step)
    ye = np.arange(low[1], high[1] + step, step)
    field, valid, den = compute_pooled_field(
        xy[cells], values, xe, ye,
        sigma_um=sigma_um, grid_um=step, min_local_density=min_local_density, mask_mode=mask_mode,
    )
    return SimpleNamespace(
        coordinates=xy,
        xs=0.5 * (xe[:-1] + xe[1:]),
        ys=0.5 * (ye[:-1] + ye[1:]),
        extent=(float(xe[0]), float(xe[-1]), float(ye[0]), float(ye[-1])),
        field=field,
        valid_mask=valid,
        denominator=den,
        grid_um=step,
        sigma_um=float(sigma_um),
        min_local_density=float(min_local_density),
        mask_mode=mask_mode,
        spatial_key=resolved_key,
    )


def _attach_pair(ctx: SimpleNamespace, adata: Any, sender: str, receiver: str, cluster_key: str) -> None:
    ctx.source_ids = _cluster_indices(adata, sender, cluster_key)
    ctx.target_ids = _cluster_indices(adata, receiver, cluster_key)
    ctx.source_type = str(sender)
    ctx.target_type = str(receiver)


def _normalize_components(
    adata: Any,
    ctx: SimpleNamespace,
    component_source: Any,
    *,
    rank_by: str = "transport_mass",
    top_n: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """Normalize B2 components from DirectionResult list, saved B2 directory, or CSV table."""
    if component_source is None:
        return None
    xy = ctx.coordinates
    rows: List[Dict[str, Any]] = []
    edges: Dict[int, pd.DataFrame] = {}

    if isinstance(component_source, (list, tuple)):
        for ordinal, comp in enumerate(component_source, start=1):
            if float(comp.get("pvalue", 0.0)) > 0.05:
                continue
            s_obs = np.asarray(comp["sender_obs_indices"], dtype=np.int64)
            r_obs = np.asarray(comp["receiver_obs_indices"], dtype=np.int64)
            # Build participant edge table if edge_weights present, else uniform cell weights.
            if "edge_sender_local" in comp and "edge_receiver_local" in comp and "edge_weights" in comp and hasattr(ctx, "source_ids"):
                si = ctx.source_ids[np.asarray(comp["edge_sender_local"], dtype=np.int64)]
                ri = ctx.target_ids[np.asarray(comp["edge_receiver_local"], dtype=np.int64)]
                w = np.asarray(comp["edge_weights"], dtype=float)
            else:
                n = max(len(s_obs), len(r_obs))
                si = np.resize(s_obs, n)
                ri = np.resize(r_obs, n)
                w = np.full(n, float(comp.get("total_mass", 1.0)) / max(n, 1), dtype=float)
            pts = xy[np.unique(np.r_[s_obs, r_obs])]
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            pad = max(0.2 * float(np.max(hi - lo)), 40.0)
            orig_rank = int(comp.get("scan_rank", ordinal))
            rows.append({
                "original_rank": orig_rank,
                "original_label": f"C{orig_rank}",
                "transport_mass": float(comp.get("total_mass", w.sum())),
                "pvalue": float(comp.get("pvalue", 0.0)),
                "score": float(comp.get("statistic", comp.get("score", 0.0))),
                "n_nodes": int(comp.get("n_nodes", len(comp.get("node_ids", ())))),
                "xmin": float(lo[0] - pad), "xmax": float(hi[0] + pad),
                "ymin": float(lo[1] - pad), "ymax": float(hi[1] + pad),
            })
            edges[orig_rank] = pd.DataFrame({
                "sender_cell": si, "sender_x": xy[si, 0], "sender_y": xy[si, 1],
                "receiver_cell": ri, "receiver_x": xy[ri, 0], "receiver_y": xy[ri, 1],
                "transport": w,
            })
    elif isinstance(component_source, (str, Path)):
        src = Path(component_source)
        if src.is_dir():
            report = json.loads((src / "complete.json").read_text())
            for ordinal, item in enumerate(report.get("components", []), start=1):
                if float(item.get("pvalue", 0.0)) > 0.05:
                    continue
                # Support both release `component_01.npz` / `file` and frozen `component_0001.npz`.
                candidates = []
                if "file" in item:
                    candidates.append(src / item["file"])
                rank_val = int(item.get("scan_rank", ordinal))
                candidates.extend([
                    src / f"component_{rank_val:02d}.npz",
                    src / f"component_{ordinal:04d}.npz",
                    src / f"component_{rank_val:04d}.npz",
                ])
                npz_path = next((p for p in candidates if p.is_file()), None)
                if npz_path is None:
                    raise FileNotFoundError(f"Component NPZ not found for rank {rank_val} in {src}")
                with np.load(npz_path, allow_pickle=False) as f:
                    if "sender_obs" in f and "receiver_obs" in f and "transport" in f:
                        si, ri, w = f["sender_obs"].astype(np.int64), f["receiver_obs"].astype(np.int64), f["transport"].astype(float)
                        n_nodes = int(len(f["nodes"])) if "nodes" in f else 0
                    else:
                        s_loc = f["edge_sender_local"].astype(np.int64)
                        r_loc = f["edge_receiver_local"].astype(np.int64)
                        w = f["edge_weights"].astype(float)
                        si = ctx.source_ids[s_loc]
                        ri = ctx.target_ids[r_loc]
                        n_nodes = int(len(f["node_ids"])) if "node_ids" in f else 0
                pts = xy[np.unique(np.r_[si, ri])]
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                pad = max(0.2 * float(np.max(hi - lo)), 40.0)
                rows.append({
                    "original_rank": ordinal,
                    "original_label": f"C{ordinal}",
                    "transport_mass": float(w.sum()),
                    "pvalue": float(item.get("pvalue", 0.0)),
                    "score": float(item.get("score", item.get("statistic", 0.0))),
                    "n_nodes": n_nodes,
                    "xmin": float(lo[0] - pad), "xmax": float(hi[0] + pad),
                    "ymin": float(lo[1] - pad), "ymax": float(hi[1] + pad),
                })
                edges[ordinal] = pd.DataFrame({
                    "sender_cell": si, "sender_x": xy[si, 0], "sender_y": xy[si, 1],
                    "receiver_cell": ri, "receiver_x": xy[ri, 0], "receiver_y": xy[ri, 1],
                    "transport": w,
                })
        else:
            d = pd.read_csv(src)
            d = d.loc[(d["pvalue"] <= 0.05) & (d["n_nodes"] > 0)].copy()
            d = d.rename(columns={"rank": "original_rank"})
            d["original_label"] = "C" + d["original_rank"].astype(str)
            d["xmin"] = d["box_x0"]
            d["xmax"] = d["box_x0"] + d["box_width"]
            d["ymin"] = d["box_y0"]
            d["ymax"] = d["box_y0"] + d["box_height"]
            rows = d.to_dict(orient="records")
    else:
        raise TypeError("component_table must be a B2 directory, component list, or CSV path.")

    if not rows:
        return None
    table = pd.DataFrame(rows)
    if rank_by == "transport_mass":
        table = table.sort_values(["transport_mass", "original_rank"], ascending=[False, True], kind="stable")
    elif rank_by == "original":
        table = table.sort_values("original_rank", kind="stable")
    elif rank_by in table.columns:
        table = table.sort_values([rank_by, "original_rank"], ascending=[False, True], kind="stable")
    table = table.reset_index(drop=True)
    table.insert(0, "new_rank", np.arange(1, len(table) + 1))
    table["new_label"] = "C" + table["new_rank"].astype(str)
    if edges:
        table.attrs["edge_tables"] = edges
    if top_n is not None:
        table = table.iloc[: int(top_n)].copy()
        if edges:
            table.attrs["edge_tables"] = edges
    return table


def _clip_interface_near_components(
    paths: Sequence[np.ndarray],
    boxes: Optional[pd.DataFrame],
    *,
    padding_um: float = 120.0,
    min_length_um: float = 180.0,
    max_segments: int = 24,
) -> List[np.ndarray]:
    if boxes is None or len(boxes) == 0:
        return []
    bounds = np.stack([
        boxes["xmin"].to_numpy(float) - padding_um,
        boxes["xmax"].to_numpy(float) + padding_um,
        boxes["ymin"].to_numpy(float) - padding_um,
        boxes["ymax"].to_numpy(float) + padding_um,
    ], axis=1)
    segs: List[Tuple[float, np.ndarray]] = []
    for pth in paths:
        arr = np.asarray(pth, dtype=float)
        if len(arr) < 3:
            continue
        inc = np.zeros(len(arr), dtype=bool)
        for xlo, xhi, ylo, yhi in bounds:
            inc |= (arr[:, 0] >= xlo) & (arr[:, 0] <= xhi) & (arr[:, 1] >= ylo) & (arr[:, 1] <= yhi)
        edges = np.diff(np.r_[False, inc, False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if b - a < 3:
                continue
            part = arr[a:b]
            length = float(np.linalg.norm(np.diff(part, axis=0), axis=1).sum())
            if length >= min_length_um:
                segs.append((length, part))
    segs.sort(key=lambda z: -z[0])
    return [xy for _, xy in segs[:max_segments]]


def _draw_interface_with_halo(
    ax: plt.Axes,
    adata: Any,
    ctx: SimpleNamespace,
    *,
    cluster_key: str,
    interface: Optional[InterfaceGeometry] = None,
    components: Optional[pd.DataFrame] = None,
    scope: str = "all",
    sigma_um: float = 20.0,
    max_gap_um: float = 60.0,
    min_length_um: float = 65.0,
    color: str = "#334155",
    linewidth: float = 0.7,
    halo_color: str = "white",
    halo_linewidth: float = 1.55,
    alpha: float = 0.76,
    halo_alpha: float = 0.75,
) -> InterfaceGeometry:
    if interface is None:
        interface = extract_interface(
            ctx.coordinates,
            adata.obs[cluster_key].astype(str).to_numpy(),
            ctx.source_type,
            ctx.target_type,
            grid_um=ctx.grid_um,
            sigma_um=sigma_um,
            max_gap_um=max_gap_um,
            min_length_um=min_length_um,
        )
    paths = (
        _clip_interface_near_components(interface.contours, components)
        if (scope == "components" and components is not None)
        else list(interface.contours)
    )
    if paths:
        lc = LineCollection(paths, colors=color, linewidths=linewidth, alpha=alpha, zorder=6)
        lc.set_path_effects([
            pe.Stroke(linewidth=halo_linewidth, foreground=halo_color, alpha=halo_alpha),
            pe.Normal(),
        ])
        ax.add_collection(lc)
    return interface


def _draw_component_overlay(
    ax: plt.Axes,
    ctx: SimpleNamespace,
    components: Optional[pd.DataFrame],
    *,
    style: str = "contour",
    weight: str = "density",
    edge_dir: Optional[str | Path] = None,
    contour_sigma_um: float = 55.0,
    contour_grid_um: float = 10.0,
    contour_mass_fraction: float = 0.85,
    closing_um: float = 85.0,
    edge_sigma_um: float = 35.0,
    min_island_fraction: float = 0.045,
    max_islands: int = 2,
    min_path_length_um: float = 120.0,
    simplify_um: float = 17.0,
    linewidth: float = 1.15,
    halo_width: float = 2.4,
    halo_color: str = "white",
    linestyle: Any = (0, (3, 2.5)),
    inline_labels: bool = False,
    halo_alpha: Optional[float] = None,
    color: Optional[str] = None,
) -> Tuple[List[Line2D], List[Dict[str, Any]]]:
    """Draw exact COAD/IS smooth closed B2 component contours (or boxes) with crisp halo."""
    if components is None or len(components) == 0:
        return [], []
    if color is not None and not is_color_like(color):
        raise ValueError(f"Invalid component_color: {color!r}")

    if style == "contour":
        x0, x1, y0, y1 = ctx.extent
        step = float(contour_grid_um)
        xe = np.arange(np.floor(x0 / step) * step, np.ceil(x1 / step) * step + 1.5 * step, step)
        ye = np.arange(np.floor(y0 / step) * step, np.ceil(y1 / step) * step + 1.5 * step, step)
        xc = 0.5 * (xe[:-1] + xe[1:])
        yc = 0.5 * (ye[:-1] + ye[1:])
        xi = np.clip(np.searchsorted(ctx.xs, xc), 0, len(ctx.xs) - 1)
        yi = np.clip(np.searchsorted(ctx.ys, yc), 0, len(ctx.ys) - 1)
        allowed = np.asarray(ctx.valid_mask, dtype=bool)[np.ix_(yi, xi)]
        allowed[(yc < ctx.ys[0]) | (yc > ctx.ys[-1]), :] = False
        allowed[:, (xc < ctx.xs[0]) | (xc > ctx.xs[-1])] = False

    palette = plt.cm.tab10.colors if len(components) <= 10 else plt.cm.tab20.colors
    handles: List[Line2D] = []
    details: List[Dict[str, Any]] = []

    for r in components.to_dict(orient="records"):
        rank = int(r["new_rank"])
        c_col = palette[(rank - 1) % len(palette)] if color is None else color
        if style == "box":
            patch = Rectangle(
                (r["xmin"], r["ymin"]), r["xmax"] - r["xmin"], r["ymax"] - r["ymin"],
                fill=False, ec=c_col, lw=linewidth, linestyle=linestyle, zorder=10,
            )
            patch.set_path_effects([
                pe.Stroke(linewidth=halo_width, foreground=halo_color, alpha=(0.97 if halo_alpha is None else halo_alpha)),
                pe.Normal(),
            ])
            ax.add_patch(patch)
            n_paths = 1
        else:
            if "edge_tables" in components.attrs:
                df_e = components.attrs["edge_tables"][int(r["original_rank"])]
            elif edge_dir is not None:
                df_e = pd.read_csv(Path(edge_dir) / f"component_{int(r['original_rank']):02d}_edges.csv.gz")
            else:
                raise ValueError("component_style='contour' requires B2 edge tables or component_edges_dir.")

            srcs = []
            for role in ("sender", "receiver"):
                z = df_e.groupby([f"{role}_cell", f"{role}_x", f"{role}_y"], sort=False)["transport"].sum().reset_index()
                z.columns = ["cell", "x", "y", "weight"]
                srcs.append(z)
            pts = pd.concat(srcs, ignore_index=True)
            if pts["cell"].duplicated().any():
                pts = pts.groupby(["cell", "x", "y"], as_index=False)["weight"].sum()
            w_arr = np.ones(len(pts), dtype=float) if weight == "density" else pts["weight"].to_numpy(float)
            xy_pts = pts[["x", "y"]].to_numpy(float)

            field = np.histogram2d(xy_pts[:, 1], xy_pts[:, 0], bins=(ye, xe), weights=w_arr)[0]
            field = gaussian_filter(field, sigma=float(contour_sigma_um) / step, mode="constant", truncate=4)
            field[~allowed] = 0.0
            vals = field[field > 0]
            n_paths = 0
            if vals.size > 0:
                desc = np.sort(vals)[::-1]
                cum = np.cumsum(desc)
                ix = min(int(np.searchsorted(cum, float(contour_mass_fraction) * cum[-1])), len(desc) - 1)
                binary = field >= float(desc[ix])
                binary = binary_closing(binary, structure=_disk(int(round(float(closing_um) / step))), border_value=0)
                binary = binary_fill_holes(binary)
                lbl, n_lbl = nd_label(binary, structure=np.ones((3, 3), dtype=np.uint8))
                if n_lbl > 0:
                    strength = np.bincount(lbl.ravel(), weights=field.ravel(), minlength=n_lbl + 1)
                    strength[0] = 0.0
                    order = np.argsort(-strength[1:]) + 1
                    keep = [int(j) for j in order if strength[j] >= float(min_island_fraction) * float(field.sum())][: int(max_islands)]
                    if not keep:
                        keep = [int(order[0])]
                    comb = binary_fill_holes(np.isin(lbl, keep))
                    surface = gaussian_filter(comb.astype(np.float32), sigma=float(edge_sigma_um) / step, mode="constant", truncate=4)
                    cg = contour_generator(x=xc, y=yc, z=surface, name="serial", line_type="Separate")
                    paths = []
                    for line in cg.lines(0.5):
                        if len(line) < 4:
                            continue
                        arr = np.asarray(line, dtype=float)
                        if np.linalg.norm(arr[0] - arr[-1]) > 1.5 * step:
                            continue
                        arr[-1] = arr[0]
                        if simplify_um > 0:
                            arr = _simplify_polygon(arr, float(simplify_um))
                        if len(arr) < 4:
                            continue
                        perim = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum())
                        if perim >= float(min_path_length_um):
                            paths.append((perim, arr))
                    paths.sort(key=lambda z: -z[0])
                    for _, pts_c in paths:
                        ln, = ax.plot(
                            pts_c[:, 0], pts_c[:, 1],
                            color=c_col, lw=linewidth, ls=linestyle, zorder=10,
                            solid_capstyle="round", dash_capstyle="round",
                        )
                        ln.set_path_effects([
                            pe.Stroke(linewidth=halo_width, foreground=halo_color, alpha=(0.96 if halo_alpha is None else halo_alpha)),
                            pe.Normal(),
                        ])
                    n_paths = len(paths)

        if inline_labels:
            ax.text(r["xmin"], r["ymin"], r["new_label"], color=c_col, fontsize=9, weight="bold", zorder=12)
        h = Line2D([], [], color=c_col, lw=linewidth + 0.3, linestyle=linestyle)
        h.set_path_effects([
            pe.Stroke(linewidth=halo_width + 0.4, foreground=halo_color, alpha=(0.98 if halo_alpha is None else halo_alpha)),
            pe.Normal(),
        ])
        handles.append(h)
        details.append({"label": r["new_label"], "original_rank": int(r["original_rank"]), "transport_mass": float(r["transport_mass"]), "n_paths": n_paths})
    return handles, details


def _positive_vmax(field: np.ma.MaskedArray, quantile: float = 0.997) -> float:
    d = np.ma.asarray(field).compressed()
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.quantile(d, quantile)) if d.size else 1.0


def _setup_spatial_axes(ax: plt.Axes, ctx: SimpleNamespace, *, invert_y: bool = True) -> None:
    ax.grid(False, which="both", axis="both")
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("white")
    ax.set_xlim(ctx.extent[0], ctx.extent[1])
    if invert_y:
        ax.set_ylim(ctx.extent[3], ctx.extent[2])
    else:
        ax.set_ylim(ctx.extent[2], ctx.extent[3])
    ax.set_xlabel("Spatial x (µm)")
    ax.set_ylabel("Spatial y (µm)")


def _render_smoothed_field(
    adata: Any,
    ctx: SimpleNamespace,
    *,
    title: str,
    cbar_label: str,
    signed: bool = False,
    cmap: Optional[str] = None,
    gamma: float = 0.58,
    color_limits: Optional[Tuple[float, float]] = None,
    component_table: Any = None,
    component_edges_dir: Optional[str | Path] = None,
    component_top_n: Optional[int] = None,
    component_style: str = "contour",
    rank_by: str = "transport_mass",
    component_options: Optional[Mapping[str, Any]] = None,
    component_color: Optional[str] = None,
    interface: Optional[InterfaceGeometry] = None,
    interface_pair: Optional[Tuple[str, str]] = None,
    cluster_key: str = "annotation",
    boundary: bool = False,
    boundary_scope: Optional[str] = None,
    boundary_sigma_um: float = 20.0,
    boundary_max_gap_um: float = 60.0,
    boundary_min_length_um: float = 65.0,
    boundary_color: str = "#334155",
    boundary_linewidth: float = 0.7,
    boundary_halo_color: str = "white",
    boundary_halo_linewidth: float = 1.55,
    boundary_alpha: float = 0.76,
    boundary_halo_alpha: float = 0.75,
    invert_y: bool = True,
    figsize: Tuple[float, float] = (12.0, 9.0),
    ax: Optional[plt.Axes] = None,
    output: Optional[str | Path] = None,
    save_path: Optional[str | Path] = None,
    save_png: bool = True,
) -> Dict[str, Any]:
    if interface_pair is not None:
        _attach_pair(ctx, adata, interface_pair[0], interface_pair[1], cluster_key)
    components = _normalize_components(adata, ctx, component_table, rank_by=rank_by, top_n=component_top_n)
    vals = ctx.field.compressed()
    if not vals.size:
        raise ValueError("No populated grid pixels with the current sigma_um / grid_um / min_local_density settings.")
    resolved_scope = boundary_scope or ("components" if components is not None else "all")

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    _setup_spatial_axes(ax, ctx, invert_y=invert_y)

    interp = "nearest" if ctx.mask_mode == "occupied_grid" else "bilinear"
    if signed:
        limit = max(float(np.quantile(np.abs(vals), 0.99)), 1e-8)
        cm = plt.colormaps[cmap or "RdBu_r"].copy()
        cm.set_bad((1, 1, 1, 0))
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit) if color_limits is None else TwoSlopeNorm(vmin=color_limits[0], vcenter=0.0, vmax=color_limits[1])
        im = ax.imshow(ctx.field, origin="lower", extent=ctx.extent, cmap=cm, norm=norm, interpolation=interp, zorder=1)
    else:
        vmax = _positive_vmax(ctx.field) if color_limits is None else float(color_limits[1])
        vmin = 0.0 if color_limits is None else float(color_limits[0])
        cm = plt.colormaps[cmap or "RdYlGn_r"].copy()
        cm.set_bad((1, 1, 1, 0))
        norm = PowerNorm(gamma=float(gamma), vmin=vmin, vmax=max(vmax, 1e-12), clip=True)
        im = ax.imshow(ctx.field, origin="lower", extent=ctx.extent, cmap=cm, norm=norm, interpolation=interp, zorder=1)

    drawn_interface = None
    if boundary or interface is not None:
        drawn_interface = _draw_interface_with_halo(
            ax, adata, ctx, cluster_key=cluster_key, interface=interface,
            components=components, scope=resolved_scope,
            sigma_um=boundary_sigma_um, max_gap_um=boundary_max_gap_um, min_length_um=boundary_min_length_um,
            color=boundary_color, linewidth=boundary_linewidth,
            halo_color=boundary_halo_color, halo_linewidth=boundary_halo_linewidth,
            alpha=boundary_alpha, halo_alpha=boundary_halo_alpha,
        )

    overlay_opts = dict(component_options or {})
    if component_color is not None:
        overlay_opts["color"] = component_color
    details: List[Dict[str, Any]] = []
    if components is not None:
        # Preserve sender+receiver pooled tissue mask for component contours even when plotting receiver-only modules.
        from copy import copy
        overlay_ctx = copy(ctx)
        if hasattr(ctx, "source_ids") and hasattr(ctx, "target_ids"):
            pooled = np.r_[ctx.source_ids, ctx.target_ids]
            overlay_ctx.valid_mask = _build_pooled_context(
                adata, pooled, np.zeros(len(pooled)),
                spatial_key=ctx.spatial_key, sigma_um=ctx.sigma_um, grid_um=ctx.grid_um,
                min_local_density=ctx.min_local_density, mask_mode=ctx.mask_mode,
            ).valid_mask
        handles, details = _draw_component_overlay(
            ax, overlay_ctx, components, style=component_style, edge_dir=component_edges_dir, **overlay_opts
        )
        ax.legend(
            handles, components["new_label"].tolist(), title="Components",
            loc="upper left", bbox_to_anchor=(1.18, 1.0), frameon=False,
            ncol=2 if len(handles) > 18 else 1,
        )

    fig.colorbar(im, ax=ax, shrink=0.66, pad=0.02, label=cbar_label)
    ax.set_title(title)
    pdf_p, png_p = _save_outputs(fig, output=output, save_path=save_path, save_png=save_png)
    meta = {
        "title": title, "label": cbar_label, "sigma_um": ctx.sigma_um, "grid_um": ctx.grid_um,
        "min_local_density": ctx.min_local_density, "mask_mode": ctx.mask_mode,
        "boundary": bool(boundary or interface is not None), "boundary_scope": resolved_scope,
        "component_details": details, "signed": signed,
    }
    if output is not None and Path(output).suffix == "":
        Path(output).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    if created and (pdf_p or png_p):
        plt.close(fig)
    return {
        "pdf": pdf_p, "png": png_p, "fig": fig, "ax": ax,
        "field": ctx.field, "context": ctx, "components": components,
        "interface": drawn_interface, "metadata": meta,
    }


# ---------------------------------------------------------------------------
# 1. Communication smoothed hotspot map (COAD nb09 / IS / Ovarian H2O2 style)
# ---------------------------------------------------------------------------


def plot_lr_hotspot(
    adata: Any,
    ligand: str,
    receptor: str,
    *,
    sender: Optional[str] = None,
    receiver: Optional[str] = None,
    direction_result: Optional[DirectionResult] = None,
    transport: Any = None,
    transport_sender_ids: Optional[Sequence[str]] = None,
    transport_receiver_ids: Optional[Sequence[str]] = None,
    cluster_key: str = "annotation",
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
    component_table: Any = None,
    component_style: str = "contour",
    component_top_n: Optional[int] = None,
    rank_by: str = "transport_mass",
    component_color: Optional[str] = None,
    component_options: Optional[Mapping[str, Any]] = None,
    show_b2_contours: bool = True,
    boundary: bool = False,
    interface: Optional[InterfaceGeometry] = None,
    boundary_scope: Optional[str] = "all",
    boundary_sigma_um: float = 20.0,
    boundary_max_gap_um: float = 60.0,
    boundary_min_length_um: float = 65.0,
    boundary_color: str = "#334155",
    boundary_linewidth: float = 0.7,
    boundary_halo_color: str = "white",
    boundary_halo_linewidth: float = 1.55,
    boundary_alpha: float = 0.76,
    boundary_halo_alpha: float = 0.75,
    arrows: bool = False,
    cmap: str = "RdYlGn_r",
    gamma: float = 0.58,
    color_limits: Optional[Tuple[float, float]] = None,
    invert_y: bool = True,
    title: Optional[str] = None,
    cbar_label: str = "Gaussian mean per-cell raw OT mass",
    figsize: Tuple[float, float] = (12.0, 9.0),
    ax: Optional[plt.Axes] = None,
    output: Optional[str | Path] = None,
    save_path: Optional[str | Path] = None,
    save_png: bool = True,
) -> Dict[str, Any]:
    """Plot Gaussian pooled-mean OT communication hotspot map matching COAD nb09 / IS / Ovarian."""
    del arrows  # Accepted for signature parity with COAD nb09 / IS scripts.
    if direction_result is not None:
        sender = sender or direction_result.sender_cluster
        receiver = receiver or direction_result.receiver_cluster
        if transport is None:
            transport = direction_result.transport_matrices[(str(ligand), str(receptor))]
        si = direction_result.sender_obs_indices
        ri = direction_result.receiver_obs_indices
        if component_table is None and show_b2_contours:
            b2 = direction_result.b2_results.get((str(ligand), str(receptor)))
            if b2 and b2.get("components"):
                component_table = b2["components"]
    else:
        if sender is None or receiver is None:
            raise ValueError("Provide either direction_result or explicit sender and receiver.")
        si = _cluster_indices(adata, sender, cluster_key)
        ri = _cluster_indices(adata, receiver, cluster_key)
        if transport is None:
            raise ValueError("Provide transport (CSR matrix or .npz path) or direction_result.")
        if transport_sender_ids is not None:
            if not np.array_equal(np.asarray(transport_sender_ids, dtype=str), np.asarray(adata.obs_names[si], dtype=str)):
                raise ValueError("transport_sender_ids do not match sender cluster observation order.")
        if transport_receiver_ids is not None:
            if not np.array_equal(np.asarray(transport_receiver_ids, dtype=str), np.asarray(adata.obs_names[ri], dtype=str)):
                raise ValueError("transport_receiver_ids do not match receiver cluster observation order.")

    mat = sparse.load_npz(transport) if isinstance(transport, (str, Path)) else transport
    mat = sparse.csr_matrix(mat)
    if mat.shape != (len(si), len(ri)):
        raise ValueError(f"Transport shape {mat.shape} != ({len(si)}, {len(ri)}).")

    sm = np.asarray(mat.sum(axis=1)).ravel()
    rm = np.asarray(mat.sum(axis=0)).ravel()
    ctx = _build_pooled_context(
        adata, np.r_[si, ri], np.r_[sm, rm],
        spatial_key=spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel,
        sigma_um=sigma_um, grid_um=grid_um,
        min_local_density=min_local_density, mask_mode=mask_mode,
    )
    ctx.source_ids, ctx.target_ids = si, ri
    ctx.source_type, ctx.target_type = str(sender), str(receiver)
    return _render_smoothed_field(
        adata, ctx,
        title=title or f"{sender} → {receiver} | {ligand}–{receptor}",
        cbar_label=cbar_label, signed=False, cmap=cmap, gamma=gamma, color_limits=color_limits,
        component_table=component_table, component_style=component_style,
        component_top_n=component_top_n, rank_by=rank_by,
        component_options=component_options, component_color=component_color,
        interface=interface, cluster_key=cluster_key, boundary=boundary,
        boundary_scope=boundary_scope, boundary_sigma_um=boundary_sigma_um,
        boundary_max_gap_um=boundary_max_gap_um, boundary_min_length_um=boundary_min_length_um,
        boundary_color=boundary_color, boundary_linewidth=boundary_linewidth,
        boundary_halo_color=boundary_halo_color, boundary_halo_linewidth=boundary_halo_linewidth,
        boundary_alpha=boundary_alpha, boundary_halo_alpha=boundary_halo_alpha,
        invert_y=invert_y, figsize=figsize, ax=ax, output=output, save_path=save_path, save_png=save_png,
    )


def plot_communication_hotspot(
    adata: Any,
    direction_result: DirectionResult,
    sender_feature: str,
    receiver_feature: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Unified alias for plot_lr_hotspot accepting a DirectionResult directly."""
    return plot_lr_hotspot(adata, sender_feature, receiver_feature, direction_result=direction_result, **kwargs)


# ---------------------------------------------------------------------------
# 2. Single-gene and module-score smoothed hotspot maps (COAD nb09 / IS style)
# ---------------------------------------------------------------------------


def plot_module_hotspot(
    adata: Any,
    score: str | pd.Series | np.ndarray,
    *,
    clusters: Any = None,
    cluster_key: str = "annotation",
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
    interface_pair: Optional[Tuple[str, str]] = None,
    cmap: str = "RdBu_r",
    title: Optional[str] = None,
    cbar_label: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Plot signed diverging Gaussian module-score hotspot map matching COAD nb09."""
    if isinstance(score, str):
        label, vals = score, pd.to_numeric(adata.obs[score], errors="coerce").to_numpy(dtype=float)
    elif isinstance(score, pd.Series):
        label, vals = str(score.name or "module score"), score.reindex(adata.obs_names).to_numpy(dtype=float)
    else:
        label, vals = "module score", np.asarray(score, dtype=float).ravel()

    idx = _cluster_indices(adata, clusters, cluster_key)
    sel_vals = vals[idx]
    ok = np.isfinite(sel_vals)
    idx, sel_vals = idx[ok], sel_vals[ok]
    ctx = _build_pooled_context(
        adata, idx, sel_vals, spatial_key=spatial_key,
        spatial_unit=spatial_unit, um_per_pixel=um_per_pixel,
        sigma_um=sigma_um, grid_um=grid_um, min_local_density=min_local_density, mask_mode=mask_mode,
    )
    return _render_smoothed_field(
        adata, ctx,
        title=title or f"{label} | Gaussian module score",
        cbar_label=cbar_label or label,
        signed=True, cmap=cmap, interface_pair=interface_pair, cluster_key=cluster_key, **kwargs,
    )


def plot_gene_hotspot(
    adata: Any,
    gene: str,
    *,
    clusters: Any = None,
    cluster_key: str = "annotation",
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    layer: Optional[str] = None,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
    interface_pair: Optional[Tuple[str, str]] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "RdYlGn_r",
    title: Optional[str] = None,
    cbar_label: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Plot nonnegative Gaussian single-gene expression hotspot map."""
    idx = _cluster_indices(adata, clusters, cluster_key)
    vals = _feature_vector(adata, gene, layer=layer)[idx]
    ctx = _build_pooled_context(
        adata, idx, vals, spatial_key=spatial_key,
        spatial_unit=spatial_unit, um_per_pixel=um_per_pixel,
        sigma_um=sigma_um, grid_um=grid_um, min_local_density=min_local_density, mask_mode=mask_mode,
    )
    color_limits = None
    if vmin is not None or vmax is not None:
        lo = 0.0 if vmin is None else float(vmin)
        hi = max(_positive_vmax(ctx.field), 1e-12) if vmax is None else float(vmax)
        color_limits = (lo, hi)
    return _render_smoothed_field(
        adata, ctx,
        title=title or f"{gene} | Gaussian expression",
        cbar_label=cbar_label or f"{gene} ({layer or 'X'})",
        signed=False, cmap=cmap, color_limits=color_limits,
        interface_pair=interface_pair, cluster_key=cluster_key, **kwargs,
    )


def plot_feature_hotspot(
    adata: Any,
    feature: str | pd.Series | np.ndarray,
    *,
    signed: Optional[bool] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Unified dispatcher for plot_gene_hotspot (nonnegative) and plot_module_hotspot (signed)."""
    if isinstance(feature, str) and not signed:
        if feature in adata.var_names:
            return plot_gene_hotspot(adata, feature, **kwargs)
        if feature not in adata.obs:
            resolved, _ = resolve_gene_names(adata, {feature}, verbose=False)
            if feature in resolved:
                return plot_gene_hotspot(adata, feature, **kwargs)
    return plot_module_hotspot(adata, feature, **kwargs)


# ---------------------------------------------------------------------------
# 3. Spatial cell-type distribution sharing exact interface & B2 contours
# ---------------------------------------------------------------------------


def plot_cluster_interface(
    adata: Any,
    sender: Optional[str] = None,
    receiver: Optional[str] = None,
    *,
    cluster_key: str,
    color_key: Optional[str] = None,
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    palette: Optional[Mapping[str, str]] = None,
    show_all_cells: bool = False,
    sigma_um: float = 20.0,
    grid_um: float = 10.0,
    min_local_density: float = 0.02,
    mask_mode: str = "pooled_density",
    interface: Optional[InterfaceGeometry] = None,
    boundary: bool = True,
    boundary_scope: str = "all",
    boundary_sigma_um: float = 20.0,
    boundary_max_gap_um: float = 60.0,
    boundary_min_length_um: float = 65.0,
    boundary_color: str = "#334155",
    boundary_linewidth: float = 0.7,
    boundary_halo_color: str = "white",
    boundary_halo_linewidth: float = 1.55,
    boundary_alpha: float = 0.76,
    boundary_halo_alpha: float = 0.75,
    show_components: bool = False,
    component_table: Any = None,
    direction_result: Optional[DirectionResult] = None,
    ligand: Optional[str] = None,
    receptor: Optional[str] = None,
    component_top_n: Optional[int] = None,
    rank_by: str = "transport_mass",
    component_style: str = "contour",
    component_edges_dir: Optional[str | Path] = None,
    component_options: Optional[Mapping[str, Any]] = None,
    component_color: Optional[str] = None,
    point_size: float = 2.0,
    point_alpha: float = 0.85,
    invert_y: bool = True,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (12.0, 9.0),
    ax: Optional[plt.Axes] = None,
    output: Optional[str | Path] = None,
    save_path: Optional[str | Path] = None,
    save_png: bool = True,
) -> Dict[str, Any]:
    """Plot spatial cell types (preferring adata.uns colors) with identical interface & B2 contours."""
    if direction_result is not None:
        sender = sender or direction_result.sender_cluster
        receiver = receiver or direction_result.receiver_cluster
        if component_table is None and ligand and receptor:
            b2 = direction_result.b2_results.get((str(ligand), str(receptor)))
            if b2 and b2.get("components"):
                component_table = b2["components"]
                show_components = True

    if show_all_cells or sender is None or receiver is None:
        cells = np.arange(adata.n_obs, dtype=np.int64)
    else:
        si = _cluster_indices(adata, sender, cluster_key)
        ri = _cluster_indices(adata, receiver, cluster_key)
        cells = np.r_[si, ri]

    ctx = _build_pooled_context(
        adata, cells, np.zeros(len(cells)),
        spatial_key=spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel,
        sigma_um=sigma_um, grid_um=grid_um,
        min_local_density=min_local_density, mask_mode=mask_mode,
    )
    if sender is not None and receiver is not None:
        _attach_pair(ctx, adata, sender, receiver, cluster_key)

    components = None
    if show_components or component_table is not None:
        components = _normalize_components(adata, ctx, component_table, rank_by=rank_by, top_n=component_top_n)

    key = cluster_key if color_key is None else color_key
    labels = adata.obs[key].iloc[cells]
    cats_all = list(labels.cat.categories) if isinstance(labels.dtype, pd.CategoricalDtype) else list(pd.unique(labels.dropna()))
    categories = [str(c) for c in cats_all if labels.astype(str).eq(str(c)).any()]
    color_map = _resolve_adata_palette(adata, key, categories, palette=palette)

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    _setup_spatial_axes(ax, ctx, invert_y=invert_y)

    display_xy = ctx.coordinates[cells]
    missing = labels.isna().to_numpy()
    if missing.any():
        ax.scatter(display_xy[missing, 0], display_xy[missing, 1], s=point_size, c="#d1d5db", alpha=point_alpha, linewidths=0, rasterized=True, label="Unassigned")
    lab_str = labels.astype(str)
    for cat in categories:
        m = lab_str.eq(cat).to_numpy()
        ax.scatter(display_xy[m, 0], display_xy[m, 1], s=point_size, color=color_map[cat], alpha=point_alpha, linewidths=0, rasterized=True, label=cat, zorder=2)

    drawn_iface = None
    if (boundary or interface is not None) and (interface is not None or (sender is not None and receiver is not None)):
        drawn_iface = _draw_interface_with_halo(
            ax, adata, ctx, cluster_key=cluster_key, interface=interface,
            components=components, scope=boundary_scope,
            sigma_um=boundary_sigma_um, max_gap_um=boundary_max_gap_um, min_length_um=boundary_min_length_um,
            color=boundary_color, linewidth=boundary_linewidth,
            halo_color=boundary_halo_color, halo_linewidth=boundary_halo_linewidth,
            alpha=boundary_alpha, halo_alpha=boundary_halo_alpha,
        )

    comp_handles, comp_details = [], []
    if components is not None:
        overlay_opts = dict(component_options or {})
        if component_color is not None:
            overlay_opts["color"] = component_color
        overlay_ctx = ctx
        if hasattr(ctx, "source_ids") and hasattr(ctx, "target_ids") and show_all_cells:
            pooled = np.r_[ctx.source_ids, ctx.target_ids]
            overlay_ctx = _build_pooled_context(
                adata, pooled, np.zeros(len(pooled)),
                spatial_key=ctx.spatial_key, sigma_um=sigma_um, grid_um=grid_um,
                min_local_density=min_local_density, mask_mode=mask_mode,
            )
        comp_handles, comp_details = _draw_component_overlay(
            ax, overlay_ctx, components, style=component_style, edge_dir=component_edges_dir, **overlay_opts
        )

    ax.set_title(title or (f"{sender} ↔ {receiver} | {key}" if sender and receiver else f"Spatial cell types | {key}"))
    handles, leg_labels = ax.get_legend_handles_labels()
    if comp_handles:
        handles += comp_handles
        leg_labels += components["new_label"].tolist()
    ax.legend(
        handles, leg_labels, title=key, loc="upper left", bbox_to_anchor=(1.02, 1.0),
        frameon=False, fontsize=8.5, ncol=2 if len(handles) > 20 else 1, markerscale=3.0,
    )
    pdf_p, png_p = _save_outputs(fig, output=output, save_path=save_path, save_png=save_png)
    if created and (pdf_p or png_p):
        plt.close(fig)
    return {
        "pdf": pdf_p, "png": png_p, "fig": fig, "ax": ax,
        "interface": drawn_iface, "components": components, "component_details": comp_details,
    }


def plot_interface_celltypes(adata: Any, *, cluster_key: str, sender_label: Optional[str] = None, receiver_label: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
    """Alias for plot_cluster_interface."""
    return plot_cluster_interface(adata, sender_label, receiver_label, cluster_key=cluster_key, **kwargs)


# ---------------------------------------------------------------------------
# 4. Unsmoothed single-cell feature spatial scatter (+ interface & B2 contours)
# ---------------------------------------------------------------------------


def plot_cell_feature_spatial(
    adata: Any,
    feature: str | np.ndarray | pd.Series,
    *,
    cluster_key: Optional[str] = None,
    clusters: Any = None,
    spatial_key: Optional[str] = None,
    spatial_unit: str = "auto",
    um_per_pixel: Optional[float] = None,
    layer: Optional[str] = None,
    interface: Optional[InterfaceGeometry] = None,
    interface_pair: Optional[Tuple[str, str]] = None,
    boundary: bool = False,
    boundary_sigma_um: float = 20.0,
    boundary_max_gap_um: float = 60.0,
    boundary_color: str = "#111111",
    boundary_linewidth: float = 0.8,
    boundary_halo_color: str = "white",
    boundary_halo_linewidth: float = 2.2,
    component_table: Any = None,
    component_color: Optional[str] = "#111111",
    cmap: Optional[str | mpl.colors.Colormap] = None,
    vmax_quantile: float = 0.99,
    point_size: float = 1.6,
    zero_color: str = "#CBD2DA",
    bg_color: str = "#EEF0F3",
    scale_bar_um: Optional[float] = None,
    invert_y: bool = True,
    title: Optional[str] = None,
    cbar_label: Optional[str] = None,
    figsize: Tuple[float, float] = (5.4, 4.8),
    ax: Optional[plt.Axes] = None,
    output: Optional[str | Path] = None,
    save_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Plot unsmoothed raw per-cell expression/feature scatter with optional interface & B2 contours."""
    xy, resolved_key = resolve_spatial_coordinates(
        adata, spatial_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel
    )
    if isinstance(feature, str):
        label = feature
        if feature in adata.obs:
            vals = pd.to_numeric(adata.obs[feature], errors="coerce").to_numpy(dtype=float)
        else:
            vals = _feature_vector(adata, feature, layer=layer)
    elif isinstance(feature, pd.Series):
        label, vals = str(feature.name or "feature"), feature.reindex(adata.obs_names).to_numpy(dtype=float)
    else:
        label, vals = "feature", np.asarray(feature, dtype=float).ravel()

    focal_mask = np.ones(adata.n_obs, dtype=bool)
    if clusters is not None and cluster_key is not None:
        idx = _cluster_indices(adata, clusters, cluster_key)
        focal_mask[:] = False
        focal_mask[idx] = True

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ctx = _build_pooled_context(
        adata, np.flatnonzero(focal_mask), np.zeros(int(focal_mask.sum())),
        spatial_key=resolved_key, spatial_unit=spatial_unit, um_per_pixel=um_per_pixel,
    )
    if interface_pair is not None and cluster_key is not None:
        _attach_pair(ctx, adata, interface_pair[0], interface_pair[1], cluster_key)
    _setup_spatial_axes(ax, ctx, invert_y=invert_y)

    if not np.all(focal_mask):
        ax.scatter(xy[~focal_mask, 0], xy[~focal_mask, 1], s=max(point_size * 0.25, 0.2), c=bg_color, linewidths=0, rasterized=True, zorder=1)
    f_xy = xy[focal_mask]
    f_val = vals[focal_mask]
    zero_m = (~np.isfinite(f_val)) | (f_val <= 0)
    pos_m = ~zero_m
    if np.any(zero_m):
        ax.scatter(f_xy[zero_m, 0], f_xy[zero_m, 1], s=point_size, c=zero_color, alpha=0.85, linewidths=0, rasterized=True, zorder=2)

    if cmap is None:
        cm = ListedColormap(plt.colormaps["YlOrRd"](np.linspace(0.18, 0.98, 256)))
    elif isinstance(cmap, str):
        cm = plt.colormaps[cmap]
    else:
        cm = cmap

    sc = None
    if np.any(pos_m):
        pos_xy, pos_v = f_xy[pos_m], f_val[pos_m]
        order = np.argsort(pos_v)
        vmax = max(float(np.quantile(pos_v, vmax_quantile)), 1e-12)
        sc = ax.scatter(
            pos_xy[order, 0], pos_xy[order, 1], s=point_size * 1.35, c=pos_v[order],
            cmap=cm, vmin=0.0, vmax=vmax, linewidths=0, rasterized=True, zorder=3,
        )

    if (boundary or interface is not None) and (interface is not None or (interface_pair is not None and cluster_key is not None)):
        _draw_interface_with_halo(
            ax, adata, ctx, cluster_key=cluster_key or "annotation", interface=interface,
            sigma_um=boundary_sigma_um, max_gap_um=boundary_max_gap_um,
            color=boundary_color, linewidth=boundary_linewidth,
            halo_color=boundary_halo_color, halo_linewidth=boundary_halo_linewidth,
            alpha=1.0, halo_alpha=0.95,
        )

    if component_table is not None:
        comps = _normalize_components(adata, ctx, component_table)
        _draw_component_overlay(ax, ctx, comps, style="contour", color=component_color)

    if scale_bar_um is not None and scale_bar_um > 0:
        x0, x1, y0, y1 = ctx.extent
        bx = x1 - 0.06 * (x1 - x0) - float(scale_bar_um)
        by = y1 - 0.06 * (y1 - y0) if invert_y else y0 + 0.06 * (y1 - y0)
        ax.plot([bx, bx + float(scale_bar_um)], [by, by], color="#111111", lw=2.0, zorder=12)
        lbl = f"{scale_bar_um / 1000:g} mm" if scale_bar_um >= 1000 else f"{scale_bar_um:g} µm"
        ax.text(bx + 0.5 * float(scale_bar_um), by, lbl, ha="center", va="bottom", fontsize=8, color="#111111", zorder=12)

    if sc is not None:
        fig.colorbar(sc, ax=ax, shrink=0.68, pad=0.02, label=cbar_label or label)
    ax.set_title(title or label)
    pdf_p, png_p = _save_outputs(fig, output=output, save_path=save_path)
    if created and (pdf_p or png_p):
        plt.close(fig)
    return {"pdf": pdf_p, "png": png_p, "fig": fig, "ax": ax}


# ---------------------------------------------------------------------------
# 5. Circular cell-type communication network (exact Ovarian all-17 style)
# ---------------------------------------------------------------------------


def plot_communication_chord(
    edge_df: pd.DataFrame,
    *,
    sender_col: str = "sender_cluster",
    receiver_col: str = "receiver_cluster",
    weight_col: str = "n_pairs",
    adata: Optional[Any] = None,
    cluster_key: Optional[str] = None,
    node_order: Optional[Sequence[str]] = None,
    node_labels: Optional[Mapping[str, str]] = None,
    palette: Optional[Mapping[str, str]] = None,
    min_weight: float = 0.0,
    min_lw: float = 0.65,
    max_lw: float = 6.0,
    edge_alpha: float = 0.68,
    bidir_rad: float = 0.15,
    unidir_rad: float = 0.06,
    arrows: bool = False,
    node_size: float = 280.0,
    label_offset: float = 1.15,
    fontsize: float = 9.0,
    legend_vals: Optional[Sequence[float]] = None,
    legend_title: str = "Boundary pairs (color = sender)",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (7.2, 7.2),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot circular cell-type communication network matching Ovarian all-17 manuscript style."""
    df = edge_df.copy()
    if weight_col not in df:
        df = df.groupby([sender_col, receiver_col], as_index=False).size().rename(columns={"size": weight_col})
    else:
        df = df.groupby([sender_col, receiver_col], as_index=False)[weight_col].sum()

    nodes = (
        [str(n) for n in node_order]
        if node_order is not None
        else list(dict.fromkeys(df[sender_col].astype(str).tolist() + df[receiver_col].astype(str).tolist()))
    )
    if len(nodes) < 2:
        raise ValueError("At least two cell types are required for a circular communication network.")

    color_map = (
        _resolve_adata_palette(adata, cluster_key, nodes, palette=palette)
        if (adata is not None and cluster_key is not None)
        else {n: (palette[n] if palette and n in palette else DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)]) for i, n in enumerate(nodes)}
    )

    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 - 2.0 * np.pi, len(nodes), endpoint=False)
    pos = {node: (float(np.cos(a)), float(np.sin(a))) for node, a in zip(nodes, angles)}

    active = df.loc[
        (df[weight_col] > float(min_weight))
        & (df[sender_col].astype(str) != df[receiver_col].astype(str))
        & (df[sender_col].astype(str).isin(pos))
        & (df[receiver_col].astype(str).isin(pos))
    ].copy()
    max_val = float(active[weight_col].max()) if not active.empty else 1.0

    def _lw(v: float) -> float:
        return float(min_lw) + (float(max_lw) - float(min_lw)) * (float(v) / max(max_val, 1e-12))

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    node_radius_pt = float(np.sqrt(node_size / np.pi))
    pair_set = set(zip(active[sender_col].astype(str), active[receiver_col].astype(str)))
    for row in active.sort_values(weight_col, ascending=True).to_dict(orient="records"):
        s, r, val = str(row[sender_col]), str(row[receiver_col]), float(row[weight_col])
        lw = _lw(val)
        rad = bidir_rad if (r, s) in pair_set else unidir_rad
        if arrows:
            patch = FancyArrowPatch(
                posA=pos[s], posB=pos[r],
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=0.58,head_width=0.34",
                mutation_scale=9.0 + 1.15 * lw,
                linewidth=lw, facecolor=color_map[s], edgecolor=color_map[s],
                alpha=edge_alpha, shrinkA=node_radius_pt + 1.5, shrinkB=node_radius_pt + 3.0,
                capstyle="round", zorder=2,
            )
        else:
            patch = FancyArrowPatch(
                posA=pos[s], posB=pos[r],
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-", linewidth=lw, edgecolor=color_map[s], facecolor="none",
                alpha=edge_alpha, shrinkA=node_radius_pt * 0.6, shrinkB=node_radius_pt * 0.6,
                capstyle="round", zorder=2,
            )
        ax.add_patch(patch)

    for node, a in zip(nodes, angles):
        x0, y0 = pos[node]
        ax.scatter([x0], [y0], s=node_size, c=[color_map[node]], edgecolors="#FFFFFF", linewidths=1.8, zorder=4)
        lbl = node_labels.get(node, node) if node_labels else node
        lx, ly = float(label_offset) * x0, float(label_offset) * y0
        ha = "center" if abs(np.cos(a)) < 0.22 else ("left" if np.cos(a) > 0 else "right")
        va = "bottom" if np.sin(a) > 0.78 else ("top" if np.sin(a) < -0.78 else "center")
        ax.text(lx, ly, lbl, ha=ha, va=va, fontsize=fontsize, color="#111111", zorder=5)

    # Bottom edge-width legend
    if legend_vals is None and not active.empty:
        raw_ticks = sorted({max(1, int(round(v))) for v in np.quantile(active[weight_col], [0.0, 0.35, 0.75, 1.0])})
        legend_vals = raw_ticks[:4]
    if legend_vals:
        leg_handles = [
            Line2D([], [], color="#555555", lw=_lw(v), solid_capstyle="round", label=f"{int(v) if float(v).is_integer() else v:g}")
            for v in legend_vals
        ]
        leg = ax.legend(
            handles=leg_handles, title=legend_title,
            loc="lower center", bbox_to_anchor=(0.5, -0.10),
            ncol=len(leg_handles), frameon=False, fontsize=8.5, title_fontsize=8.8,
            handlelength=1.8, columnspacing=1.2,
        )
        leg._legend_box.align = "center"

    lim = float(label_offset) + 0.42
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * 0.94, lim * 0.94)
    if title:
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 6. Direction summary bar chart (single- or multi-sample)
# ---------------------------------------------------------------------------


def plot_direction_summary_bars(
    summary_df: pd.DataFrame,
    *,
    direction_col: str = "direction",
    value_col: str = "n_pairs",
    group_col: Optional[str] = "sample",
    direction_order: Optional[Sequence[str]] = None,
    group_order: Optional[Sequence[str]] = None,
    colors: Optional[Mapping[str, str] | Sequence[str]] = None,
    ylabel: str = "Significant communication pairs",
    title: Optional[str] = None,
    annotate: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (4.2, 3.8),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot single- or multi-sample grouped summary bars across cell-type directions."""
    df = summary_df.copy()
    if direction_col not in df and {"sender_cluster", "receiver_cluster"}.issubset(df.columns):
        df[direction_col] = df["sender_cluster"].astype(str) + " → " + df["receiver_cluster"].astype(str)

    dirs = list(direction_order) if direction_order is not None else list(dict.fromkeys(df[direction_col].astype(str)))
    has_groups = group_col is not None and group_col in df and df[group_col].nunique() > 1
    groups = (
        list(group_order)
        if (has_groups and group_order is not None)
        else (list(dict.fromkeys(df[group_col].astype(str))) if has_groups else ["_all"])
    )

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    x = np.arange(len(dirs), dtype=float)
    n_g = len(groups)
    bar_w = (0.72 if n_g > 1 else 0.56) / max(n_g, 1)
    gap = 0.04 if n_g > 1 else 0.0

    max_y = 0.0
    for gi, grp in enumerate(groups):
        sub = df if not has_groups else df.loc[df[group_col].astype(str) == grp]
        val_map = sub.groupby(direction_col)[value_col].sum().to_dict()
        vals = [float(val_map.get(d, 0.0)) for d in dirs]
        max_y = max(max_y, max(vals) if vals else 0.0)
        offset = (gi - (n_g - 1) / 2.0) * (bar_w + gap)
        if isinstance(colors, Mapping):
            col = colors.get(grp, DEFAULT_PALETTE[gi % len(DEFAULT_PALETTE)])
        elif isinstance(colors, Sequence) and not isinstance(colors, str):
            col = colors[gi % len(colors)]
        else:
            col = DEFAULT_PALETTE[gi % len(DEFAULT_PALETTE)]

        bars = ax.bar(x + offset, vals, width=bar_w, color=col, edgecolor="none", label=grp if has_groups else None, zorder=3)
        if annotate:
            for bar, v in zip(bars, vals):
                txt = f"{int(round(v))}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(max_y * 0.02, 0.3), txt, ha="center", va="bottom", fontsize=9, color="#111111")

    ax.set_xticks(x)
    ax.set_xticklabels(dirs, rotation=0 if len(dirs) <= 4 else 30, ha="center" if len(dirs) <= 4 else "right", fontsize=9.5)
    ax.set_ylim(0.0, max(max_y * 1.18, 1.0))
    ax.set_ylabel(ylabel, fontsize=10)
    if title:
        ax.set_title(title, fontsize=10.5, pad=6)
    if has_groups:
        ax.legend(frameon=False, loc="upper left", fontsize=9, handlelength=1.1)
    _apply_pub_style(ax)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 7. Grouped mean ± 95% CI comparison bars (COAD / Ovarian / SKM style)
# ---------------------------------------------------------------------------


def _format_p_sci(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p == 0.0:
        return "P < 1e-300"
    if p >= 0.01:
        return f"P = {p:.3f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    return rf"$P = {mant:.2f} \times 10^{{{exp}}}$"


def plot_group_ci_bars(
    stats_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
    mean_a_col: str = "mean_hotspot",
    ci_a_col: str = "ci95_hotspot",
    mean_b_col: str = "mean_other",
    ci_b_col: str = "ci95_other",
    p_col: Optional[str] = "pvalue",
    label_a: str = "Hotspot receivers",
    label_b: str = "Other receivers",
    color_a: str = "#A53832",
    color_b: str = "#526575",
    ylabel: str = "Mean module score",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (5.2, 3.8),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot paired mean ± 95% CI bar chart with bracketed P values (COAD / Ovarian / SKM style)."""
    df = stats_df.reset_index(drop=True)
    x = np.arange(len(df), dtype=float)
    w = 0.34
    ma = df[mean_a_col].to_numpy(float)
    ca = df[ci_a_col].to_numpy(float) if ci_a_col in df else np.zeros(len(df))
    mb = df[mean_b_col].to_numpy(float)
    cb = df[ci_b_col].to_numpy(float) if ci_b_col in df else np.zeros(len(df))

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.axhline(0.0, color="#64748B", linewidth=0.8, zorder=1)
    ax.bar(x - w / 2.0, ma, width=w, yerr=ca, capsize=2.5, color=color_a, label=label_a, error_kw={"lw": 0.9, "ecolor": "#111111"}, zorder=3)
    ax.bar(x + w / 2.0, mb, width=w, yerr=cb, capsize=2.5, color=color_b, label=label_b, error_kw={"lw": 0.9, "ecolor": "#111111"}, zorder=3)

    ymax = float(np.nanmax(np.r_[ma + ca, mb + cb, 0.1]))
    ymin = float(np.nanmin(np.r_[ma - ca, mb - cb, 0.0]))
    span = max(ymax - ymin, 0.1)

    if p_col is not None and p_col in df:
        for i, p in enumerate(df[p_col].to_numpy(float)):
            top = max(ma[i] + ca[i], mb[i] + cb[i], 0.0) + 0.05 * span
            h = 0.025 * span
            ax.plot([x[i] - w / 2.0, x[i] - w / 2.0, x[i] + w / 2.0, x[i] + w / 2.0], [top, top + h, top + h, top], color="#333333", lw=0.8)
            ax.text(x[i], top + h + 0.02 * span, _format_p_sci(p), ha="center", va="bottom", fontsize=7.8, color="#111111")
        ymax = ymax + 0.24 * span

    ax.set_xticks(x)
    ax.set_xticklabels(df[feature_col].astype(str).tolist(), fontsize=8.8)
    ax.set_ylim(ymin - 0.08 * span if ymin < 0 else 0.0, ymax * 1.06)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if title:
        ax.set_title(title, fontsize=10.5, pad=18)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=8.8, handlelength=1.0)
    _apply_pub_style(ax)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 8. Local hotspot vs non-hotspot DEG volcano plot
# ---------------------------------------------------------------------------


def plot_hotspot_deg_volcano(
    deg_df: pd.DataFrame,
    *,
    log2fc_col: str = "log2FC",
    fdr_col: str = "bh_fdr",
    gene_col: str = "gene",
    fc_cutoff: float = 0.25,
    fdr_cutoff: float = 0.05,
    highlight_genes: Optional[Sequence[str]] = None,
    top_n_labels: int = 4,
    xlabel: str = "log2FC (Local vs Non-local)",
    ylabel: str = "-log10(BH FDR)",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (4.4, 3.8),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot publication-grade volcano plot for local hotspot vs non-hotspot DEGs."""
    df = deg_df.copy()
    x = pd.to_numeric(df[log2fc_col], errors="coerce").to_numpy(dtype=float)
    fdr = pd.to_numeric(df[fdr_col], errors="coerce").to_numpy(dtype=float)
    y = -np.log10(np.maximum(fdr, 1e-300))

    up = (fdr < float(fdr_cutoff)) & (x >= float(fc_cutoff))
    down = (fdr < float(fdr_cutoff)) & (x <= -float(fc_cutoff))
    ns = ~(up | down)

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.scatter(x[ns], y[ns], s=14, c="#CBD5E1", alpha=0.55, linewidths=0, rasterized=True, zorder=2)
    ax.scatter(x[down], y[down], s=22, c="#4A81BF", alpha=0.90, linewidths=0, label="Down", zorder=3)
    ax.scatter(x[up], y[up], s=22, c="#D63B36", alpha=0.90, linewidths=0, label="Up", zorder=3)

    ax.axvline(float(fc_cutoff), color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
    ax.axvline(-float(fc_cutoff), color="#64748B", linestyle="--", linewidth=0.9, zorder=1)
    ax.axhline(-np.log10(float(fdr_cutoff)), color="#64748B", linestyle="--", linewidth=0.9, zorder=1)

    df = df.assign(_x=x, _y=y, _up=up, _down=down)
    if highlight_genes is not None:
        to_label = df.loc[df[gene_col].isin(highlight_genes)]
    else:
        top_up = df.loc[df["_up"]].sort_values(["_y", "_x"], ascending=[False, False]).head(int(top_n_labels))
        top_dn = df.loc[df["_down"]].sort_values(["_y", "_x"], ascending=[False, True]).head(int(top_n_labels))
        to_label = pd.concat([top_up, top_dn], ignore_index=True)

    x_span = max(float(np.nanmax(np.abs(x))) if len(x) else 1.0, 1.0)
    y_max = max(float(np.nanmax(y)) if len(y) else 2.0, -np.log10(fdr_cutoff) + 1.0)
    placed: List[Tuple[float, float]] = []
    max_label_y = y_max
    for row in to_label.to_dict(orient="records"):
        gx, gy = float(row["_x"]), float(row["_y"])
        col = "#A61C1C" if row["_up"] else ("#1F5AA6" if row["_down"] else "#334155")
        side = 1.0 if gx >= 0 else -1.0
        tx = gx + side * 0.14 * x_span
        ty = gy
        step = -0.095 * y_max if gy > 0.85 * y_max else 0.095 * y_max
        for _ in range(12):
            if any(abs(tx - px) < 0.42 * x_span and abs(ty - py) < 0.085 * y_max for px, py in placed):
                ty += step
            else:
                break
        ty = max(ty, 0.08 * y_max)
        placed.append((tx, ty))
        max_label_y = max(max_label_y, ty)
        ax.scatter([gx], [gy], s=32, facecolors="none", edgecolors="#111111", linewidths=0.6, zorder=4)
        ax.annotate(
            str(row[gene_col]), xy=(gx, gy), xytext=(tx, ty),
            ha="left" if side > 0 else "right", va="center", fontsize=8.3, color=col,
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.7, "shrinkA": 2, "shrinkB": 3},
            zorder=5,
        )

    ax.set_xlim(-x_span * 1.32, x_span * 1.32)
    ax.set_ylim(-0.04 * y_max, max_label_y * 1.14)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if title:
        ax.set_title(title, fontsize=10.5, pad=18)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=8.5, handletextpad=0.3, columnspacing=1.2)
    _apply_pub_style(ax)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 9. Single-gene expression vs boundary-distance line plot across samples
# ---------------------------------------------------------------------------


def plot_gene_distance_profile(
    profile_df: pd.DataFrame,
    *,
    sample_order: Optional[Sequence[str]] = None,
    colors: Optional[Mapping[str, str] | Sequence[str]] = None,
    show_sem: bool = False,
    xlabel: str = "Distance to boundary (µm)",
    ylabel: str = "Mean log1p expression",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (4.3, 3.6),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot single-gene binned expression change vs boundary distance across one or more samples."""
    df = profile_df.copy()
    samples = list(sample_order) if sample_order is not None else list(dict.fromkeys(df["sample"].astype(str)))
    bins_meta = df[["bin_index", "bin_label"]].drop_duplicates().sort_values("bin_index")
    x_idx = bins_meta["bin_index"].to_numpy(dtype=int)
    x_labels = bins_meta["bin_label"].astype(str).tolist()

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.grid(True, color="#E5E7EB", linewidth=0.7, zorder=0)
    default_line_colors = ["#3B6998", "#B83A3A", "#808080", "#1B786E", "#E69F00"]

    for si, smp in enumerate(samples):
        sub = df.loc[df["sample"].astype(str) == smp].sort_values("bin_index")
        if sub.empty:
            continue
        if isinstance(colors, Mapping):
            col = colors.get(smp, default_line_colors[si % len(default_line_colors)])
        elif isinstance(colors, Sequence) and not isinstance(colors, str):
            col = colors[si % len(colors)]
        else:
            col = default_line_colors[si % len(default_line_colors)]

        xv = sub["bin_index"].to_numpy(dtype=float)
        yv = sub["mean_expression"].to_numpy(dtype=float)
        ax.plot(xv, yv, marker="o", markersize=5.2, linewidth=1.8, color=col, label=smp, zorder=3)
        if show_sem and "sem_expression" in sub:
            sem = sub["sem_expression"].to_numpy(dtype=float)
            ok = np.isfinite(yv) & np.isfinite(sem)
            if np.any(ok):
                ax.fill_between(xv[ok], (yv - sem)[ok], (yv + sem)[ok], color=col, alpha=0.16, linewidth=0, zorder=2)

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if title is None and "gene" in df and "target_cluster" in df and not df.empty:
        title = f"{df['gene'].iloc[0]} ({df['target_cluster'].iloc[0]})"
    if title:
        ax.set_title(title, fontsize=10.5, pad=6)
    if len(samples) > 1:
        ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    _apply_pub_style(ax)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 10. Annotated matrix heatmap (e.g. SKM miRNA x direction target counts)
# ---------------------------------------------------------------------------


def plot_feature_heatmap(
    matrix_df: pd.DataFrame,
    *,
    cmap: Optional[str | mpl.colors.Colormap] = None,
    zero_color: str = "#edf0f2",
    mask_zeros: bool = True,
    annotate: bool = True,
    fmt: str = "{:.0f}",
    cbar_label: str = "Unique target genes",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (7.0, 4.0),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot clean annotated heatmap with masked zeros (matches SKM miRNA target heatmap)."""
    vals = matrix_df.to_numpy(dtype=float)
    data = np.ma.masked_equal(vals, 0.0) if mask_zeros else vals
    if cmap is None:
        cm = ListedColormap(plt.colormaps["Blues"](np.linspace(0.25, 0.98, 256)))
    elif isinstance(cmap, str):
        cm = plt.colormaps[cmap].copy()
    else:
        cm = cmap
    cm.set_bad(zero_color)

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure

    vmax = max(float(np.nanmax(vals)) if vals.size else 1.0, 1.0)
    im = ax.pcolormesh(data, cmap=cm, vmin=0.0, vmax=vmax, edgecolors="white", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(matrix_df.shape[1]) + 0.5)
    ax.set_xticklabels([str(c) for c in matrix_df.columns], rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(matrix_df.shape[0]) + 0.5)
    ax.set_yticklabels([str(r) for r in matrix_df.index], fontsize=8.5)
    if annotate:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isfinite(v) and (not mask_zeros or v > 0):
                    txt_col = "white" if v > 0.62 * vmax else "#111111"
                    ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center", fontsize=8.0, color=txt_col)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.87, pad=0.025)
    if title:
        ax.set_title(title, fontsize=10.5, pad=6)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


# ---------------------------------------------------------------------------
# 11. Grouped spatial scatter + linear trend (e.g. SKM Actb vs GO score)
# ---------------------------------------------------------------------------


def plot_spatial_scatter_trend(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    group_mask: Optional[np.ndarray] = None,
    group_labels: Tuple[str, str] = ("Boundary hotspot", "Other"),
    colors: Tuple[str, str] = ("#C84B31", "#64748B"),
    xlabel: str = "Feature X",
    ylabel: str = "Program / GO score",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (4.0, 3.4),
    save_path: Optional[str | Path] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot grouped per-cell scatter with linear trend and Spearman correlation."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    gm = None if group_mask is None else np.asarray(group_mask, dtype=bool)[ok]

    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if gm is None:
        ax.scatter(xv, yv, s=6, color=colors[0], alpha=0.65, linewidths=0, rasterized=True)
    else:
        ax.scatter(xv[~gm], yv[~gm], s=5, color=colors[1], alpha=0.35, linewidths=0, label=group_labels[1], rasterized=True)
        ax.scatter(xv[gm], yv[gm], s=8, color=colors[0], alpha=0.82, linewidths=0, label=group_labels[0], rasterized=True)

    if xv.size >= 3 and np.std(xv) > 0:
        slope, intercept = np.polyfit(xv, yv, 1)
        x_line = np.linspace(float(xv.min()), float(xv.max()), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#111111", lw=1.2, zorder=4)
        rho, pval = spearmanr(xv, yv)
        ax.text(0.04, 0.95, f"Spearman ρ = {rho:.3f}\n{_format_p_sci(pval)}", transform=ax.transAxes, va="top", ha="left", fontsize=8.2, color="#111111")

    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=9.5)
    if title:
        ax.set_title(title, fontsize=10.0, pad=6)
    if gm is not None:
        ax.legend(frameon=False, loc="lower right", fontsize=8.0, markerscale=1.8)
    _apply_pub_style(ax)
    _save_outputs(fig, save_path=save_path)
    return fig, ax


__all__ = [
    "plot_lr_hotspot",
    "plot_communication_hotspot",
    "plot_module_hotspot",
    "plot_gene_hotspot",
    "plot_feature_hotspot",
    "plot_cluster_interface",
    "plot_interface_celltypes",
    "plot_cell_feature_spatial",
    "plot_communication_chord",
    "plot_direction_summary_bars",
    "plot_group_ci_bars",
    "plot_hotspot_deg_volcano",
    "plot_gene_distance_profile",
    "plot_feature_heatmap",
    "plot_spatial_scatter_trend",
]
