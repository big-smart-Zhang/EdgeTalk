# EdgeTalk Technical Reference

## Unified Statistical Pipeline

All three modalities (`lr`, `metabolite`, `mirna`) execute the same core stages:

1. **Spatial Coordinates & Graph (`edgetalk/spatial.py`)**: Three-tier coordinate conversion to μm (`spatial_key=None`, `spatial_unit="auto"`, `um_per_pixel=None`): (i) key-name unit (`spatial_um`, `spatial_nm` ÷1000, `spatial_mm` ×1000); (ii) verifiable AnnData metadata in strict priority — explicit `uns` unit, explicit `microns_per_pixel`, explicitly matched physical & pixel diameters (no hardcoded 55/65 μm fallback), or verified 10x Visium `array_row`/`array_col` hexagonal lattice (100 μm pitch) with multi-library & anti-double-scaling checks; (iii) explicit user `spatial_unit` or `um_per_pixel`. Post-conversion QC validates `dis_thr` against nearest-neighbor spacing and tissue extent, recording provenance in `manifest.json`. Global kNN graph (`k=10`) on 2D μm coordinates; edge pruning at `percentile(50) * scale` (`scale=1.0` for `lr`/`metabolite`; `scale=None` unpruned for `mirna`). Symmetrized graph `G = max(A, A.T)` defines both Dijkstra shortest-path OT cost `M_sp` (normalized by `dis_thr`, or `max(M_sp)` when `dis_thr=None`) and the direct-edge background for support testing.
2. **Modality Preparation (`edgetalk/modalities.py`)**:
   - **Automatic gene-symbol resolution**: All three modalities (plus downstream DEG/module scores and gene plotting) match `adata.var_names` first; if `adata.var_names` has zero overlap with the reference database (e.g. Ensembl IDs `ENSG...` / `ENSMUSG...`), `resolve_gene_names` automatically falls back to standard symbol columns in `adata.var` (`feature_name`, `gene_symbols`, `gene_symbol`, `gene_name`, `symbol`, etc.) without mutating `adata`.
   - `lr`: log-normalized `adata.X` expression, filtered to genes detected in `>= min_cells` (default 10) with mean `>= min_mean_expression` (default 0.0).
   - `metabolite`: **raw nonnegative RNA counts** in `adata.X` (no `sc.pp.normalize_total()` or `sc.pp.log1p()`). `MebocostEstimator` computes `max(0, mean(observed_product_enzymes) - mean(observed_substrate_enzymes))`, omitting metabolites with zero observed production enzymes; independent full-matrix positive-entry `Q95` scaling is then applied to both the metabolite score matrix and the sensor expression matrix before slicing by cluster.
   - `mirna`: linear integer RNA counts in `adata.X` (no `normalize_total`/`log1p`); dual-direction targets (both `positive` and `negative` in species `miRTalkDB`) are removed globally before matching; slash-collapsed mature names expand without duplicating sender mass; targets require `>= 10%` detection among `library_size > 0` spots; positive targets use `C / library_size` and negative targets use within-cluster (or slice) shortfall with NB/Poisson zero-only lower-tail screening (`p <= 0.05`); full-slice positive-entry `Q95` scaling is applied to sender and combined receiver matrices.
3. **Joint Competitive OT & BTES (`edgetalk/ot.py`)**: Bipartite connected-component L1-penalized unbalanced Sinkhorn OT (`eps_p=0.1`, `penalty_coef=0.1`, `tol=1e-5`, `max_iter=10000`) compared against accessible-band uniform null OT. `BTES = log2(observed_mass / null_mass)`. Sparse CSR transport matrices are saved for every pair with `BTES > 0`.
4. **Support Test & Dual-End OT-Neff (`edgetalk/stats.py`)**: Distance-stratified Monte Carlo sampling (20 quantile bins) over global direct edges evaluates `BTES > 0` pairs (grouped by `regulation` for `mirna`), reporting both raw `support_p_mc` and BH-adjusted `support_p_bh`. Dual-end Kish effective sample size requires `sender_neff > max(10, 0.001 * n_sender)` and `receiver_neff > max(10, 0.001 * n_receiver)`.
5. **Shared B2 Local Hotspot Scan (`edgetalk/stats.py`)**: Gate-passing pairs are projected onto a 4D Chebyshev-1 product-space patch lattice (`patch_scale = min(4 * median_edge, dis_thr / 2)`), smoothed with `(I + 10 * L_norm)^-1`, thresholded at intensity quantile `0.80` with positive distance-bin residual, and tested against 999 distance-stratified edge-weight permutations. Local hotspots with `pvalue <= 0.05`, `n_sender >= 3`, and `n_receiver >= 3` are retained.

## Default Modality Parameters

| Parameter | `lr` | `metabolite` | `mirna` |
|---|---|---|---|
| Bundled DB | CellTalkDB | MEBOCOST | miRTalkDB |
| Input `adata.X` scale | Log-normalized expression | Raw nonnegative RNA counts (no `normalize_total`/`log1p`) | Linear integer RNA counts (no `normalize_total`/`log1p`) |
| `dis_thr` | `200.0` | `500.0` | `None` (unbounded) |
| `graph_max_edge_length_scale` | `1.0` | `1.0` | `None` (unpruned) |
| `support_permutations` | `100000` | `100000` | `100000` |
| `support_seed` | `123` | `1` | `1` |
| `b2_seed` | `123` | `123` | `123` |
| Full-slice Q95 scaling | No | Yes | Yes |

## Output File Layout

```text
<output_dir>/
  manifest.json
  summary.csv
  directions/
    <sender>__to__<receiver>/
      summary.csv
      obs_indices.npz
      transport/
        <sender_feature>__<receiver_feature>.npz   # all BTES > 0 pairs
      b2/
        <sender_feature>__<receiver_feature>/
          complete.json
          hotspot_01.npz
```

## CLI Subcommands

- `edgetalk inspect`: Read-only one-shot pre-flight check reporting species inference, gene-symbol resolution & DB overlap, `adata.X` expression scale warnings, multi-slice detection, spatial coordinate unit & recommended smoothing preset, candidate `cluster_key` columns, directly adjacent cluster pairs (`n_direct_edges > 0`), and empirical peak RAM / runtime estimates (`--json` supported).
- `edgetalk run`: Execute core OT + support + Neff + B2 across specified or all off-diagonal directions (`--skip-b2`, `--spatial-unit`, `--um-per-pixel`, `--quiet`).
- `edgetalk deg`: Run local B2 hotspot vs non-hotspot DEG (`--control-feature` optional, `--log1p-input auto|true|false` — under `auto`, raw integer counts from `metabolite`/`mirna` are library-size normalized to linear CP10K with `pseudocount=0.01` and never `expm1`-inverted) and optional volcano PDF.
- `edgetalk distance`: Compute multi-sample binned single-gene expression vs boundary distance and optional line PDF.
- `edgetalk plot`: Render `hotspot`, `feature`, `celltypes`, `bars`, or `chord` PDFs from a saved run (supports `--sigma-um`, `--grid-um`, `--min-local-density`, `--boundary`, `--hotspot-color`, `--hotspot-top-n`).
- `edgetalk info`: Print installed version and supported modalities/species.

## Visualization Functions (`edgetalk/plotting.py`)

| Function | Purpose & Default Style |
|---|---|
| `plot_lr_hotspot` / `plot_communication_hotspot` | Pooled-density Gaussian OT hotspot (`RdYlGn_r`, `PowerNorm(0.58)`, `sigma_um=20`, `grid_um=10`, `min_local_density=0.02`, dashed B2 hotspot contours with halo, optional two-region boundary with halo) |
| `plot_module_spatial` | Signed diverging Gaussian module score spatial map (`RdBu_r`, `TwoSlopeNorm(vcenter=0)`, exact same B2 hotspot contours & boundary as `plot_lr_hotspot`) |
| `plot_gene_spatial` / `plot_feature_spatial` | Nonnegative Gaussian single-gene expression spatial map (`RdYlGn_r`, `PowerNorm(0.58)`) and unified gene/module dispatcher |
| `plot_cluster_interface` / `plot_interface_celltypes` | Spatial cell-type scatter (prioritizing `adata.uns[f"{color_key}_colors"]`) overlaid with exact same two-region boundary & B2 hotspot contours |
| `plot_cell_feature_spatial` | Unsmoothed single-cell feature/expression scatter with zero-cell grey background, positive-cell color scale, optional boundary & B2 hotspot contours |
| `plot_communication_chord` | Circular cell-type network (`arc3` smooth curved arcs or arrowheads, `adata.uns` colors, bottom line-width legend) |
| `plot_direction_summary_bars` | Single/multi-sample grouped direction count bar chart with bar labels |
| `plot_group_ci_bars` | Paired mean ± 95% CI bars with bracketed P-value annotations (`compare_hotspot_groups`) |
| `plot_hotspot_deg_volcano` | Local vs non-local DEG volcano plot with circled highlighted genes and collision-free labels |
| `plot_gene_distance_profile` | Multi-sample single-gene expression vs boundary-distance line plot |
| `plot_feature_heatmap` | Annotated matrix heatmap with masked zero cells (`#edf0f2`) |
| `plot_spatial_scatter_trend` | Grouped 2D scatter with linear fit & Spearman ρ/P annotation |
