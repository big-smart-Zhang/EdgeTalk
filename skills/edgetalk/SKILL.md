---
name: edgetalk
description: Run unified spatial boundary cell-cell communication analysis with EdgeTalk across ligand-receptor (LR), metabolite-sensor (M-S), and miRNA-target modalities, including BTES, distance-stratified direct-edge support (raw and BH), dual-end OT-Neff, B2 local hotspots/components, hotspot DEG, boundary-distance gene profiles, and publication PDF plots. Use when analyzing spatial transcriptomics boundary signaling, CellTalkDB/MEBOCOST/miRTalkDB communication, spatial hotspot maps, cell-type chord networks, or Chinese requests like 边界通讯分析、空间细胞通讯、配体受体通讯、代谢物传感器通讯、miRNA通讯、局部热点分析、边界距离表达变化.
---

# EdgeTalk Spatial Boundary Communication Workflow

Use this skill to run end-to-end spatial boundary cell–cell communication inference and downstream visualization with the official `edgetalk` Python package and `edgetalk` CLI.

## 1. Choose Modality and Check Inputs

Confirm four inputs before running:
1. **Input `.h5ad`, Gene Identifiers & Spatial Coordinate Unit (all cutoffs `dis_thr`, `sigma_um`, `grid_um` are in μm)**:
   - **Gene symbols vs Ensembl IDs (Pre-flight check)**: Always inspect `adata.var_names[:5]` and `adata.var.columns`. If `adata.var_names` stores Ensembl IDs (`ENSG...` / `ENSMUSG...`) while gene symbols live in `adata.var["feature_name"]` (or `gene_symbols`, `gene_symbol`, `gene_name`, `symbol`), EdgeTalk **automatically resolves** symbols from `adata.var` across `lr`, `metabolite`, `mirna`, downstream DEG/module scores, and gene plotting without mutating the input `adata` (and records `gene_source` in `manifest.json`). When writing custom ad-hoc Python queries outside EdgeTalk, check `adata.var["feature_name"]` first rather than assuming `adata.var_names` are symbols.
   - `spatial_key=None` (default) auto-detects in order `spatial_um` (μm) → `spatial_nm` (÷1000) → `spatial_mm` (×1000) → `spatial`. Passing an explicit `spatial_key` uses that key strictly without silent fallback.
   - `spatial_unit="auto"` (default) converts only from explicit coordinate name (`spatial_um`/`nm`/`mm`) or verifiable platform metadata in strict priority: (1) explicit `microns_per_pixel`, (2) explicitly matched physical & pixel diameter (`spot_diameter_um`/`spot_diameter_fullres` or `bin_size_um`/`bin_size_fullres`, never assuming 55 or 65 μm), (3) verified 10x Visium hexagonal `array_row`/`array_col` lattice (100 μm pitch), (4) otherwise requires explicit user `um_per_pixel` or `spatial_unit`.
   - If `obsm["spatial"]` lacks verifiable unit metadata, supply **one** parameter: `spatial_unit="um"` (Xenium/MERFISH/Slide-seq in μm), `spatial_unit="mm"` / `"nm"`, or `um_per_pixel=<float>` (e.g. `0.5` for Stereo-seq DNB, `0.12028` for CosMx `_px`, or verified `100.0 / pitch_px` for Visium fullres pixels).
   - Also confirm `cluster_key` in `adata.obs` and `species` (`human` or `mouse`).
2. **Modality & Expression Matrix Scale (`adata.X`)**:
   - `lr`: log-normalized expression in `adata.X`; bundled `CellTalkDB`; default `dis_thr=200.0`, `support_permutations=1000`, `support_seed=123`, `b2_seed=2718`.
   - `metabolite`: **raw nonnegative RNA counts** in `adata.X` — **do NOT call `sc.pp.normalize_total()` or `sc.pp.log1p()`**. Pipeline: `raw RNA counts → MEBOCOST enzyme estimation (MebocostEstimator, or precomputed adata.obsm[metabolite_obsm_key]) → metabolite score matrix + sensor expression matrix → independent full-matrix positive-entry Q95 scaling → joint competitive OT → BTES → Support → OT-Neff → B2`. Default `sensor_types=("Receptor", "Nuclear Receptor")`, `dis_thr=500.0`, `support_permutations=999`, `support_seed=1`, `b2_seed=20261110`.
   - `mirna`: **linear integer RNA counts** in `adata.X` (or `rna_count_adata` / `rna_count_layer`, **do NOT log-normalize**) plus either mature miRNA table (`mature_mirna`) or `mirna_gene_proxy=True`; bundled `miRTalkDB`; default `dis_thr=None`, `mirna_reference_scope="within_cluster"`, `mirna_lower_tail_threshold=0.05`.
3. **Directions**: explicit list `[("Sender", "Receiver"), ...]` or omit to run all off-diagonal cluster pairs.
4. **Compute scale & stage progress**: for large slices (>10,000 cells or many directions), run on CPU cluster/Slurm with `--n-jobs` and set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (the `edgetalk` CLI sets these automatically). Concise timed stage progress (`[Init 1/2]`, `[Init 2/2]`, `[1/4] OT & BTES`, `[2/4] Support & [3/4] OT-Neff`, `[4/4] B2`) prints automatically (`verbose=True`; pass `verbose=False` or `--quiet` to suppress).

## 2. Run Core Inference (CLI or Python)

### CLI (preferred for standalone reproducible runs)

```bash
# Ligand-Receptor
edgetalk run --h5ad input.h5ad --cluster-key annotation --modality lr --species human \
  --direction "Fibroblast->Epithelial" --n-jobs 4 --out results/lr_run

# Metabolite-Sensor
edgetalk run --h5ad input.h5ad --cluster-key cell_type --modality metabolite --species human \
  --direction "Proliferative Tumor Cells->Tumor Cells" --n-jobs 4 --out results/ms_run

# miRNA-Target (mature counts)
edgetalk run --h5ad rna_counts.h5ad --cluster-key region --modality mirna --species mouse \
  --mature-mirna mature_counts.tsv.gz --direction "Myofiber->Injury region" \
  --n-jobs 4 --out results/mirna_run
```

### Python API

```python
import anndata as ad
import edgetalk as et

adata = ad.read_h5ad("input.h5ad")
model = et.EdgeTalk(adata, cluster_key="annotation", modality="lr", species="human", n_jobs=4)
res = model.run(directions=[("Fibroblast", "Epithelial")], output_dir="results/lr_run")
```

## 3. Inspect Mandatory Outputs

Verify that `output_dir/` contains:
- `summary.csv`: `observed_transport_mass`, `null_transport_mass`, `BTES`, `support_p_mc` (raw), `support_p_bh` (BH-adjusted), `support_p_decision`, `sender_neff`, `receiver_neff`, `passed_gate`, `local_pvalue`, `observed_max_statistic`, `local_significant`, `n_local_components`.
- `directions/<sender>__to__<receiver>/transport/*.npz`: sparse CSR transport matrices for **every `BTES > 0` pair**.
- `directions/<sender>__to__<receiver>/b2/<pair>/complete.json` and `component_XX.npz`: B2 local hotspot components (`sender_obs_indices`, `receiver_obs_indices`, `node_ids`, `edge_weights`, `statistic`, `pvalue`).

## 4. Downstream Analysis & Publication PDFs

### Cell-Density-Adaptive Smoothing Parameter Guide

Default smoothing parameters match high-resolution single-cell Xenium / Stereo-seq COAD & IS figures (`sigma_um=20.0`, `grid_um=10.0`, `min_local_density=0.02`, `mask_mode="pooled_density"`), and every parameter is user-overridable. When plotting for a new sample, **inspect median nearest-neighbor cell spacing (`med_nn`) first** and adapt smoothing to tissue density:

| Tissue / Platform Density | Typical `med_nn` | Recommended `sigma_um` | `grid_um` | `min_local_density` | `boundary_sigma_um` / `max_gap_um` |
|---|---|---|---|---|---|
| Dense single-cell (Xenium COAD/Ovarian, Stereo-seq IS) | `8–18 µm` | `20.0` (default) | `10.0` | `0.02` | `20.0` / `60.0` (or `35.0` / `100.0` for sparser regions) |
| Medium-density single-cell / Visium HD 16 µm | `16–30 µm` | `30.0–50.0` | `15.0–18.0` | `0.02` | `30.0–35.0` / `80.0–100.0` |
| Spot-level Visium / Slide-seq / sparse tissue (e.g. SKM) | `55–100 µm` | `85.0–120.0` | `18.0–25.0` | `0.01–0.02` | `60.0–85.0` / `150.0–200.0` |

Always keep **identical** `grid_um`, `boundary_sigma_um`, `boundary_max_gap_um`, and `component_table` across communication hotspots, module/gene hotspots, and cell-type interface maps so boundary curves and B2 contours align pixel-for-pixel. Cell-type colors automatically read `adata.uns[f"{color_key}_colors"]` when present.

```python
res = et.RunResult.load("results/lr_run")
d_res = res.get_direction("Fibroblast", "Epithelial")

# 1. Communication smoothed hotspot map (RdYlGn_r + PowerNorm(0.58) + B2 contours with white halo)
et.plot_lr_hotspot(
    adata, "PLAU", "PLAUR", direction_result=d_res, cluster_key="annotation",
    sigma_um=20.0, grid_um=10.0, min_local_density=0.02, mask_mode="pooled_density",
    component_style="contour", component_options={"halo_color": "white"},
    boundary=False, output="figures/PLAU_PLAUR_all",
)

# 2. Signed module-score smoothed hotspot map (RdBu_r diverging, exact same B2 contours with black halo)
mods = et.compute_module_scores(adata, {"Adhesion_Receptor": ["ITGB1", "PLAUR", "CD44"]})
et.plot_module_hotspot(
    adata, mods["Adhesion_Receptor"], clusters="Epithelial", cluster_key="annotation",
    interface_pair=("Fibroblast", "Epithelial"),
    component_table=res.get_b2_components("Fibroblast", "Epithelial", "PLAU", "PLAUR"),
    component_top_n=10, component_options={"halo_color": "black"},
    sigma_um=20.0, grid_um=10.0, min_local_density=0.02, output="figures/adhesion_top10",
)

# 3. Spatial cell-type map on the exact same interface & B2 contours (auto-uses adata.uns colors)
et.plot_cluster_interface(
    adata, "Fibroblast", "Epithelial", cluster_key="annotation", color_key="annotation",
    show_components=True, component_table=res.get_b2_components("Fibroblast", "Epithelial", "PLAU", "PLAUR"),
    component_color="red", boundary=True, boundary_scope="all",
    boundary_color="black", boundary_linewidth=0.8,
    boundary_halo_color="white", boundary_halo_linewidth=2.5,
    output="figures/interface_celltypes",
)

# 4. Unsmoothed single-cell feature scatter (+ optional interface & B2 contours)
et.plot_cell_feature_spatial(
    adata, "PLAUR", cluster_key="annotation", clusters=["Fibroblast", "Epithelial"],
    interface_pair=("Fibroblast", "Epithelial"), boundary=True, output="figures/plaur_cells",
)

# 5. Summary bars & circular cell-type network (Ovarian all-17 style with smooth arc3 curves & legend)
agg = et.summarize_directions(res, only_significant=True, sample_label="Sample1")
et.plot_direction_summary_bars(agg, save_path="figures/summary_bars.pdf")
et.plot_communication_chord(agg, adata=adata, cluster_key="annotation", save_path="figures/network.pdf")

# 6. Hotspot vs non-hotspot DEG volcano & mean ± 95% CI module bars
# Note: log1p_input="auto" automatically detects raw counts (metabolite/mirna) and normalizes to linear CP10K
# (NEVER applying expm1 to raw counts), while handling log1p expression cleanly for lr.
deg = et.compute_hotspot_deg(adata, d_res, "PLAU", "PLAUR", role="receiver", control_feature="PLAUR")
et.plot_hotspot_deg_volcano(deg, save_path="figures/volcano.pdf")
# compare_hotspot_groups + plot_group_ci_bars for module / neighborhood CI bars

# 7. Boundary-distance expression profile, feature heatmap, and spatial scatter trend
prof = et.compute_distance_expression_profile(
    {"Sham": adata_sham, "MCAO": adata_mcao},
    gene="Nlgn1", cluster_key="region", target_cluster="Striatum", reference_cluster="White matter",
)
et.plot_gene_distance_profile(prof, save_path="figures/distance_profile.pdf")
```

For full parameter tables, output column definitions, and troubleshooting, read [reference.md](reference.md).

## 5. Scientific Interpretation Guardrails

- Report both `support_p_mc` (raw) and `support_p_bh` (BH-adjusted) alongside `BTES`, dual-end `OT-Neff`, and `B2` local significance.
- Frame significant EdgeTalk results as spatially enriched communication hypotheses, not direct proof of ligand–receptor binding or causal signaling.
- For single-section analyses (including B2 hotspot DEGs and distance gradients), explicitly note exploratory single-section scope unless replicated across biological specimens.
- Visually inspect rendered PDFs before delivering final figures.
