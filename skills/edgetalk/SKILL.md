---
name: edgetalk
description: Run unified spatial boundary cell-cell communication analysis with EdgeTalk across ligand-receptor (LR), metabolite-sensor (M-S), and miRNA-target modalities, including pre-flight inspection, BTES, distance-stratified direct-edge support (raw and BH), dual-end OT-Neff, B2 local hotspots/components, hotspot DEG, boundary-distance gene profiles, and publication PDF plots. Use when analyzing spatial transcriptomics boundary signaling, CellTalkDB/MEBOCOST/miRTalkDB communication, spatial hotspot maps, cell-type chord networks, or Chinese requests like 边界通讯分析、空间细胞通讯、配体受体通讯、代谢物传感器通讯、miRNA通讯、局部热点分析、边界距离表达变化.
---

# EdgeTalk Spatial Boundary Communication Workflow

Use this skill to run end-to-end spatial boundary cell–cell communication inference and downstream visualization with the official `edgetalk` Python package and `edgetalk` CLI.

## 0. Environment Self-Check

Before running analysis, verify that `edgetalk` is installed in the active Python environment (`edgetalk info` or `python -c "import edgetalk; print(edgetalk.__version__)"`).
If missing, ask the user before installing directly from GitHub (no `git clone` required):

```bash
pip install git+https://github.com/big-smart-Zhang/EdgeTalk.git
```

## 1. Mandatory One-Shot Pre-Flight Inspection & Confirmation

Whenever the user supplies a new `.h5ad` dataset, **always run read-only `edgetalk inspect` first** before launching inference. Consolidate all missing decisions into **one clear confirmation round** rather than asking across many turns:

```bash
# Step A — If cluster_key is unknown (lists candidate cell-type/region columns + species/X-scale/spatial-unit checks):
edgetalk inspect --h5ad input.h5ad --modality lr

# Step B — Once cluster_key is known (also enumerates directly adjacent cluster pairs & estimates peak RAM/time):
edgetalk inspect --h5ad input.h5ad --modality lr --cluster-key annotation --n-jobs 4
```

Use the inspection report to verify and confirm the following with the user **before running**:

1. **Cluster / Cell-Type Key (`cluster_key`)**:
   - If the user did not specify `cluster_key`, present the candidate columns from `edgetalk inspect` (`column | n_clusters | n_missing | top categories`) and **ask the user which column to use**.
   - Note that EdgeTalk automatically excludes missing (`NaN`/blank) cluster labels from default directions and logs the excluded count without shifting global observation indices.
2. **Directly Adjacent Directions (`directions`) & Compute Budget**:
   - If the user did not specify target cluster pairs, **never blindly run all `K × (K - 1)` off-diagonal pairs** on large datasets.
   - Show the **directly adjacent pairs (`n_direct_edges > 0`)** ranked by `n_direct_edges` (excluding zero-edge non-adjacent pairs and flagging `[low-contact]` pairs with `<10` edges or `<20` cells/side), together with the **estimated peak RAM (GB)** and **estimated runtime** for both fast global screening (`--skip-b2`) and full B2 scanning.
   - Ask the user which plan to run:
     - **(A)** Specific biological target directions (e.g. `Fibroblast->Epithelial`);
     - **(B)** Top-N boundary-richest directions by `n_direct_edges`;
     - **(C)** Two-stage workflow (recommended when `>8` adjacent directions): run fast `--skip-b2` (`run_b2=False`) across all adjacent directions first, review gate-passing hits, then run B2 only on selected directions;
     - **(D)** Full run (including B2) across all adjacent directions.
3. **Species, Gene IDs & Expression Matrix Scale (`adata.X`)**:
   - Confirm auto-inferred `species` (`human` vs `mouse`) and verify `candidate_pairs > 0`.
   - **Ensembl IDs**: If `adata.var_names` holds Ensembl IDs (`ENSG...`/`ENSMUSG...`) while gene symbols live in `adata.var["feature_name"]` (or `gene_symbols`, `gene_symbol`, `gene_name`, `symbol`), EdgeTalk automatically resolves symbols across core inference, DEG, module scores, and plots without mutating `adata`.
   - **Strict modality matrix scale check (catch silent mismatches!)**:
     - `lr`: expects **log-normalized** expression in `adata.X` (bundled `CellTalkDB`, `dis_thr=200.0`, `support_permutations=100000`, `support_seed=123`, `b2_seed=123`). If `adata.X` looks like raw integer counts or contains negative z-scored values, warn the user and check `adata.layers` / `adata.raw` (or confirm before normalizing an in-memory copy).
     - `metabolite`: expects **raw nonnegative RNA counts** in `adata.X` — **do NOT call `sc.pp.normalize_total()` or `sc.pp.log1p()`**. Pipeline: `raw RNA counts → MebocostEstimator (or adata.obsm[metabolite_obsm_key]) → independent full-matrix positive-entry Q95 scaling → joint competitive OT → BTES → Support → OT-Neff → B2` (`sensor_types=("Receptor", "Nuclear Receptor")`, `dis_thr=500.0`, `support_permutations=100000`, `support_seed=1`, `b2_seed=123`). If `adata.X` appears already log-normalized, **stop and check `adata.layers["counts"]` / `adata.raw`** with the user.
     - `mirna`: expects **linear integer RNA counts** in `adata.X` (or `rna_count_adata` / `rna_count_layer`, **do NOT log-normalize**) plus `mature_mirna` or `mirna_gene_proxy=True` (bundled `miRTalkDB`, `dis_thr=None`, `support_permutations=100000`, `support_seed=1`, `b2_seed=123`, `mirna_reference_scope="within_cluster"`, `mirna_lower_tail_threshold=0.05`).
4. **Multi-Slice Check & Spatial Coordinate Unit (all cutoffs are in μm)**:
   - If `edgetalk inspect` detects multi-value sample/slice columns (`sample`, `batch`, `library_id`, `slice`, `condition`), confirm whether the `.h5ad` contains multiple merged sections — **run EdgeTalk separately per tissue section** rather than across overlapping coordinates.
   - `spatial_key=None` auto-detects `spatial_um` → `spatial_nm` (÷1000) → `spatial_mm` (×1000) → `spatial`. `spatial_unit="auto"` converts only from explicit coordinate name or verifiable platform metadata in strict priority: (1) `microns_per_pixel`, (2) explicitly matched physical & pixel diameter (`spot_diameter_um`/`spot_diameter_fullres` or `bin_size_um`/`bin_size_fullres`, never assuming 55 or 65 μm), (3) verified 10x Visium hexagonal `array_row`/`array_col` lattice (100 μm pitch), (4) otherwise ask the user for `spatial_unit="um"|"mm"|"nm"` or `um_per_pixel=<float>` (e.g., `0.5` for Stereo-seq DNB, `0.12028` for CosMx `_px`).
5. **Compute Environment & Output Directory**:
   - **Slurm / large slices**: If `slurm_available` is true and estimated runtime `>10 min` or `n_obs > 30,000`, submit to a CPU compute node (never run heavy B2 on a login node) and keep `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` (automatic in `edgetalk` CLI). If estimated peak RAM approaches local machine RAM, reduce `--n-jobs` or use `--skip-b2` first.
   - **Output directory naming**: Use clean, descriptive directory paths requested by the user (e.g. `results/coad_lr`) — **do NOT auto-append timestamps**. If the target directory already exists, ask whether to resume/skip already completed directions or choose another output name rather than silently overwriting prior results.

## 2. Run Core Inference (CLI or Python)

Concise timed stage progress (`[Init 1/2]`, `[Init 2/2]`, `[1/4] OT & BTES`, `[2/4] Support & [3/4] OT-Neff`, `[4/4] B2`) prints automatically (`verbose=True`; pass `--quiet` or `verbose=False` to suppress).

### CLI (preferred for standalone reproducible runs)

```bash
# Ligand-Receptor
edgetalk run --h5ad input.h5ad --cluster-key annotation --modality lr --species human \
  --direction "Fibroblast->Epithelial" --n-jobs 4 --out results/coad_lr

# Metabolite-Sensor (raw counts in adata.X; add --skip-b2 for fast global screen across many directions)
edgetalk run --h5ad raw_counts.h5ad --cluster-key cell_type --modality metabolite --species human \
  --direction "Proliferative Tumor Cells->Tumor Cells" --n-jobs 4 --out results/ovarian_ms

# miRNA-Target (mature counts)
edgetalk run --h5ad rna_counts.h5ad --cluster-key region --modality mirna --species mouse \
  --mature-mirna mature_counts.tsv.gz --direction "Myofiber->Injury region" \
  --n-jobs 4 --out results/skm_mirna
```

### Python API

```python
import anndata as ad
import edgetalk as et

adata = ad.read_h5ad("input.h5ad")
model = et.EdgeTalk(adata, cluster_key="annotation", modality="lr", species="human", n_jobs=4)
res = model.run(directions=[("Fibroblast", "Epithelial")], output_dir="results/coad_lr")
```

For large multi-direction batch runs, save each direction into its own directory or skip already completed directions so long runs can resume safely if interrupted.

## 3. Summarize Outputs & Diagnose Zero-Hit Directions

Verify that `output_dir/` contains:
- `summary.csv`: `observed_transport_mass`, `null_transport_mass`, `BTES`, `support_p_mc` (raw), `support_p_bh` (BH-adjusted), `support_p_decision`, `sender_neff`, `receiver_neff`, `passed_gate`, `local_pvalue`, `observed_max_statistic`, `local_significant`, `n_local_components`.
- `directions/<sender>__to__<receiver>/transport/*.npz`: sparse CSR transport matrices for **every `BTES > 0` pair**.
- `directions/<sender>__to__<receiver>/b2/<pair>/complete.json` and `component_XX.npz`: B2 local hotspot components (`sender_obs_indices`, `receiver_obs_indices`, `node_ids`, `edge_weights`, `statistic`, `pvalue`).

**Always report a human-readable summary after inference:**
1. Present a concise ranked Top-hits table (sorted by `local_significant`, `passed_gate`, `BTES`) showing `direction`, `sender_feature–receiver_feature`, `BTES`, `support_p_mc`, `support_p_bh`, `sender_neff`, `receiver_neff`, `local_pvalue`, and `n_local_components`.
2. **If a direction has 0 gate-passing pairs**, explicitly diagnose the bottleneck stage instead of only saying "no significant pairs":
   - `0 active pairs` / `not_testable_no_direct_edges` → clusters lack direct kNN boundary edges or `dis_thr` is too small;
   - `0 BTES > 0` → observed boundary transport does not exceed uniform accessible-band null;
   - `support_p_mc < 0.05` but `support_p_bh >= 0.05` → suggestive raw support did not survive direction-wide BH correction (report raw count as exploratory);
   - `passed_support` but `not passed_neff` → too few effective boundary-contacting sender/receiver cells (`OT-Neff <= max(10, 0.001 * n)`).
3. Proactively offer a short next-step menu of downstream analyses/plots (e.g., smoothed hotspot map for top pairs, shared-interface cell-type map, circular communication network, receptor/sensor-controlled B2 hotspot DEG volcano, or boundary-distance gene profiles).

## 4. Downstream Analysis & Publication PDFs

### Cell-Density-Adaptive Smoothing Parameter Guide

Default smoothing parameters match high-resolution single-cell Xenium / Stereo-seq COAD & IS figures (`sigma_um=20.0`, `grid_um=10.0`, `min_local_density=0.02`, `mask_mode="pooled_density"`), and every parameter is user-overridable. Use the `Plot preset` from `edgetalk inspect` (based on `median_nn_um`) to adapt smoothing to tissue density:

| Tissue / Platform Density | Typical `med_nn` | Recommended `sigma_um` | `grid_um` | `min_local_density` | `boundary_sigma_um` / `max_gap_um` |
|---|---|---|---|---|---|
| Dense single-cell (Xenium COAD/Ovarian, Stereo-seq IS) | `8–18 µm` | `20.0` (default) | `10.0` | `0.02` | `20.0` / `60.0` (or `35.0` / `100.0` for sparser regions) |
| Medium-density single-cell / Visium HD 16 µm | `16–30 µm` | `30.0–50.0` | `15.0–18.0` | `0.02` | `30.0–35.0` / `80.0–100.0` |
| Spot-level Visium / Slide-seq / sparse tissue (e.g. SKM) | `55–100 µm` | `85.0–120.0` | `18.0–25.0` | `0.01–0.02` | `60.0–85.0` / `150.0–200.0` |

Always keep **identical** `grid_um`, `boundary_sigma_um`, `boundary_max_gap_um`, and `component_table` across communication hotspots, module/gene hotspots, and cell-type interface maps so boundary curves and B2 contours align pixel-for-pixel. Cell-type colors automatically read `adata.uns[f"{color_key}_colors"]` when present.

```python
res = et.RunResult.load("results/coad_lr")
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
