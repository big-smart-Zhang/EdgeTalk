# EdgeTalk

**EdgeTalk** is a unified spatial boundary-focused cell–cell communication inference package spanning three molecular modalities:

- **Ligand–Receptor (`modality="lr"`)** — bundled `CellTalkDB` (human & mouse)
- **Metabolite–Sensor (`modality="metabolite"`)** — bundled `MEBOCOST` enzyme reactions & receptor/nuclear-receptor sensors (human & mouse)
- **miRNA–Target (`modality="mirna"`)** — bundled `miRTalkDB` directional mature-miRNA and host-gene-proxy interactions (human & mouse)

All three modalities share one streamlined 10-file architecture:
`signal preparation -> sparse joint competitive OT + accessible-band uniform null -> BTES -> distance-stratified direct-edge support test (raw + BH) -> dual-end OT-Neff gate -> shared B2 local spatial hotspot test`.

---

## Installation

```bash
git clone https://github.com/big-smart-Zhang/EdgeTalk.git
cd EdgeTalk
pip install -e .
```

All three reference databases (`CellTalkDB`, `MEBOCOST`, `miRTalkDB`) are bundled inside `edgetalk/data/` so installation works offline out of the box.

---

## Package Structure (10 Python Files)

| Module | Responsibility |
|---|---|
| `edgetalk/__init__.py` | Public API exports and package version |
| `edgetalk/database.py` | Bundled/custom `CellTalkDB`, `MEBOCOST`, and `miRTalkDB` loaders |
| `edgetalk/modalities.py` | Unified `PreparedModality` builders for LR, M–S (`MebocostEstimator` + Q95), and miRNA (mature / gene proxy + NB zero-only screening + Q95) |
| `edgetalk/spatial.py` | Global kNN spatial graph, shortest-path OT cost `M_sp`, B2 4D product geometry, and shared Gaussian density-equality interface contours |
| `edgetalk/ot.py` | Bipartite connected-component sparse joint competitive unbalanced OT, accessible-band uniform null OT, and `BTES` |
| `edgetalk/stats.py` | Distance-stratified direct-edge Monte Carlo support test (`support_p_mc` & `support_p_bh`), dual-end Kish `OT-Neff`, and shared `B2` local hotspot test |
| `edgetalk/pipeline.py` | Unified `EdgeTalk`, `DirectionResult`, and `RunResult` with disk save/reload |
| `edgetalk/downstream.py` | Population z-scored module scores, B2 local hotspot vs non-hotspot DEG (including optional receptor/sensor-positive controls), hotspot group CI comparisons, boundary-distance gene expression profiles, and direction summaries |
| `edgetalk/plotting.py` | Eleven publication-grade PDF-ready visualization functions (smoothed hotspots, shared interface cell types, single-cell spatial scatter, circular chord networks, summary/CI bars, volcano, heatmap, distance & scatter trends) |
| `edgetalk/cli.py` | `edgetalk` command-line interface (`run`, `deg`, `distance`, `plot`, `info`) |

---

## Quick Start (Python)

### 1. Ligand–Receptor (`lr`)

```python
import anndata as ad
import edgetalk as et

adata = ad.read_h5ad("tissue.h5ad")  # log-normalized expression in X; spatial coords auto-converted to μm
model = et.EdgeTalk(
    adata,
    cluster_key="annotation",
    modality="lr",
    species="human",
    # spatial_key=None (auto: spatial_um -> spatial_nm -> spatial_mm -> spatial)
    # spatial_unit="auto" (or "um", "nm", "mm", "pixel")
    # um_per_pixel=None (e.g., 0.5 for raw Stereo-seq DNB, 0.12028 for CosMx px)
)
result = model.run(directions=[("Fibroblast", "Epithelial")], output_dir="results/lr_run")
print(result.significant.head())
```

### 2. Metabolite–Sensor (`metabolite`)

```python
model = et.EdgeTalk(
    adata,                      # raw nonnegative RNA counts in adata.X (do NOT normalize_total/log1p; auto Q95-scaled)
    cluster_key="cell_type",
    modality="metabolite",
    species="human",
    # Uses built-in MebocostEstimator automatically (auto-resolves adata.var["feature_name"] if var_names are Ensembl IDs),
    # or pass metabolite_obsm_key="edgetalk_metabolite_scores"
    sensor_types=("Receptor", "Nuclear Receptor"),
    dis_thr=500.0,
)
result = model.run(output_dir="results/ms_run")
```

### 3. miRNA–Target (`mirna`, mature measurement or host-gene proxy)

```python
import pandas as pd

mature_df = pd.read_csv("mature_counts.tsv.gz", sep="\t", index_col=0)
mature = et.MatureMiRNAData(
    matrix=mature_df.loc[adata.obs_names].to_numpy(dtype=float),
    mature_features=tuple(mature_df.columns),
    obs_names=tuple(adata.obs_names),
)
model = et.EdgeTalk(
    adata,                      # linear integer RNA counts in adata.X (or pass rna_count_adata / rna_count_layer)
    cluster_key="region",
    modality="mirna",
    species="mouse",
    mature_mirna=mature,        # or mirna_gene_proxy=True
    mirna_reference_scope="within_cluster",
    mirna_lower_tail_threshold=0.05,
)
result = model.run(directions=[("Myofiber", "Injury region")], output_dir="results/mirna_run")
```

---

## Output Schema

Every `DirectionResult` and saved `output_dir/` contains:

- `summary.csv` — all tested pairs with:
  - `observed_transport_mass`, `null_transport_mass`, `BTES`
  - `support_p_mc` (raw Monte Carlo p-value), `support_p_bh` (BH-adjusted q-value), `support_p_decision`, `support_z`, `support_fold_enrichment`
  - `sender_neff`, `receiver_neff`, `sender_neff_threshold`, `receiver_neff_threshold`, `passed_support`, `passed_neff`, `passed_gate`
  - `local_pvalue`, `observed_max_statistic`, `local_significant`, `n_local_components`, `local_status`
- `directions/<sender>__to__<receiver>/transport/*.npz` — sparse `(n_sender, n_receiver)` CSR transport matrices for **all `BTES > 0` pairs**
- `directions/<sender>__to__<receiver>/b2/<pair>/complete.json` and `component_XX.npz` — B2 local hotspot p-values, statistics, node IDs, sender/receiver observation indices, and edge weights

Reload any saved run with `res = et.RunResult.load("results/lr_run")`.

---

## Downstream Analysis & Publication Plots

All spatial plots share the **exact same** two-region Gaussian density-equality boundary (`et.extract_interface`) and B2 dashed haloed contours, and automatically respect `adata.uns[f"{color_key}_colors"]`. Default smoothing parameters match dense single-cell spatial data (`sigma_um=20`, `grid_um=10`, `min_local_density=0.02`, `mask_mode="pooled_density"`) and can be tuned for lower-density arrays (e.g. `sigma_um=35–50`, `grid_um=15–20` for Visium HD; `sigma_um=60–100`, `grid_um=25–40` for spot-level Visium).

```python
coords, _ = et.resolve_spatial_coordinates(adata, "spatial_um")
iface = et.extract_interface(coords, adata.obs["annotation"], "Fibroblast", "Epithelial")
d_res = result.get_direction("Fibroblast", "Epithelial")

# 1. Communication smoothed hotspot map (+ B2 contours & optional shared interface)
et.plot_lr_hotspot(adata, "PLAU", "PLAUR", direction_result=d_res,
                   boundary=False, component_style="contour", output="plau_plaur_hotspot")

# 2. Single-gene or module-score smoothed hotspot map (exact same B2 contours & boundary)
mods = et.compute_module_scores(adata, {"Adhesion_Receptor": ["ITGA5", "ITGB1", "PLAUR"]})
et.plot_module_hotspot(adata, mods["Adhesion_Receptor"], clusters="Epithelial",
                       cluster_key="annotation", interface=iface,
                       b2_components=result.get_b2_components("Fibroblast", "Epithelial", "PLAU", "PLAUR"),
                       component_top_n=10, component_options={"halo_color": "black"},
                       output="module_hotspot")

# 3. Spatial cell-type distribution on the exact same interface & B2 contours (prefers adata.uns colors)
et.plot_cluster_interface(adata, "Fibroblast", "Epithelial", cluster_key="annotation",
                          color_key="cell_type", interface=iface, show_components=True,
                          b2_components=result.get_b2_components("Fibroblast", "Epithelial", "PLAU", "PLAUR"),
                          output="celltypes_interface")

# 4. Unsmoothed single-cell feature spatial scatter on the same interface
et.plot_cell_feature_spatial(adata, "PLAUR", cluster_key="annotation",
                             clusters=["Fibroblast", "Epithelial"], interface=iface,
                             output="plaur_single_cell")

# 5. Multi-sample or single-sample communication summary bar chart
agg = et.summarize_directions(result, only_significant=True, sample_label="Day2")
et.plot_direction_summary_bars(agg, save_path="direction_bars.pdf")

# 6. Circular curved-edge cell-type communication network (all clusters, sender-colored arcs)
et.plot_communication_chord(agg, adata=adata, cluster_key="annotation",
                            arrows=False, save_path="communication_chord.pdf")

# 7. Hotspot vs non-hotspot group mean ± 95% CI bar plot with Mann–Whitney P brackets
ci_df = et.compare_hotspot_groups(mods, hot_mask, ctrl_mask, alternative="greater")
et.plot_group_ci_bars(ci_df, ylabel="Mean module score", save_path="module_ci_bars.pdf")

# 8. Local hotspot vs non-hotspot DEG & volcano plot (with optional receptor/sensor-positive control)
deg = et.compute_hotspot_deg(adata, d_res, "PLAU", "PLAUR", role="receiver", control_feature="PLAUR")
et.plot_hotspot_deg_volcano(deg, save_path="hotspot_deg_volcano.pdf")

# 9. Single-gene expression vs boundary-distance line plot across samples
prof = et.compute_distance_expression_profile(
    {"Sham": adata_sham, "MCAO": adata_mcao},
    gene="Nlgn1", cluster_key="region", target_cluster="Striatum", reference_cluster="White matter",
)
et.plot_gene_distance_profile(prof, save_path="nlgn1_distance.pdf")

# 10 & 11. Feature-by-direction heatmap and grouped scatter-trend plots
et.plot_feature_heatmap(count_matrix_df, save_path="target_heatmap.pdf")
et.plot_spatial_scatter_trend(scatter_df, x="dist_um", y="expr", group_col="day", save_path="scatter_trend.pdf")
```

---

## CLI & Agent Skill

Run from the terminal:

```bash
edgetalk run --h5ad tissue.h5ad --cluster-key annotation --modality lr --species human \
  --direction "Fibroblast->Epithelial" --out results/coad
edgetalk plot --kind hotspot --run-dir results/coad --h5ad tissue.h5ad \
  --sender Fibroblast --receiver Epithelial --sender-feature PLAU --receiver-feature PLAUR \
  --pdf results/coad/plau_plaur.pdf
```

An Agent Skill (`skills/edgetalk/SKILL.md` + `skills/edgetalk/reference.md`) is included in this repository so coding/research agents can invoke EdgeTalk directly for end-to-end spatial boundary communication workflows.

---

## Interpretation Note

EdgeTalk identifies spatially enriched boundary communication candidates and localized tissue hotspots from spatial transcriptomics (and optional metabolite/miRNA measurements). Statistical significance supports spatial association hypotheses rather than direct biochemical binding or causal proof; orthogonal validation (e.g., protein imaging or perturbation) is recommended for mechanistic conclusions.
