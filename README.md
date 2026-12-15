# EdgeTalk

**Which molecular signals are enriched across a tissue boundary, and where are their hotspots?**

EdgeTalk tests directed communication between two cell types or tissue regions in spatial transcriptomics data. It estimates enrichment for each molecular pair and maps local hotspots to the cells or spots involved. It supports human and mouse ligand–receptor, metabolite–sensor, and miRNA–target analyses.

[Install](#install) · [Use your data](#use-your-data) · [Read the results](#read-the-results) · [Python API](#python-api)

## Install

The **Python package** runs the analysis and provides the `edgetalk` command. The **optional Agent Skill** guides a coding agent through input checks, inference and plotting. Install both to work in natural language. For Python or terminal use, only the package is required.

### Ask your agent to install both

Open your analysis folder in Codex or Claude Code and paste this request.

> Use the EdgeTalk/ folder in this workspace. If it is missing, clone https://github.com/big-smart-Zhang/EdgeTalk.git into EdgeTalk/. Create a local Python 3.11 or 3.12 environment in .venv and install ./EdgeTalk. Install the edgetalk Skill from the same checkout's skills/edgetalk folder for this project. Run .venv/bin/edgetalk info and confirm that both SKILL.md and reference.md are in the project skill folder. Report the Git commit and Python executable.

<details>
<summary>Install manually on macOS or Linux</summary>

Run these commands with Git and Python 3.11 or 3.12 available.

```bash
git clone https://github.com/big-smart-Zhang/EdgeTalk.git
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./EdgeTalk
python -m pip check
edgetalk info
```

For agent use, choose one of the following project-local installations.

**Codex**

```bash
mkdir -p .agents/skills/edgetalk
cp EdgeTalk/skills/edgetalk/*.md .agents/skills/edgetalk/
```

**Claude Code**

```bash
mkdir -p .claude/skills/edgetalk
cp EdgeTalk/skills/edgetalk/*.md .claude/skills/edgetalk/
```

Run commands from the analysis folder that contains `EdgeTalk/` and `.venv/`. In a new terminal, reactivate the environment with `source .venv/bin/activate`. When updating, install the package and copy the Skill from the same revision.

</details>

### Check the installation

- **Package** — `edgetalk info` should list `lr`, `metabolite`, `mirna`, `human` and `mouse`. CellTalkDB, MEBOCOST and miRTalkDB ship with the package. Initial installation may need internet access for Python dependencies.
- **Skill** — Open the analysis folder in a new agent session. Look for `$edgetalk` in [Codex](https://developers.openai.com/codex/skills/) or `/edgetalk` in [Claude Code](https://code.claude.com/docs/en/skills). If the agent cannot find the command, point it to `.venv/bin/edgetalk`.

## Use your data

Start with one annotated spatial section in AnnData (`.h5ad`) format. The file names and group labels below are examples. Replace them with your own values.

| Modality | Expression in `adata.X` | Additional input | Default distance cutoff |
|---|---|---|---|
| Ligand–receptor (`lr`) | Log-normalized RNA expression | CellTalkDB included | 200 µm |
| Metabolite–sensor (`metabolite`) | Raw nonnegative RNA counts | Built-in MEBOCOST estimation or precomputed scores | 500 µm |
| miRNA–target (`mirna`) | Raw integer RNA counts | Matched mature miRNA table or explicit gene proxy | No fixed cutoff |

**Keep counts untransformed for metabolite and miRNA inference.** EdgeTalk scales the prepared sender and receiver matrices separately using their positive-entry 95th percentiles. The gene proxy uses host-gene expression when mature miRNA measurements are unavailable.

- **Labels** — Set `--cluster-key` to a column in `adata.obs`. Use its exact labels in `--direction`. Missing labels are excluded from the direction list. A label such as `Unassigned` remains a group.
- **Genes** — Use gene symbols in `adata.var_names`. For Ensembl IDs, provide a symbol column such as `adata.var["feature_name"]`. Check `gene_source` in the saved manifest.
- **Coordinates** — Prefer `adata.obsm["spatial_um"]` for coordinates already in micrometres. EdgeTalk also recognizes `spatial_nm` and `spatial_mm`. If `spatial` has no verifiable unit metadata, supply `--spatial-unit um` for known micrometres or `--um-per-pixel` with the calibrated pixel size.
- **Scope** — Run `edgetalk inspect --h5ad tissue.h5ad --cluster-key cell_type` first to see which ordered pairs actually have direct boundary edges, along with estimated peak memory and runtime. Omitting `--direction` tests all ordered pairs of distinct groups (with 20 groups this means 380 directions).

### Run one ligand–receptor analysis

This example assumes human tissue with log-normalized expression, a `cell_type` column and coordinates in `obsm["spatial_um"]`. Choose the exact sender and receiver labels from your file.

**With an agent** — Select the EdgeTalk Skill and paste this request.

> Inspect tissue.h5ad for cell labels, gene identifiers, expression scale and coordinate units. Ask me about any unresolved input assumptions. Run human ligand–receptor analysis from Fibroblast to Epithelial using cell_type. Save to results/lr and summarize the pairs that passed screening and those with significant local hotspots.

**In the terminal**

```bash
edgetalk run --h5ad tissue.h5ad --cluster-key cell_type \
  --species human --modality lr --direction "Fibroblast->Epithelial" \
  --n-jobs 4 --out results/lr
```

Open `results/lr/summary.csv` to [review the results](#read-the-results).

<details>
<summary>Pre-flight inspection in the terminal (labels, adjacent pairs, RAM/time estimate)</summary>

```bash
# Discover candidate cluster_key columns, species, expression scale, and coordinate units:
edgetalk inspect --h5ad tissue.h5ad --modality lr

# Enumerate directly adjacent cluster pairs (n_direct_edges > 0) and estimate RAM/runtime:
edgetalk inspect --h5ad tissue.h5ad --modality lr --cluster-key cell_type --n-jobs 4
```

</details>

### Other modalities

**Metabolite–sensor**

> Check ovarian_counts.h5ad for human raw RNA counts, gene symbols and spatial units. Use custom_cell_group to run Ciliated Epithelial Cells → Macrophages with built-in MEBOCOST estimation. Save to results/ovarian. Report the pairs with significant local hotspots and plot ATP–P2RX7 if it has a saved transport matrix.

**miRNA–target**

> Check that the cell IDs in muscle_counts.h5ad match mature_counts.tsv.gz. Run mouse miRNA–target analysis from Myofiber to Injury region using the cluster column and measured mature miRNAs. Save to results/muscle. Summarize the pairs passing the filters and list the localized components separately.

<details>
<summary>Equivalent inference commands for your own files</summary>

```bash
edgetalk run --h5ad ovarian_counts.h5ad --cluster-key custom_cell_group \
  --species human --modality metabolite \
  --direction "Ciliated Epithelial Cells->Macrophages" --out results/ovarian

edgetalk run --h5ad muscle_counts.h5ad --cluster-key cluster \
  --species mouse --modality mirna --mature-mirna mature_counts.tsv.gz \
  --direction "Myofiber->Injury region" --out results/muscle
```

For the mature miRNA table, put observation IDs in the first column and mature miRNA names in the header. Include every observation in the RNA file. Run `edgetalk run --help` for additional options.

</details>

## Read the results

Start with **`summary.csv`**. Each row represents one molecular pair in one direction.

| Question | What to check |
|---|---|
| Is transport enriched relative to the spatial null? | `BTES > 0` indicates enrichment. This alone does not establish significance. |
| Does the pair pass the screening criteria? | `passed_gate` combines positive BTES, direct-edge support and effective cell counts at both ends. Review `support_p_mc`, `support_p_bh`, `sender_neff` and `receiver_neff`. |
| Is there a significant local hotspot? | Check `local_status`, `local_pvalue` and `local_significant`. One pair can have several components, counted by `n_local_components`. |

The default screening rule uses BH-adjusted support. A pair can pass screening without a significant local component. Zero passing pairs is a valid outcome.

**`manifest.json`** records input choices, spatial scaling and analysis parameters. Keep the entire output folder to reload spatial results. The `directions/` subfolders contain sparse transport matrices for positive BTES pairs and local test results for pairs that reached B2.

## Python API

Reload the ligand–receptor results saved by the terminal command.

```python
import edgetalk as et

result = et.RunResult.load("results/lr")
print(result.summary.head())
print(result.significant.shape[0], "pairs passed screening")
print(result.local_significant.shape[0], "pairs with local hotspots")
```

<details>
<summary>Run the same direction directly in Python</summary>

```python
import anndata as ad
import edgetalk as et

adata = ad.read_h5ad("tissue.h5ad")
model = et.EdgeTalk(adata, cluster_key="cell_type", modality="lr", species="human", n_jobs=4)
result = model.run(
    directions=[("Fibroblast", "Epithelial")],
    output_dir="results/lr_python",
)
```

</details>

## Methods and interpretation

EdgeTalk compares observed and background transport using a shared spatial graph. It tests direct-edge support, checks that enough cells contribute on both sides and scans passing pairs for localized components. These results support hypotheses about spatial communication. Establishing binding or causality requires independent evidence.

See the [technical reference](skills/edgetalk/reference.md) for the statistical workflow, default parameters and output layout. The [Agent Skill](skills/edgetalk/SKILL.md) includes examples for plotting, module scores, hotspot differential expression and expression profiles by distance.

## License

The [MIT license](LICENSE) applies to EdgeTalk code. Consult the original sources for the terms governing the reference databases.
