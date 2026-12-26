"""EdgeTalk: Spatial boundary-focused cell-cell communication across LR, M-S, and miRNA."""

__version__ = "1.0.0"

from .database import (
    DEFAULT_SENSOR_TYPES,
    LRDatabase,
    MetaboliteDatabase,
    MiRTalkDatabase,
    load_lr_database,
    load_metabolite_database,
    load_mirtalk_database,
    normalize_species,
)
from .downstream import (
    compare_hotspot_groups,
    compute_distance_expression_profile,
    compute_hotspot_deg,
    compute_module_scores,
    summarize_directions,
)
from .modalities import (
    MatureMiRNAData,
    MebocostEstimator,
    MetaboliteData,
    PreparedModality,
    load_metabolite_data_from_adata,
    prepare_lr_modality,
    prepare_metabolite_modality,
    prepare_mirna_modality,
    resolve_gene_names,
)
from .ot import compute_btes, solve_joint_ot
from .pipeline import DirectionResult, EdgeTalk, RunResult
from .plotting import (
    plot_cell_feature_spatial,
    plot_cluster_interface,
    plot_communication_chord,
    plot_communication_hotspot,
    plot_direction_summary_bars,
    plot_feature_heatmap,
    plot_feature_spatial,
    plot_gene_distance_profile,
    plot_gene_spatial,
    plot_group_ci_bars,
    plot_hotspot_deg_volcano,
    plot_interface_celltypes,
    plot_lr_hotspot,
    plot_module_spatial,
    plot_spatial_scatter_trend,
)
from .spatial import (
    InterfaceGeometry,
    ProductGraphGeometry,
    SpatialCoordInfo,
    SpatialGraph,
    build_spatial_graph,
    compute_pooled_field,
    compute_spatial_cost,
    extract_interface,
    point_to_interface_distance,
    prepare_b2_geometry,
    resolve_spatial_coordinates,
)
from .stats import (
    bh_fdr,
    direct_edge_support_test,
    effective_count,
    evaluate_gate,
    test_b2,
)

__all__ = [
    "__version__",
    # Core unified API
    "EdgeTalk",
    "RunResult",
    "DirectionResult",
    # Databases
    "DEFAULT_SENSOR_TYPES",
    "LRDatabase",
    "MetaboliteDatabase",
    "MiRTalkDatabase",
    "normalize_species",
    "load_lr_database",
    "load_metabolite_database",
    "load_mirtalk_database",
    # Modality preparation
    "MetaboliteData",
    "MatureMiRNAData",
    "PreparedModality",
    "MebocostEstimator",
    "load_metabolite_data_from_adata",
    "prepare_lr_modality",
    "prepare_metabolite_modality",
    "prepare_mirna_modality",
    "resolve_gene_names",
    # Spatial & interface
    "SpatialGraph",
    "SpatialCoordInfo",
    "ProductGraphGeometry",
    "InterfaceGeometry",
    "resolve_spatial_coordinates",
    "build_spatial_graph",
    "compute_spatial_cost",
    "prepare_b2_geometry",
    "compute_pooled_field",
    "extract_interface",
    "point_to_interface_distance",
    # OT & statistics
    "solve_joint_ot",
    "compute_btes",
    "bh_fdr",
    "direct_edge_support_test",
    "effective_count",
    "evaluate_gate",
    "test_b2",
    # Downstream
    "compute_module_scores",
    "compute_hotspot_deg",
    "compare_hotspot_groups",
    "compute_distance_expression_profile",
    "summarize_directions",
    # Plotting
    "plot_lr_hotspot",
    "plot_communication_hotspot",
    "plot_module_spatial",
    "plot_gene_spatial",
    "plot_feature_spatial",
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
