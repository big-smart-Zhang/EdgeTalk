"""Bundled and custom interaction database loaders for EdgeTalk."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
import re
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

import pandas as pd

_SPECIES_ALIASES = {
    "human": "human",
    "homo sapiens": "human",
    "hs": "human",
    "hsa": "human",
    "mouse": "mouse",
    "mus musculus": "mouse",
    "mm": "mouse",
    "mmu": "mouse",
}
_MIRTALK_SPECIES = {"human": "Human", "mouse": "Mouse"}
_HMDB_RE = re.compile(r"^HMDB\d+$")
_REGULATION_MAP = {"positive": "positive", "negative": "negative"}

DEFAULT_SENSOR_TYPES: Tuple[str, ...] = ("Receptor", "Nuclear Receptor")


def normalize_species(species: str) -> str:
    """Normalize species aliases to 'human' or 'mouse'."""
    key = str(species).strip().lower().replace("_", " ")
    if key not in _SPECIES_ALIASES:
        raise ValueError(f"Unsupported species {species!r}; expected 'human' or 'mouse'.")
    return _SPECIES_ALIASES[key]


def _data_path(*parts: str):
    return resources.files("edgetalk").joinpath("data", *parts)


@dataclass(frozen=True)
class LRDatabase:
    """Ligand-receptor database table."""

    species: str
    interactions: pd.DataFrame  # columns: ligand, receptor[, pathway]
    source: str = "CellTalkDB"


@dataclass(frozen=True)
class MetaboliteDatabase:
    """MEBOCOST enzyme-reaction and metabolite-sensor tables."""

    species: str
    reactions: pd.DataFrame  # metabolite, HMDB_ID, reaction, gene, direction
    sensors: pd.DataFrame  # metabolite_id, metabolite_name, sensor, sensor_type
    sensor_types: Optional[Tuple[str, ...]]
    source: str = "MEBOCOST"


@dataclass(frozen=True)
class MiRTalkDatabase:
    """Directional miRTalkDB mature-miRNA, host-gene, and target interactions."""

    species: str
    interactions: pd.DataFrame  # miRNA, miRNA_mature, target_gene, regulation
    source_mappings: pd.DataFrame  # miRNA, miRNA_mature, gene
    conflicting_targets: Tuple[str, ...]
    source: str = "miRTalkDB"


def load_lr_database(
    species: str = "human",
    custom_db: Optional[pd.DataFrame | str | Path] = None,
) -> LRDatabase:
    """Load bundled CellTalkDB or a custom ligand-receptor table."""
    sp = normalize_species(species)
    if custom_db is None:
        res = _data_path("CellTalkDB", sp, "lr_db.csv")
        with resources.as_file(res) as path:
            raw = pd.read_csv(path)
        source = "CellTalkDB"
    elif isinstance(custom_db, pd.DataFrame):
        raw = custom_db.copy()
        source = "custom"
    else:
        raw = pd.read_csv(custom_db)
        source = str(custom_db)

    col_map = {c.strip().lower(): c for c in raw.columns}
    lig_col = col_map.get("ligand") or col_map.get("ligand_gene_symbol") or col_map.get("source")
    rec_col = col_map.get("receptor") or col_map.get("receptor_gene_symbol") or col_map.get("target")
    if lig_col is None or rec_col is None:
        raise ValueError("LR database must contain 'ligand' and 'receptor' columns.")

    out = pd.DataFrame({
        "ligand": raw[lig_col].astype(str).str.strip(),
        "receptor": raw[rec_col].astype(str).str.strip(),
    })
    if "pathway" in col_map:
        out["pathway"] = raw[col_map["pathway"]].astype(str).str.strip()
    out = out[(out["ligand"] != "") & (out["receptor"] != "") & (out["ligand"] != "nan") & (out["receptor"] != "nan")]
    out = out.drop_duplicates(["ligand", "receptor"]).reset_index(drop=True)
    return LRDatabase(species=sp, interactions=out, source=source)


def _sensor_type_terms(value: str) -> Tuple[str, ...]:
    return tuple(t.strip().casefold() for t in str(value).split(";") if t.strip())


def _normalize_sensor_types(
    sensor_types: Optional[str | Sequence[str]],
) -> Optional[Tuple[str, ...]]:
    if sensor_types is None:
        return None
    vals = (sensor_types,) if isinstance(sensor_types, str) else tuple(sensor_types)
    norm = tuple(str(v).strip().casefold() for v in vals if str(v).strip())
    if not norm:
        raise ValueError("sensor_types cannot be empty.")
    if "all" in norm:
        if len(norm) != 1:
            raise ValueError("sensor_types='all' cannot be combined with other terms.")
        return None
    return norm


def load_metabolite_database(
    species: str = "human",
    *,
    sensor_types: Optional[str | Sequence[str]] = DEFAULT_SENSOR_TYPES,
    custom_sensors: Optional[pd.DataFrame | str | Path] = None,
    custom_reactions: Optional[pd.DataFrame | str | Path] = None,
) -> MetaboliteDatabase:
    """Load bundled MEBOCOST reaction and sensor databases."""
    sp = normalize_species(species)
    if custom_reactions is None:
        res = _data_path("mebocost_db", sp, "metabolite_associated_gene_reaction_HMDB_summary.tsv")
        with resources.as_file(res) as path:
            rxn_raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    elif isinstance(custom_reactions, pd.DataFrame):
        rxn_raw = custom_reactions.copy()
    else:
        rxn_raw = pd.read_csv(custom_reactions, sep="\t", dtype=str, keep_default_na=False)

    rxn_cols = {c.strip().lower(): c for c in rxn_raw.columns}
    reactions = pd.DataFrame({
        "metabolite": rxn_raw[rxn_cols["metabolite"]].astype(str).str.strip(),
        "HMDB_ID": rxn_raw[rxn_cols["hmdb_id"]].astype(str).str.strip().str.upper(),
        "reaction": rxn_raw[rxn_cols["reaction"]].astype(str).str.strip(),
        "gene": rxn_raw[rxn_cols["gene"]].astype(str).str.strip(),
        "direction": rxn_raw[rxn_cols["direction"]].astype(str).str.strip().str.lower(),
    })

    if custom_sensors is None:
        res = _data_path("mebocost_db", sp, "met_sensor.tsv")
        with resources.as_file(res) as path:
            sen_raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    elif isinstance(custom_sensors, pd.DataFrame):
        sen_raw = custom_sensors.copy()
    else:
        sen_raw = pd.read_csv(custom_sensors, sep="\t", dtype=str, keep_default_na=False)

    sen_cols = {c.strip().lower(): c for c in sen_raw.columns}
    id_col = sen_cols.get("hmdb_id") or sen_cols.get("metabolite_id")
    name_col = sen_cols.get("standard_metname") or sen_cols.get("metabolite_name") or sen_cols.get("metname")
    gene_col = sen_cols.get("gene_name") or sen_cols.get("sensor")
    type_col = sen_cols.get("annotation") or sen_cols.get("sensor_type")
    if not all((id_col, name_col, gene_col, type_col)):
        raise ValueError("MEBOCOST sensor table is missing required columns.")

    sensors = pd.DataFrame({
        "metabolite_id": sen_raw[id_col].astype(str).str.strip().str.upper(),
        "metabolite_name": sen_raw[name_col].astype(str).str.strip(),
        "sensor": sen_raw[gene_col].astype(str).str.strip(),
        "sensor_type": sen_raw[type_col].astype(str).str.strip(),
    })
    if not sensors["metabolite_id"].map(_HMDB_RE.fullmatch).all():
        raise ValueError("Invalid HMDB accession in MEBOCOST sensor table.")

    allowed = _normalize_sensor_types(sensor_types)
    if allowed is not None:
        allowed_set = set(allowed)
        mask = sensors["sensor_type"].map(lambda v: bool(allowed_set.intersection(_sensor_type_terms(v))))
        sensors = sensors.loc[mask].reset_index(drop=True)
        if sensors.empty:
            raise ValueError("sensor_types excluded all MEBOCOST sensor interactions.")

    return MetaboliteDatabase(
        species=sp,
        reactions=reactions,
        sensors=sensors,
        sensor_types=allowed,
    )


def _iter_mirtalk_chunks(species_title: str) -> Iterator[pd.DataFrame]:
    res = _data_path("miRTalkDB", "mir2tar.csv.gz")
    with resources.as_file(res) as path:
        reader = pd.read_csv(path, compression="gzip", dtype=str, keep_default_na=False, chunksize=100_000)
        for chunk in reader:
            sub = chunk.loc[chunk["species"].str.strip() == species_title, ["miRNA", "miRNA_mature", "target_gene", "regulation"]].copy()
            if sub.empty:
                continue
            for col in ("miRNA", "miRNA_mature", "target_gene"):
                sub[col] = sub[col].str.strip()
            sub["regulation"] = sub["regulation"].str.strip().str.lower().map(_REGULATION_MAP)
            sub = sub.dropna(subset=["regulation"])
            sub = sub[(sub["miRNA"] != "") & (sub["miRNA_mature"] != "") & (sub["target_gene"] != "")]
            if not sub.empty:
                yield sub


def load_mirtalk_database(
    species: str = "mouse",
    *,
    target_genes: Optional[Sequence[str]] = None,
    mature_mirnas: Optional[Sequence[str]] = None,
) -> MiRTalkDatabase:
    """Load directional miRTalkDB interactions after removing dual-direction targets."""
    sp = normalize_species(species)
    sp_title = _MIRTALK_SPECIES[sp]
    target_set = None if target_genes is None else frozenset(str(g).strip() for g in target_genes if str(g).strip())
    mature_set = None if mature_mirnas is None else frozenset(str(m).strip() for m in mature_mirnas if str(m).strip())

    # Pass 1: find all selected-species targets with both positive and negative records.
    dirs_by_target: Dict[str, set[str]] = {}
    for chunk in _iter_mirtalk_chunks(sp_title):
        for tg, reg in zip(chunk["target_gene"], chunk["regulation"]):
            dirs_by_target.setdefault(tg, set()).add(reg)
    conflicts = frozenset(tg for tg, dirs in dirs_by_target.items() if len(dirs) > 1)

    # Pass 2: collect deduplicated non-conflicting records in source order.
    records = []
    seen = set()
    for chunk in _iter_mirtalk_chunks(sp_title):
        sub = chunk.loc[~chunk["target_gene"].isin(conflicts)]
        if target_set is not None:
            sub = sub.loc[sub["target_gene"].isin(target_set)]
        if mature_set is not None:
            sub = sub.loc[sub["miRNA_mature"].isin(mature_set)]
        for rec in sub.itertuples(index=False, name=None):
            key = (rec[1], rec[2], rec[3])  # (miRNA_mature, target_gene, regulation)
            if key not in seen:
                seen.add(key)
                records.append(rec)
    if not records:
        raise ValueError("miRTalkDB filtering produced no non-conflicting records.")
    interactions = pd.DataFrame(records, columns=["miRNA", "miRNA_mature", "target_gene", "regulation"])

    info_res = _data_path("miRTalkDB", "mir_info.csv")
    with resources.as_file(info_res) as path:
        info_raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    info = info_raw.loc[info_raw["species"].str.strip() == sp_title, ["miRNA", "miRNA_mature", "gene"]].copy()
    for col in ("miRNA", "miRNA_mature", "gene"):
        info[col] = info[col].str.strip()
    selected_matures = set(interactions["miRNA_mature"])
    info = info.loc[info["miRNA_mature"].isin(selected_matures) & (info["gene"] != "")].reset_index(drop=True)

    return MiRTalkDatabase(
        species=sp,
        interactions=interactions,
        source_mappings=info,
        conflicting_targets=tuple(sorted(conflicts)),
    )


__all__ = [
    "DEFAULT_SENSOR_TYPES",
    "LRDatabase",
    "MetaboliteDatabase",
    "MiRTalkDatabase",
    "normalize_species",
    "load_lr_database",
    "load_metabolite_database",
    "load_mirtalk_database",
]
