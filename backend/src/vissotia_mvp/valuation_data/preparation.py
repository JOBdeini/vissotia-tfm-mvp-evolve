"""Limpieza e identificación de anuncios a partir de las reglas de la Entrega 02."""

import hashlib
import re
import unicodedata
from datetime import date

import numpy as np
import pandas as pd

from vissotia_mvp.valuation_data.contract import BOOLEAN_COLUMNS, OUTPUT_COLUMNS

BOOLEAN_TRUE_VALUES = {"1", "si", "sí", "true", "verdadero", "yes", "x"}
BOOLEAN_FALSE_VALUES = {"0", "no", "false", "falso"}

SOURCE_REQUIRED_COLUMNS = {
    "operacion",
    "tipologia",
    "municipio",
    "provincia",
    "latitud",
    "longitud",
    "fecha_de_creacion",
    "superficie",
    "precio",
    "origen_dataset",
}


def normalize_column(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def normalize_boolean(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in BOOLEAN_TRUE_VALUES:
        return 1.0
    if text in BOOLEAN_FALSE_VALUES:
        return 0.0
    return np.nan


def is_unknown_boolean(value: object) -> bool:
    """Distingue un valor desconocido de una ausencia declarada."""
    if pd.isna(value) or not str(value).strip():
        return False
    text = str(value).strip().lower()
    return text not in BOOLEAN_TRUE_VALUES | BOOLEAN_FALSE_VALUES


def normalize_floor(value: object) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if not text:
        return np.nan
    if "bajo" in text:
        return 0.0
    if "entreplanta" in text:
        return 0.5
    if "atico" in normalize_column(text):
        match = re.search(r"-?\d+(?:[.,]\d+)?", text)
        return float(match.group(0).replace(",", ".")) if match else np.nan
    match = re.search(r"-?\d+(?:[.,]\d+)?", text)
    return float(match.group(0).replace(",", ".")) if match else np.nan


def normalize_attic(value: object) -> float:
    """Separa la condición de ático de la altura numérica del inmueble."""
    if pd.isna(value) or not str(value).strip():
        return np.nan
    return float("atico" in normalize_column(str(value)))


def validate_source_columns(frame: pd.DataFrame, context: str = "fuente") -> None:
    """Falla pronto si la fuente no contiene el contrato mínimo de entrada."""
    missing = sorted(SOURCE_REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Faltan columnas obligatorias en {context}: " + ", ".join(missing))


def stable_observation_id(row: pd.Series) -> str:
    """Genera un identificador técnico que no depende del precio objetivo.

    Siempre que existe referencia o URL, ``_identity_basis`` contiene su
    versión normalizada. Si ambas faltan se usa una huella de atributos no
    personales. El valor original nunca se exporta al Gold.
    """
    identity_basis = row.get("_identity_basis")
    if pd.isna(identity_basis) or not str(identity_basis).strip():
        fallback = [
            row.get("fecha_publicacion"),
            row.get("municipio"),
            row.get("distrito"),
            row.get("barrio"),
            row.get("tipologia"),
            row.get("superficie_m2"),
            row.get("dormitorios"),
            row.get("banos"),
            row.get("latitud_aprox"),
            row.get("longitud_aprox"),
        ]
        identity_basis = "fallback|" + "|".join(
            "" if pd.isna(value) else str(value) for value in fallback
        )
    parts = [row.get("origen_dataset"), identity_basis]
    raw = "|".join("" if pd.isna(value) else str(value) for value in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def fallback_identity_basis(row: pd.Series) -> str:
    """Crea una identidad de último recurso para la extracción actual.

    El número de fila solo se incorpora cuando la fuente carece tanto de
    referencia como de URL. Así se mantiene unicidad sin mezclar el precio.
    """
    parts = [
        row.get("fecha_publicacion"),
        row.get("municipio"),
        row.get("distrito"),
        row.get("barrio"),
        row.get("tipologia"),
        row.get("superficie_m2"),
        row.get("dormitorios"),
        row.get("banos"),
        row.get("latitud_aprox"),
        row.get("longitud_aprox"),
        row.get("_source_row_number"),
    ]
    return "fallback|" + "|".join("" if pd.isna(value) else str(value) for value in parts)


def normalized_identity_series(frame: pd.DataFrame) -> pd.Series:
    """Prioriza referencia y usa URL como alternativa, solo en memoria."""
    empty = pd.Series(pd.NA, index=frame.index, dtype="string")
    reference = frame.get("referencia", empty).astype("string").str.strip()
    url = frame.get("url", empty).astype("string").str.strip()
    reference = reference.mask(reference.eq(""))
    url = url.mask(url.eq(""))
    return ("ref|" + reference).fillna("url|" + url)


def build_silver(
    bronze: pd.DataFrame, extraction_date: str
) -> tuple[pd.DataFrame, dict[str, object]]:
    extraction_date = date.fromisoformat(extraction_date).isoformat()
    frame = bronze.copy()
    validate_source_columns(frame, context="dataset Bronze combinado")
    initial_rows = len(frame)

    # La URL y la referencia solo se usan para deduplicar e identificar en
    # memoria. Las filas sin ambas claves se conservan para evitar colapsarlas.
    frame = frame.assign(_identity_basis=normalized_identity_series(frame))
    has_identity = frame["_identity_basis"].notna()
    keyed = frame.loc[has_identity].drop_duplicates(
        subset=["origen_dataset", "_identity_basis"], keep="first"
    )
    unkeyed = frame.loc[~has_identity]
    frame = pd.concat([keyed, unkeyed]).sort_index()
    after_deduplication = len(frame)
    rows_without_identity = int((~has_identity).sum())

    numeric_map = {
        "c_p": "codigo_postal",
        "latitud": "latitud_aprox",
        "longitud": "longitud_aprox",
        "dormitorios": "dormitorios",
        "banos": "banos",
        "superficie": "superficie_m2",
        "dias": "dias_publicado",
        "precio": "precio_objetivo_eur",
    }
    for source, target in numeric_map.items():
        frame[target] = pd.to_numeric(
            frame.get(source, pd.Series(np.nan, index=frame.index)), errors="coerce"
        )

    frame["codigo_postal"] = frame["codigo_postal"].round().astype("Int64")
    frame["latitud_aprox"] = frame["latitud_aprox"].round(3)
    frame["longitud_aprox"] = frame["longitud_aprox"].round(3)
    source_floor = frame.get("planta", pd.Series(pd.NA, index=frame.index, dtype="string"))
    frame["planta_num"] = source_floor.map(normalize_floor)
    frame["es_atico"] = source_floor.map(normalize_attic).astype("Int64")
    publication_timestamp = pd.to_datetime(
        frame.get("fecha_de_creacion"), format="mixed", errors="coerce"
    )
    frame["fecha_publicacion"] = publication_timestamp.dt.strftime("%Y-%m-%d").astype("string")
    frame["fecha_extraccion"] = extraction_date

    unknown_boolean_counts: dict[str, int] = {}
    for column in BOOLEAN_COLUMNS:
        source = frame.get(column, pd.Series(pd.NA, index=frame.index))
        unknown_boolean_counts[column] = int(source.map(is_unknown_boolean).sum())
        frame[column] = source.map(normalize_boolean).astype("Int64")

    for column in [
        "operacion",
        "tipologia",
        "municipio",
        "provincia",
        "distrito",
        "barrio",
        "conservacion",
        "demanda",
    ]:
        frame[column] = (
            frame.get(column, pd.Series(index=frame.index, dtype="string"))
            .astype("string")
            .str.strip()
            .mask(lambda values: values.eq(""))
        )

    extraction_timestamp = pd.Timestamp(extraction_date)

    rules = {
        "fecha_publicacion_valida": publication_timestamp.notna(),
        "fecha_no_posterior_extraccion": (
            publication_timestamp.notna()
            & publication_timestamp.dt.normalize().le(extraction_timestamp)
        ),
        "tipologia_obligatoria": frame["tipologia"].notna(),
        "municipio_obligatorio": frame["municipio"].notna(),
        "provincia_obligatoria": frame["provincia"].notna(),
        "origen_dataset_obligatorio": frame["origen_dataset"].notna(),
        "coordenadas_validas": (
            frame["latitud_aprox"].between(-90, 90) & frame["longitud_aprox"].between(-180, 180)
        ),
        "operacion_venta": frame["operacion"].str.casefold().eq("venta"),
        "precio_superior_10000": frame["precio_objetivo_eur"].gt(10_000),
        "superficie_entre_15_y_1000": frame["superficie_m2"].between(15, 1_000),
        "dormitorios_entre_0_y_15_o_nulo": (
            frame["dormitorios"].isna() | frame["dormitorios"].between(0, 15)
        ),
        "banos_entre_0_y_10_o_nulo": (frame["banos"].isna() | frame["banos"].between(0, 10)),
    }
    valid = pd.Series(True, index=frame.index)
    sequential_rejections: dict[str, int] = {}
    for name, rule in rules.items():
        rule = rule.fillna(False)
        sequential_rejections[name] = int((valid & ~rule).sum())
        valid &= rule
    independent_failures = {name: int((~rule.fillna(False)).sum()) for name, rule in rules.items()}
    frame = frame.loc[valid].copy()
    after_quality_filters = len(frame)

    missing_identity = frame["_identity_basis"].isna()
    frame.loc[missing_identity, "_identity_basis"] = frame.loc[missing_identity].apply(
        fallback_identity_basis, axis=1
    )
    frame["id_observacion"] = frame.apply(stable_observation_id, axis=1)
    frame = frame.drop_duplicates(subset=["id_observacion"], keep="first")

    quality = {
        "filas_bronze": initial_rows,
        "filas_tras_deduplicacion": after_deduplication,
        "duplicados_eliminados": initial_rows - after_deduplication,
        "filas_sin_referencia_ni_url": rows_without_identity,
        "valores_binarios_desconocidos_por_columna": unknown_boolean_counts,
        "aticos_detectados": int(frame["es_atico"].eq(1).sum()),
        "fallos_independientes_por_regla": independent_failures,
        "descartes_secuenciales_por_regla": sequential_rejections,
        "filas_tras_filtros_calidad": after_quality_filters,
        "filas_silver": len(frame),
        "fecha_extraccion_declarada": extraction_date,
    }
    silver = frame.loc[:, [*OUTPUT_COLUMNS, "_source_file", "_source_row_number"]].copy()
    return silver, quality
