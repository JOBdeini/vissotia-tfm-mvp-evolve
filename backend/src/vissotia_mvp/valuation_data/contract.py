"""Contrato Gold adaptado de la Entrega 02 de VISSOTIA."""

import json

import pandas as pd

BOOLEAN_COLUMNS = [
    "aire_acondicionado",
    "ascensor",
    "garaje",
    "trastero",
    "terraza",
    "piscina",
    "zonas_verdes",
    "zona_deportiva",
]

GOLD_REQUIRED_NON_NULL = {
    "id_observacion",
    "fecha_publicacion",
    "fecha_extraccion",
    "operacion",
    "tipologia",
    "municipio",
    "provincia",
    "latitud_aprox",
    "longitud_aprox",
    "superficie_m2",
    "origen_dataset",
    "precio_objetivo_eur",
}

OUTPUT_COLUMNS = [
    "id_observacion",
    "fecha_publicacion",
    "fecha_extraccion",
    "operacion",
    "tipologia",
    "codigo_postal",
    "municipio",
    "provincia",
    "distrito",
    "barrio",
    "latitud_aprox",
    "longitud_aprox",
    "planta_num",
    "es_atico",
    *BOOLEAN_COLUMNS,
    "conservacion",
    "dormitorios",
    "banos",
    "superficie_m2",
    "dias_publicado",
    "demanda",
    "origen_dataset",
    "precio_objetivo_eur",
]


def build_gold(silver: pd.DataFrame) -> pd.DataFrame:
    gold = silver.loc[:, OUTPUT_COLUMNS].copy()
    gold = gold.sort_values(
        ["origen_dataset", "fecha_publicacion", "id_observacion"],
        na_position="last",
    ).reset_index(drop=True)
    validate_gold_contract(gold)
    return gold


def gold_contract_violations(gold: pd.DataFrame) -> dict[str, int]:
    """Devuelve recuentos de incumplimientos sin exponer observaciones."""
    missing_columns = len(set(OUTPUT_COLUMNS).difference(gold.columns))
    if missing_columns:
        return {"columnas_ausentes": missing_columns}

    publication = pd.to_datetime(gold["fecha_publicacion"], errors="coerce")
    extraction = pd.to_datetime(gold["fecha_extraccion"], errors="coerce")
    violations: dict[str, int] = {
        "columnas_ausentes": 0,
        "ids_duplicados": int(gold["id_observacion"].duplicated().sum()),
        "nulos_en_campos_obligatorios": int(
            gold[list(GOLD_REQUIRED_NON_NULL)].isna().any(axis=1).sum()
        ),
        "fechas_publicacion_invalidas": int(publication.isna().sum()),
        "fechas_extraccion_invalidas": int(extraction.isna().sum()),
        "publicaciones_posteriores_extraccion": int(
            (
                publication.notna() & extraction.notna() & publication.dt.normalize().gt(extraction)
            ).sum()
        ),
        "coordenadas_fuera_de_rango": int(
            (
                ~gold["latitud_aprox"].between(-90, 90) | ~gold["longitud_aprox"].between(-180, 180)
            ).sum()
        ),
        "operaciones_distintas_de_venta": int(
            (~gold["operacion"].astype("string").str.casefold().eq("venta").fillna(False)).sum()
        ),
        "precios_no_positivos": int((~gold["precio_objetivo_eur"].gt(0)).fillna(True).sum()),
        "superficies_fuera_de_rango": int(
            (~gold["superficie_m2"].between(15, 1_000)).fillna(True).sum()
        ),
        "aticos_codificados_como_99": int(gold["planta_num"].eq(99).sum()),
    }
    for column in ["es_atico", *BOOLEAN_COLUMNS]:
        violations[f"{column}_fuera_de_0_1"] = int(
            (~gold[column].isin([0, 1]) & gold[column].notna()).sum()
        )
    return violations


def validate_gold_contract(gold: pd.DataFrame) -> dict[str, object]:
    """Impide exportar un Gold que incumpla el contrato declarado."""
    violations = gold_contract_violations(gold)
    failed = {name: count for name, count in violations.items() if count}
    if failed:
        raise ValueError(
            "El Gold incumple el contrato: "
            + json.dumps(failed, ensure_ascii=False, sort_keys=True)
        )
    return {
        "estado": "correcto",
        "filas_validadas": len(gold),
        "columnas_validadas": len(gold.columns),
        "incumplimientos": violations,
        "politica_binarios_desconocidos": (
            "Se conservan como nulos y se imputan dentro del entrenamiento"
        ),
    }
