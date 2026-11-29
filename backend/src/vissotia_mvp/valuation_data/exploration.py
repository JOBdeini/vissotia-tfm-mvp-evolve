"""Resumen exploratorio agregado de los anuncios que pasan el contrato Gold."""

import pandas as pd

from vissotia_mvp.valuation_data.contract import BOOLEAN_COLUMNS


def distribution(values: pd.Series) -> dict:
    return {
        "p10": round(float(values.quantile(0.1)), 2),
        "mediana": round(float(values.median()), 2),
        "p90": round(float(values.quantile(0.9)), 2),
    }


def summarize_gold(gold: pd.DataFrame) -> dict:
    price = gold["precio_objetivo_eur"]
    surface = gold["superficie_m2"]
    return {
        "rango_fecha_publicacion": [
            str(gold["fecha_publicacion"].min()),
            str(gold["fecha_publicacion"].max()),
        ],
        "precio_anunciado_eur": distribution(price),
        "superficie_m2": distribution(surface),
        "precio_anunciado_eur_m2": distribution(price / surface),
        "filas_por_tipologia": gold["tipologia"].value_counts().to_dict(),
        "nulos_por_campo": gold.isna().sum().to_dict(),
        "caracteristicas_binarias": {
            name: {
                "si": int(gold[name].eq(1).sum()),
                "no": int(gold[name].eq(0).sum()),
                "no_informado": int(gold[name].isna().sum()),
            }
            for name in ["es_atico", *BOOLEAN_COLUMNS]
        },
        "municipios": [
            {"municipio": municipality, "provincia": province, "filas": len(group)}
            for (municipality, province), group in gold.groupby(["municipio", "provincia"])
        ],
    }
