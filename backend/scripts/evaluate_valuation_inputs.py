"""Compara en la misma cohorte los datos disponibles y una consulta básica."""

import argparse
import json
from datetime import UTC
from pathlib import Path

import numpy as np
import pandas as pd

from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.feature_builder import build_feature_frame
from vissotia_mvp.valuation.model_loader import load_verified_model
from vissotia_mvp.valuation.model_registry import ModelRegistry
from vissotia_mvp.valuation.schemas import PublicValuationInput

OPTIONAL_FIELDS = {
    "latitude": "latitud_aprox",
    "longitude": "longitud_aprox",
    "floor": "planta_num",
    "bedrooms": "dormitorios",
    "bathrooms": "banos",
    "condition": "conservacion",
    "district": "distrito",
    "neighborhood": "barrio",
}
BINARY_FIELDS = {
    "is_penthouse": "es_atico",
    "air_conditioning": "aire_acondicionado",
    "elevator": "ascensor",
    "garage": "garaje",
    "storage_room": "trastero",
    "terrace_or_balcony": "terraza",
    "pool": "piscina",
    "green_areas": "zonas_verdes",
    "sports_area": "zona_deportiva",
}


def inputs(row: pd.Series) -> tuple[PublicValuationInput, PublicValuationInput]:
    required = {
        "municipality": row["municipio"],
        "province": row["provincia"],
        "surface_m2": row["superficie_m2"],
        "property_type": row["tipologia"],
    }
    optional = {
        target: row[source] for target, source in OPTIONAL_FIELDS.items() if pd.notna(row[source])
    }
    for target, source in BINARY_FIELDS.items():
        optional[target] = {0: "no", 1: "yes"}.get(row[source], "unknown")
    if pd.notna(row["codigo_postal"]):
        optional["postal_code"] = f'{int(row["codigo_postal"]):05d}'
    return (
        PublicValuationInput.model_validate({**required, **optional}),
        PublicValuationInput.model_validate(required),
    )


def metrics(actual: np.ndarray, prediction: np.ndarray, q: float) -> dict:
    shift = np.log1p(prediction)
    low = np.maximum(np.expm1(shift - q), 0)
    high = np.expm1(shift + q)
    width = high - low
    return {
        "n": int(actual.size),
        "mae_eur": round(float(np.mean(np.abs(prediction - actual))), 2),
        "mdape_pct": round(float(np.median(np.abs(prediction - actual) / actual) * 100), 2),
        "coverage_pct": round(float(np.mean((actual >= low) & (actual <= high)) * 100), 2),
        "actual_above_interval_pct": round(float(np.mean(actual > high) * 100), 2),
        "actual_below_interval_pct": round(float(np.mean(actual < low) * 100), 2),
        "median_interval_width_eur": round(float(np.median(width)), 2),
        "median_interval_width_pct_of_actual": round(float(np.median(width / actual) * 100), 2),
    }


def later_cohort(
    reference: pd.DataFrame, evaluation: pd.DataFrame, municipalities: frozenset[str]
) -> tuple[pd.DataFrame, dict]:
    dates = ["fecha_extraccion", "fecha_publicacion"]
    evaluation = evaluation.loc[evaluation["municipio"].isin(municipalities)]
    if evaluation["id_observacion"].duplicated().any() or evaluation[dates].isna().any().any():
        raise ValueError("La captura de evaluación contiene IDs repetidos o fechas nulas.")
    cutoff = reference["fecha_extraccion"].max()
    repeated = evaluation["id_observacion"].isin(reference["id_observacion"])
    later = evaluation["fecha_publicacion"].gt(cutoff)
    cohort = evaluation.loc[~repeated & later].copy()
    if cohort.empty:
        raise ValueError("No hay observaciones posteriores elegibles.")
    return cohort, {
        "publication_after": cutoff.date().isoformat(),
        "evaluated_capture_dates": sorted(
            cohort["fecha_extraccion"].dt.strftime("%Y-%m-%d").unique()
        ),
        "excluded_repeated_ids": int(repeated.sum()),
        "excluded_older_publications_after_id_filter": int((~repeated & ~later).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Gold de la captura inicial")
    parser.add_argument(
        "--evaluation", type=Path, required=True, help="Gold de la captura posterior"
    )
    args = parser.parse_args()
    settings = get_settings()
    registry = ModelRegistry.from_json(
        settings.valuation_model_registry, artifact_override=settings.valuation_model_artifact
    )
    registered = registry.evaluation_reference()
    model = load_verified_model(registered.artifact_uri, registered.artifact_sha256)

    dates = ["fecha_extraccion", "fecha_publicacion"]
    reference = pd.read_csv(
        args.reference, usecols=["id_observacion", dates[0]], parse_dates=dates[:1]
    )
    evaluation = pd.read_csv(args.evaluation, parse_dates=dates)
    cohort, cohort_info = later_cohort(reference, evaluation, registered.covered_municipalities)

    available_frames = []
    basic_frames = []
    for _, row in cohort.iterrows():
        available, basic = inputs(row)
        # Simula una consulta el día de la captura, igual para ambos escenarios.
        valuation_date = row["fecha_extraccion"].to_pydatetime().replace(tzinfo=UTC)
        available_frames.append(build_feature_frame(available, requested_at=valuation_date))
        basic_frames.append(build_feature_frame(basic, requested_at=valuation_date))

    for label, frames in (("available", available_frames), ("basic", basic_frames)):
        matrix = pd.concat(frames, ignore_index=True)
        # Las categorías nulas deben conservar el tipo object esperado por el pipeline.
        for column in model.feature_names_in_:
            if any(frame[column].dtype == object for frame in frames):
                matrix[column] = matrix[column].astype(object)
        cohort[label] = np.maximum(model.predict(matrix), 0)

    summaries = {}
    for region, group in [("total", cohort), *cohort.groupby("municipio", sort=True)]:
        actual = group["precio_objetivo_eur"].to_numpy()
        summaries[region] = {
            label: metrics(actual, group[label].to_numpy(), registered.interval_log_quantile)
            for label in ("available", "basic")
        }
    print(json.dumps({
        "model": registered.model_id,
        **cohort_info,
        "nominal_coverage_pct": registered.interval_nominal_coverage * 100,
        "results": summaries,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
