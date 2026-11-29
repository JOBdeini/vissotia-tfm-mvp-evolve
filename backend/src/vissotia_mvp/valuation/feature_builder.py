from datetime import UTC, datetime

import numpy as np
import pandas as pd

from vissotia_mvp.valuation.model_selector import normalize_place
from vissotia_mvp.valuation.schemas import PublicValuationInput, TriState

CANONICAL_MUNICIPALITIES = {
    "cordoba": "Córdoba",
    "madrid": "Madrid",
    "sevilla": "Sevilla",
}


def tri_state_number(value: TriState) -> float:
    if value == "yes":
        return 1.0
    if value == "no":
        return 0.0
    return np.nan


def canonical_municipality(value: str) -> str:
    normalized = normalize_place(value)
    if normalized not in CANONICAL_MUNICIPALITIES:
        raise ValueError(f"Municipio fuera de la cobertura del modelo: {value}.")
    return CANONICAL_MUNICIPALITIES[normalized]


def build_feature_frame(
    request: PublicValuationInput,
    *,
    requested_at: datetime | None = None,
) -> pd.DataFrame:
    current = requested_at or datetime.now(UTC)
    municipality = canonical_municipality(request.municipality)
    postcode = request.postal_code if request.postal_code else np.nan
    values = {
        "latitud_aprox": request.latitude if request.latitude is not None else np.nan,
        "longitud_aprox": request.longitude if request.longitude is not None else np.nan,
        "planta_num": request.floor if request.floor is not None else np.nan,
        "es_atico": tri_state_number(request.is_penthouse),
        "aire_acondicionado": tri_state_number(request.air_conditioning),
        "ascensor": tri_state_number(request.elevator),
        "garaje": tri_state_number(request.garage),
        "trastero": tri_state_number(request.storage_room),
        "terraza": tri_state_number(request.terrace_or_balcony),
        "piscina": tri_state_number(request.pool),
        "zonas_verdes": tri_state_number(request.green_areas),
        "zona_deportiva": tri_state_number(request.sports_area),
        "dormitorios": request.bedrooms if request.bedrooms is not None else np.nan,
        "banos": request.bathrooms if request.bathrooms is not None else np.nan,
        "superficie_m2": request.surface_m2,
        "anio_mercado": float(current.year),
        "tipologia": request.property_type,
        "codigo_postal": postcode,
        "municipio": municipality,
        "provincia": municipality,
        "distrito": request.district.strip() if request.district else np.nan,
        "barrio": request.neighborhood.strip() if request.neighborhood else np.nan,
        "conservacion": request.condition if request.condition else np.nan,
        "origen_dataset": municipality,
        "mes_mercado": str(current.month),
    }
    return pd.DataFrame([values])
