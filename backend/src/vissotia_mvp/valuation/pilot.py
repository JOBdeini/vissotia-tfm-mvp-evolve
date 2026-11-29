"""Inferencia del candidato Optuna para el piloto académico."""

import json
import math
from pathlib import Path

import pandas as pd

from vissotia_mvp.valuation.feature_builder import canonical_municipality, tri_state_number
from vissotia_mvp.valuation.model_loader import ModelArtifactError, load_verified_model
from vissotia_mvp.valuation.model_selector import normalize_place
from vissotia_mvp.valuation.schemas import PublicValuationInput

BINARY_INPUTS = {
    "es_atico": "is_penthouse",
    "aire_acondicionado": "air_conditioning",
    "ascensor": "elevator",
    "garaje": "garage",
    "trastero": "storage_room",
    "terraza": "terrace_or_balcony",
    "piscina": "pool",
    "zonas_verdes": "green_areas",
    "zona_deportiva": "sports_area",
}
FEATURES = [
    "municipio",
    "tipologia",
    "superficie_m2",
    "dormitorios",
    "banos",
    "codigo_postal",
    *BINARY_INPUTS,
]
PROFILE = "rooms_postcode_and_binaries"


def pilot_feature_values(request: PublicValuationInput) -> dict:
    return {
        "municipio": canonical_municipality(request.municipality),
        "tipologia": request.property_type,
        "superficie_m2": request.surface_m2,
        "dormitorios": request.bedrooms,
        "banos": request.bathrooms,
        "codigo_postal": request.postal_code,
        **{
            name: tri_state_number(getattr(request, field)) for name, field in BINARY_INPUTS.items()
        },
    }


class OptunaPilot:
    def __init__(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.model_id = raw["model_id"]
        self.version = raw["version"]
        self.artifact = str(path.parent / raw["artifact"])
        self.sha256 = raw["sha256"]
        self.required_binaries = tuple(raw["required_binaries"])
        if not set(self.required_binaries).issubset(BINARY_INPUTS):
            raise ValueError("El piloto contiene campos binarios desconocidos.")
        self.quantiles = {
            (normalize_place(item["municipality"]), normalize_place(item["province"])): float(
                item["interval_log_quantile"]
            )
            for item in raw["routes"]
        }
        if any(not math.isfinite(q) or q <= 0 for q in self.quantiles.values()):
            raise ValueError("Cuantil del piloto inválido.")

    def predict(self, request: PublicValuationInput) -> tuple[float, float] | None:
        key = (normalize_place(request.municipality), normalize_place(request.province))
        q = self.quantiles.get(key)
        if q is None or None in (request.postal_code, request.bedrooms, request.bathrooms):
            return None
        if any(
            getattr(request, BINARY_INPUTS[name]) == "unknown" for name in self.required_binaries
        ):
            return None
        bundle = load_verified_model(self.artifact, self.sha256)
        try:
            entry = bundle["models"][PROFILE]
            if entry["features"] != FEATURES:
                raise ValueError("Columnas incompatibles con el perfil del piloto.")
            frame = pd.DataFrame([pilot_feature_values(request)], columns=FEATURES)
            prediction = float(entry["model"].predict(frame)[0])
            if not math.isfinite(prediction) or prediction <= 0:
                raise ValueError("Predicción del piloto inválida.")
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            raise ModelArtifactError("El artefacto del piloto no es compatible.") from exc
        return prediction, q
