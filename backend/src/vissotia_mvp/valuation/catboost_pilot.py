"""Adaptación del contrato del formulario al candidato de CatBoost."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from vissotia_mvp.valuation.catboost_inference import predecir_piloto
from vissotia_mvp.valuation.feature_builder import tri_state_number
from vissotia_mvp.valuation.model_loader import ModelArtifactError, load_verified_model
from vissotia_mvp.valuation.model_selector import normalize_place
from vissotia_mvp.valuation.schemas import PublicValuationInput

CATBOOST_MODEL_ID = "vissotia-catboost-ajuste-local-piloto-v2"
BINARIAS = {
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


def marco_catboost(entrada: PublicValuationInput, paquete: dict) -> pd.DataFrame:
    provincia = entrada.province.strip()
    municipio = entrada.municipality.strip()
    clave = normalize_place(provincia), normalize_place(municipio)
    equivalencias = {
        (prov, mun)
        for tipologia, prov, mun in paquete["mercados_entrenados"]
        if tipologia == entrada.property_type
        and (normalize_place(prov), normalize_place(mun)) == clave
    }
    if len(equivalencias) == 1:
        provincia, municipio = equivalencias.pop()
    fila = {
        "tipologia": entrada.property_type,
        "provincia": provincia,
        "municipio": municipio,
        "distrito": entrada.district,
        "barrio": entrada.neighborhood,
        "codigo_postal": entrada.postal_code,
        "conservacion": entrada.condition,
        "superficie_m2": entrada.surface_m2,
        "dormitorios": entrada.bedrooms,
        "banos": entrada.bathrooms,
        "latitud_aprox": entrada.latitude,
        "longitud_aprox": entrada.longitude,
        **{campo: tri_state_number(getattr(entrada, api)) for campo, api in BINARIAS.items()},
    }
    return pd.DataFrame([fila])


@dataclass(frozen=True, slots=True)
class CatBoostEstimate:
    price_eur: float
    geographic_level: str


@dataclass(frozen=True, slots=True)
class CatBoostPilot:
    artifact: Path
    sha256: str

    def predict(self, request: PublicValuationInput) -> CatBoostEstimate | None:
        if request.property_type == "Finca rústica":
            return None
        try:
            paquete = load_verified_model(str(self.artifact.resolve()), self.sha256)
            meta = paquete["manifiesto"]
            if (
                meta["id_modelo"] != CATBOOST_MODEL_ID
                or meta["version_contrato"] != 1
                or meta["objetivo"] != "precio_anunciado_eur"
            ):
                raise ValueError("Contrato del candidato incompatible.")
            resultado = predecir_piloto(paquete, marco_catboost(request, paquete)).iloc[0]
            if resultado.estado == "mercado_sin_soporte":
                return None
            if resultado.estado != "piloto":
                raise ValueError("Respuesta del candidato incompatible.")
            return CatBoostEstimate(
                float(resultado.precio_anunciado_estimado_eur), str(resultado.nivel_ajuste)
            )
        except ModelArtifactError:
            raise
        except Exception as exc:
            raise ModelArtifactError("No se pudo ejecutar el valorador CatBoost.") from exc
