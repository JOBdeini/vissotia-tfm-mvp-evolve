"""Compara el valorador aprobado y el piloto sobre casos internos explícitos."""

import argparse
import json
import sys
from pathlib import Path
from typing import Annotated

from inferencia import predecir_piloto
from pydantic import BaseModel, ConfigDict, StringConstraints, TypeAdapter

from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.catboost_pilot import marco_catboost
from vissotia_mvp.valuation.model_loader import ModelArtifactError, load_verified_model
from vissotia_mvp.valuation.model_registry import ModelRegistry
from vissotia_mvp.valuation.model_selector import GeographicModelSelector, NoValidatedModelError
from vissotia_mvp.valuation.schemas import PublicValuationInput
from vissotia_mvp.valuation.service import ValuationService

RAIZ = Path(__file__).resolve().parents[3]
MODELO_PILOTO = RAIZ / "models/artifacts/vissotia_catboost_ajuste_local_piloto_v2.joblib"
MANIFIESTO = RAIZ / "artifacts/valuation/ajuste-local/manifiesto_piloto.json"

class Caso(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,60}$")]
    entrada: PublicValuationInput


def cargar_piloto(ruta: Path, manifiesto: Path) -> dict:
    metadata = json.loads(manifiesto.read_text(encoding="utf-8"))
    paquete = load_verified_model(str(ruta.resolve()), metadata["joblib_sha256"])
    if not isinstance(paquete, dict) or paquete.get("manifiesto") is None:
        raise ModelArtifactError("El Joblib no contiene el contrato del piloto.")
    interno = paquete["manifiesto"]
    if (
        interno.get("version_contrato") != 1
        or interno.get("objetivo") != "precio_anunciado_eur"
        or interno.get("alcance") != "piloto_interno"
        or any(
            interno.get(k) != metadata.get(k)
            for k in (
                "id_modelo",
                "version_contrato",
                "contrato",
                "gold_sha256",
            )
        )
    ):
        raise ModelArtifactError("El contrato del Joblib no coincide con el manifiesto esperado.")
    return paquete


def comparar(caso: Caso, servicio: ValuationService, paquete: dict) -> dict:
    entrada = caso.entrada
    try:
        valoracion = servicio.valuate(entrada)
    except NoValidatedModelError:
        aprobado = {"estado": "mercado_sin_soporte"}
    except ModelArtifactError:
        aprobado = {"estado": "modelo_no_disponible"}
    else:
        aprobado = {
            "estado": "ok",
            "modelo": valoracion.model.model_id,
            "precio_eur": valoracion.central_price_eur,
            "horquilla_eur": [valoracion.interval_low_eur, valoracion.interval_high_eur],
        }

    piloto = {"modelo": paquete["manifiesto"]["id_modelo"], "horquilla_eur": None}
    if entrada.property_type == "Finca rústica":
        piloto.update(estado="tipologia_no_admitida")
    else:
        pred = predecir_piloto(paquete, marco_catboost(entrada, paquete)).iloc[0]
        piloto.update(estado=pred.estado, nivel_ajuste=pred.nivel_ajuste)
        if pred.estado == "piloto":
            piloto["precio_eur"] = round(float(pred.precio_anunciado_estimado_eur), 2)
            piloto["catboost_sin_ajuste_eur"] = round(float(pred.precio_modelo_base_eur), 2)

    diferencia = None
    if "precio_eur" in aprobado and "precio_eur" in piloto:
        diferencia = round(piloto["precio_eur"] - aprobado["precio_eur"], 2)
    return {
        "caso": caso.id,
        "perfil": entrada.profile,
        "aprobado": aprobado,
        "catboost": piloto,
        "diferencia_catboost_menos_aprobado_eur": diferencia,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("casos", help="Archivo JSON de casos o - para leer de la entrada estándar")
    parser.add_argument("--joblib", type=Path, default=MODELO_PILOTO)
    parser.add_argument("--manifiesto", type=Path, default=MANIFIESTO)
    args = parser.parse_args()
    try:
        contenido = (
            sys.stdin.read() if args.casos == "-" else Path(args.casos).read_text(encoding="utf-8")
        )
        casos = TypeAdapter(list[Caso]).validate_json(contenido)
        if not casos or len({caso.id for caso in casos}) != len(casos):
            raise ValueError("Se necesita al menos un caso y cada identificador debe ser único.")
        paquete = cargar_piloto(args.joblib, args.manifiesto)
        settings = get_settings()
        registro = ModelRegistry.from_json(
            settings.valuation_model_registry,
            artifact_override=settings.valuation_model_artifact,
        )
        # Llama al valorador aprobado. El piloto Optuna no interviene en esta comparación.
        servicio = ValuationService(selector=GeographicModelSelector(registro))
        salidas = [comparar(caso, servicio, paquete) for caso in casos]
    except (OSError, KeyError, ValueError, ModelArtifactError) as error:
        parser.exit(2, f"No se pudo completar la comparación ({type(error).__name__}).\n")
    print(json.dumps(salidas, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
