from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.catboost_pilot import CatBoostPilot
from vissotia_mvp.valuation.model_loader import ModelArtifactError
from vissotia_mvp.valuation.model_registry import ModelRegistry
from vissotia_mvp.valuation.model_selector import GeographicModelSelector, NoValidatedModelError
from vissotia_mvp.valuation.pilot import OptunaPilot
from vissotia_mvp.valuation.schemas import PublicValuationInput, PublicValuationResult
from vissotia_mvp.valuation.service import ValuationService

router = APIRouter(prefix="/valuations", tags=["valuations"])


@lru_cache
def get_valuation_service() -> ValuationService:
    settings = get_settings()
    registry = ModelRegistry.from_json(
        settings.valuation_model_registry,
        artifact_override=settings.valuation_model_artifact,
    )
    pilot = (
        OptunaPilot(settings.valuation_model_registry.with_name("pilot.json"))
        if settings.valuation_pilot_enabled
        else None
    )
    catboost = (
        CatBoostPilot(settings.valuation_catboost_artifact, settings.valuation_catboost_sha256)
        if settings.valuation_catboost_enabled
        else None
    )
    return ValuationService(
        selector=GeographicModelSelector(registry), pilot=pilot, catboost=catboost
    )


@router.post("", response_model=PublicValuationResult)
def create_valuation(
    payload: PublicValuationInput,
    service: Annotated[ValuationService, Depends(get_valuation_service)],
) -> PublicValuationResult:
    try:
        return service.valuate(payload)
    except NoValidatedModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "geographic_coverage_unavailable", "message": str(exc)},
        ) from exc
    except ModelArtifactError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "model_unavailable", "message": str(exc)},
        ) from exc


@router.get("/models")
def list_models(
    service: Annotated[ValuationService, Depends(get_valuation_service)],
) -> dict:
    models = service.selector.registry.approved_models()
    return {
        "models": [
            {
                "model_id": model.model_id,
                "family": model.family,
                "version": model.version,
                "scope": model.scope,
                "covered_municipalities": sorted(model.covered_municipalities),
                "interval_nominal_coverage": model.interval_nominal_coverage,
                "interval_observed_coverage": model.interval_observed_coverage,
            }
            for model in models
        ]
    }
