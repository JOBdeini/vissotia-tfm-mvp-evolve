import logging
import math
import uuid
from dataclasses import dataclass

from vissotia_mvp.valuation.catboost_pilot import CATBOOST_MODEL_ID, CatBoostEstimate, CatBoostPilot
from vissotia_mvp.valuation.feature_builder import build_feature_frame
from vissotia_mvp.valuation.model_loader import ModelArtifactError, load_verified_model
from vissotia_mvp.valuation.model_selector import GeographicModelSelector
from vissotia_mvp.valuation.pilot import OptunaPilot
from vissotia_mvp.valuation.schemas import (
    CommercialScenario,
    ModelSelection,
    ProposedPriceComparison,
    PublicValuationInput,
    PublicValuationResult,
)

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Estimación orientativa de precio anunciado. No constituye una tasación homologada, "
    "un precio de cierre ni una garantía de venta. Los escenarios comerciales son reglas "
    "configurables y no predicciones independientes del modelo."
)


@dataclass(frozen=True, slots=True)
class CommercialRules:
    high_publication_adjustment: float = 0.05
    quick_sale_adjustment: float = -0.20


class ValuationService:
    def __init__(
        self,
        *,
        selector: GeographicModelSelector,
        commercial_rules: CommercialRules | None = None,
        pilot: OptunaPilot | None = None,
        catboost: CatBoostPilot | None = None,
    ) -> None:
        self.selector = selector
        self.pilot = pilot
        self.catboost = catboost
        self.commercial_rules = commercial_rules or CommercialRules()

    def valuate(self, request: PublicValuationInput) -> PublicValuationResult:
        registered = self.selector.select(request.municipality, request.province)
        if self.catboost is not None:
            try:
                catboost_result = self.catboost.predict(request)
            except ModelArtifactError:
                logger.warning("CatBoost no disponible. Se intenta el valorador de respaldo.")
            else:
                if catboost_result is not None:
                    return self._catboost_result(request, catboost_result)

        pilot = self.pilot
        pilot_result = None
        if pilot is not None:
            try:
                pilot_result = pilot.predict(request)
            except ModelArtifactError:
                logger.warning("Artefacto del piloto no disponible. Se aplica el modelo aprobado.")
        if pilot is not None and pilot_result is not None:
            central, quantile = pilot_result
            selection = ModelSelection(
                model_id=pilot.model_id,
                model_family="xgboost",
                version=pilot.version,
                selection_scope="group",
                selection_reason="Piloto académico Optuna con datos adicionales del inmueble.",
            )
        else:
            model = load_verified_model(registered.artifact_uri, registered.artifact_sha256)
            features = build_feature_frame(request)
            central = max(float(model.predict(features)[0]), 0.0)
            quantile = registered.interval_log_quantile
            selection = ModelSelection(
                model_id=registered.model_id,
                model_family=registered.family,
                version=registered.version,
                selection_scope=registered.scope,
                selection_reason=(
                    "Modelo de grupo aprobado con cobertura validada para el municipio solicitado."
                ),
            )
        low, high = self._interval(central, quantile)
        provided, total, warnings = self._data_quality(request)
        comparison = self._comparison(request.proposed_price_eur, central, low, high)
        review_reasons = []
        if provided == 0:
            review_reasons.append(
                "La consulta contiene solo los datos básicos. En la validación, el intervalo "
                "cubrió pocos precios anunciados con este nivel de información. "
                "Completa la ubicación o las características y revisa la estimación."
            )
        if comparison and comparison.position != "inside_interval":
            review_reasons.append("El precio propuesto queda fuera del intervalo orientativo.")

        return PublicValuationResult(
            valuation_id=str(uuid.uuid4()),
            central_price_eur=round(central, 2),
            interval_low_eur=round(low, 2),
            interval_high_eur=round(high, 2),
            model=selection,
            geographic_coverage=(
                "Piloto académico para Madrid, Sevilla y Córdoba."
                if pilot_result is not None
                else "Cobertura validada del modelo académico para Madrid, Sevilla y Córdoba."
            ),
            data_completeness=round(provided / total, 4),
            optional_fields_provided=provided,
            optional_fields_total=total,
            warnings=warnings,
            human_review_required=bool(review_reasons),
            human_review_reasons=review_reasons,
            proposed_price_comparison=comparison,
            commercial_scenarios=self._commercial_scenarios(central),
            disclaimer=DISCLAIMER,
        )

    @staticmethod
    def _catboost_result(
        request: PublicValuationInput, estimate: CatBoostEstimate
    ) -> PublicValuationResult:
        central = estimate.price_eur
        provided, total, warnings = ValuationService._data_quality(request)
        review = ["Contrasta la cifra con viviendas comparables de la zona."]
        if provided == 0:
            review.append("Añadir ubicación o características puede mejorar la estimación.")
        return PublicValuationResult(
            valuation_id=str(uuid.uuid4()),
            central_price_eur=round(central, 2),
            interval_low_eur=None,
            interval_high_eur=None,
            model=ModelSelection(
                model_id=CATBOOST_MODEL_ID,
                model_family="catboost",
                version="1.0.0",
                selection_scope="municipality",
                selection_reason=f"Ajuste territorial: {estimate.geographic_level}.",
            ),
            geographic_coverage="Estimación con datos residenciales del municipio.",
            data_completeness=round(provided / total, 4),
            optional_fields_provided=provided,
            optional_fields_total=total,
            warnings=warnings,
            human_review_required=True,
            human_review_reasons=review,
            proposed_price_comparison=ValuationService._comparison(
                request.proposed_price_eur, central, None, None
            ),
            commercial_scenarios=[],
            disclaimer="Estimación orientativa de precio anunciado. "
            "No constituye una tasación homologada ni un precio de cierre.",
        )

    @staticmethod
    def _interval(central: float, quantile: float) -> tuple[float, float]:
        center_log = math.log1p(max(central, 0.0))
        return max(math.expm1(center_log - quantile), 0.0), math.expm1(center_log + quantile)

    @staticmethod
    def _data_quality(request: PublicValuationInput) -> tuple[int, int, list[str]]:
        observed = [
            request.postal_code,
            request.latitude,
            request.longitude,
            request.floor,
            request.bedrooms,
            request.bathrooms,
            request.condition,
            request.district,
            request.neighborhood,
        ]
        tri_states = [
            request.is_penthouse,
            request.elevator,
            request.garage,
            request.storage_room,
            request.terrace_or_balcony,
            request.air_conditioning,
            request.pool,
            request.green_areas,
            request.sports_area,
        ]
        completed = sum(value is not None and value != "" for value in observed)
        completed += sum(value != "unknown" for value in tri_states)
        total = len(observed) + len(tri_states)
        warnings = []
        unknown_count = sum(value == "unknown" for value in tri_states)
        if request.latitude is None or request.longitude is None:
            warnings.append("No se han informado coordenadas completas.")
        if request.postal_code is None:
            warnings.append("No se ha informado el código postal.")
        if unknown_count:
            warnings.append(f"Hay {unknown_count} características binarias no informadas.")
        if request.district is None and request.neighborhood is None:
            warnings.append("No se han informado distrito ni barrio.")
        return completed, total, warnings

    @staticmethod
    def _comparison(
        proposed: float | None,
        central: float,
        low: float | None,
        high: float | None,
    ) -> ProposedPriceComparison | None:
        if proposed is None:
            return None
        position = "reference_only"
        if low is not None and high is not None:
            position = "inside_interval"
            if proposed < low:
                position = "below_interval"
            elif proposed > high:
                position = "above_interval"
        difference = proposed - central
        return ProposedPriceComparison(
            proposed_price_eur=round(proposed, 2),
            difference_eur=round(difference, 2),
            difference_pct=round((difference / central) * 100, 2) if central else 0.0,
            position=position,
        )

    def _commercial_scenarios(self, central: float) -> list[CommercialScenario]:
        rules = self.commercial_rules
        note = "Regla comercial configurable; no es una predicción independiente."
        return [
            CommercialScenario(
                key="high_publication",
                label="Publicación alta",
                price_eur=round(central * (1 + rules.high_publication_adjustment), 2),
                adjustment_pct=rules.high_publication_adjustment * 100,
                rule_note=note,
            ),
            CommercialScenario(
                key="central_reference",
                label="Referencia central",
                price_eur=round(central, 2),
                adjustment_pct=0,
                rule_note="Resultado central del modelo; no garantiza un precio de cierre.",
            ),
            CommercialScenario(
                key="quick_sale",
                label="Comercialización rápida",
                price_eur=round(central * (1 + rules.quick_sale_adjustment), 2),
                adjustment_pct=rules.quick_sale_adjustment * 100,
                rule_note=note,
            ),
        ]
