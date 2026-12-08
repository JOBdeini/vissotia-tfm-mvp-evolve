from datetime import UTC, datetime

import pytest

from vissotia_mvp.valuation.catboost_pilot import CATBOOST_MODEL_ID, CatBoostEstimate
from vissotia_mvp.valuation.feature_builder import build_feature_frame
from vissotia_mvp.valuation.model_loader import ModelArtifactError
from vissotia_mvp.valuation.model_registry import ModelRegistry, RegisteredModel
from vissotia_mvp.valuation.model_selector import GeographicModelSelector
from vissotia_mvp.valuation.schemas import PublicValuationInput
from vissotia_mvp.valuation.service import ValuationService


class FixedModel:
    def predict(self, _features):
        return [300_000.0]


def registered_model() -> RegisteredModel:
    return RegisteredModel(
        model_id="test-model",
        family="xgboost",
        version="1.0.0",
        scope="group",
        covered_municipalities=frozenset({"Madrid", "Sevilla", "Córdoba"}),
        approved=True,
        artifact_uri="ignored.joblib",
        artifact_sha256="ignored",
        interval_log_quantile=0.4,
        interval_nominal_coverage=0.9,
        interval_observed_coverage=0.91,
    )


def request(**overrides: object) -> PublicValuationInput:
    payload: dict[str, object] = {
        "municipality": "Madrid",
        "province": "Madrid",
        "surface_m2": 90,
        "property_type": "Plurifamiliar",
    }
    payload.update(overrides)
    return PublicValuationInput.model_validate(payload)


def service(monkeypatch: pytest.MonkeyPatch) -> ValuationService:
    monkeypatch.setattr(
        "vissotia_mvp.valuation.service.load_verified_model",
        lambda *_args: FixedModel(),
    )
    return ValuationService(selector=GeographicModelSelector(ModelRegistry([registered_model()])))


def test_feature_builder_preserves_unknown_as_missing() -> None:
    frame = build_feature_frame(
        request(elevator="unknown"),
        requested_at=datetime(2026, 11, 26, tzinfo=UTC),
    )

    assert frame["ascensor"].isna().iloc[0]
    assert frame.loc[0, "origen_dataset"] == "Madrid"
    assert frame.loc[0, "anio_mercado"] == 2026
    assert frame.loc[0, "mes_mercado"] == "11"


def test_service_separates_prediction_and_commercial_rules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = service(monkeypatch).valuate(request(elevator="no", proposed_price_eur=300_000))

    assert result.central_price_eur == 300_000
    assert result.optional_fields_provided == 1
    assert result.optional_fields_total == 18
    assert result.commercial_scenarios[0].price_eur == 315_000
    assert result.commercial_scenarios[1].price_eur == 300_000
    assert result.commercial_scenarios[2].price_eur == 240_000
    assert result.proposed_price_comparison is not None
    assert result.proposed_price_comparison.position == "inside_interval"
    assert not result.human_review_required


def test_basic_inputs_require_review_even_without_proposed_price(monkeypatch):
    result = service(monkeypatch).valuate(request())

    assert result.optional_fields_provided == 0
    assert result.human_review_required
    assert "solo los datos básicos" in result.human_review_reasons[0]


def test_price_outside_interval_requires_human_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = service(monkeypatch).valuate(request(proposed_price_eur=1_000_000))

    assert result.human_review_required
    assert result.proposed_price_comparison is not None
    assert result.proposed_price_comparison.position == "above_interval"


def test_catboost_devuelve_una_referencia_sin_horquilla(monkeypatch):
    class Cat:
        def predict(self, _request):
            return CatBoostEstimate(140_000, "barrio")

    instance = service(monkeypatch)
    instance.catboost = Cat()
    result = instance.valuate(request(proposed_price_eur=145_000))

    assert result.model.model_id == CATBOOST_MODEL_ID
    assert result.central_price_eur == 140_000
    assert result.interval_low_eur is None and result.interval_high_eur is None
    assert not result.commercial_scenarios
    assert result.human_review_required
    assert result.proposed_price_comparison.position == "reference_only"
    assert result.proposed_price_comparison.difference_eur == 5_000


def test_catboost_con_error_conserva_el_respaldo(monkeypatch):
    class Cat:
        def predict(self, _request):
            raise ModelArtifactError("Binario no disponible.")

    instance = service(monkeypatch)
    instance.catboost = Cat()
    result = instance.valuate(request())

    assert result.model.model_id == "test-model"
    assert result.interval_low_eur < result.central_price_eur < result.interval_high_eur


def test_pilot_uses_validated_fields_and_falls_back(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from vissotia_mvp.valuation.pilot import BINARY_INPUTS, FEATURES, PROFILE, OptunaPilot

    config = tmp_path / "pilot.json"
    config.write_text(
        json.dumps(
            {
                "model_id": "pilot",
                "version": "1",
                "artifact": "pilot.joblib",
                "sha256": "test",
                "required_binaries": [key for key in BINARY_INPUTS if key != "es_atico"],
                "routes": [
                    {"municipality": "Madrid", "province": "Madrid", "interval_log_quantile": 0.2}
                ],
            }
        )
    )

    class PilotModel:
        def predict(self, frame):
            assert pd.isna(frame.loc[0, "es_atico"])
            assert frame.loc[0, "ascensor"] == 0.0
            return [240_000.0]

    instance = service(monkeypatch)
    instance.pilot = OptunaPilot(config)
    monkeypatch.setattr(
        "vissotia_mvp.valuation.pilot.load_verified_model",
        lambda *_: {"models": {PROFILE: {"features": FEATURES, "model": PilotModel()}}},
    )
    fields = {value: "no" for key, value in BINARY_INPUTS.items() if key != "es_atico"}
    complete = request(postal_code="28080", bedrooms=2, bathrooms=1, **fields)
    response = instance.valuate(complete)
    assert response.model.model_id == "pilot"
    assert response.central_price_eur == 240_000
    assert response.interval_high_eur == pytest.approx(293_136.88, abs=0.02)

    for missing in (
        {"postal_code": None},
        {"bedrooms": None},
        {"bathrooms": None},
        {"elevator": "unknown"},
    ):
        assert instance.valuate(complete.model_copy(update=missing)).model.model_id == "test-model"
    assert instance.valuate(request()).model.model_id == "test-model"

    def invalid_bundle(*_):
        raise ModelArtifactError("Artefacto alterado")

    monkeypatch.setattr("vissotia_mvp.valuation.pilot.load_verified_model", invalid_bundle)
    assert instance.valuate(complete).model.model_id == "test-model"
