import pytest
from pydantic import ValidationError
from vissotia_mvp.valuation.schemas import PublicValuationInput


def minimum_input(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "municipality": "Madrid",
        "province": "Madrid",
        "surface_m2": 90,
        "property_type": "Plurifamiliar",
    }
    payload.update(overrides)
    return payload


def test_unknown_binary_values_are_preserved() -> None:
    valuation = PublicValuationInput.model_validate(minimum_input(elevator="unknown"))

    assert valuation.elevator == "unknown"


@pytest.mark.parametrize("forbidden_field", ["renovation_year", "ine_population", "google_poi"])
def test_advanced_private_fields_are_rejected(forbidden_field: str) -> None:
    with pytest.raises(ValidationError):
        PublicValuationInput.model_validate(minimum_input(**{forbidden_field: 1}))


def test_proposed_price_is_not_a_required_model_feature() -> None:
    valuation = PublicValuationInput.model_validate(
        minimum_input(address="Calle de ejemplo, 1", door="A", proposed_price_eur=300_000)
    )

    assert "proposed_price_eur" not in valuation.model_features()
    assert "address" not in valuation.model_features()
    assert "door" not in valuation.model_features()



def test_detailed_profile_accepts_explicit_unknown_elevator_and_zero_counts() -> None:
    valuation = PublicValuationInput.model_validate(
        minimum_input(
            profile="detailed", postal_code="28012", bedrooms=0, bathrooms=0, elevator="unknown"
        )
    )
    assert valuation.elevator == "unknown"
    assert "profile" not in valuation.model_features()


@pytest.mark.parametrize("missing", ["postal_code", "bedrooms", "bathrooms", "elevator"])
def test_detailed_profile_rejects_missing_required_field(missing: str) -> None:
    payload = minimum_input(
        profile="detailed", postal_code="28012", bedrooms=2, bathrooms=1, elevator="yes"
    )
    del payload[missing]
    with pytest.raises(ValidationError, match="El perfil detallado requiere"):
        PublicValuationInput.model_validate(payload)
