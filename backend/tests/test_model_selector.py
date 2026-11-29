import pytest
from vissotia_mvp.valuation.model_registry import ModelRegistry, RegisteredModel
from vissotia_mvp.valuation.model_selector import GeographicModelSelector, NoValidatedModelError


def model(model_id: str, scope: str, municipalities: set[str]) -> RegisteredModel:
    return RegisteredModel(
        model_id=model_id,
        family="test",
        version="1",
        scope=scope,  # type: ignore[arg-type]
        covered_municipalities=frozenset(municipalities),
        approved=True,
        artifact_uri="models/artifacts/test.joblib",
        artifact_sha256="test-sha256",
        interval_log_quantile=0.4,
        interval_nominal_coverage=0.9,
        interval_observed_coverage=0.9,
    )


def test_municipal_model_has_priority_over_global_model() -> None:
    selector = GeographicModelSelector(
        ModelRegistry(
            [
                model("global", "global", set()),
                model("madrid", "municipality", {"Madrid"}),
            ]
        )
    )

    assert selector.select("Madrid").model_id == "madrid"


def test_place_normalization_handles_accents() -> None:
    selector = GeographicModelSelector(
        ModelRegistry([model("cordoba", "municipality", {"Córdoba"})])
    )

    assert selector.select("cordoba").model_id == "cordoba"


def test_uncovered_municipality_requires_abstention() -> None:
    selector = GeographicModelSelector(ModelRegistry([model("madrid", "municipality", {"Madrid"})]))

    with pytest.raises(NoValidatedModelError):
        selector.select("Cuenca")


def test_explicit_route_prioritizes_approved_model_for_municipality_and_province() -> None:
    registry = ModelRegistry(
        [model("mun", "municipality", {"Córdoba"}), model("group", "group", {"Córdoba"})],
        municipal_routes=(("Córdoba", "Córdoba", "group"),),
    )
    selector = GeographicModelSelector(registry)

    assert selector.select("cordoba", "cordoba").model_id == "group"
    assert selector.select("cordoba").model_id == "mun"


def test_route_cannot_activate_an_unapproved_candidate() -> None:
    from dataclasses import replace

    candidate = replace(model("candidate", "municipality", {"Madrid"}), approved=False)
    registry = ModelRegistry([candidate], municipal_routes=(("Madrid", "Madrid", "candidate"),))

    with pytest.raises(ValueError, match="sin aprobación"):
        GeographicModelSelector(registry)
