import importlib
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vissotia_mvp.valuation.model_selector import NoValidatedModelError


@pytest.fixture
def comparador(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts" / "valoracion_experimental"
    monkeypatch.syspath_prepend(str(scripts))
    return importlib.import_module("comparar")


def test_comparacion_preserva_ausencias_y_separa_la_horquilla(comparador, monkeypatch):
    caso = comparador.Caso(
        id="ficticio",
        entrada={
            "municipality": "cordoba",
            "province": "CORDOBA",
            "surface_m2": 85,
            "property_type": "Plurifamiliar",
            "address": "Dirección ficticia",
            "proposed_price_eur": 125_000,
            "elevator": "no",
        },
    )
    paquete = {
        "manifiesto": {"id_modelo": "catboost-piloto"},
        "mercados_entrenados": [("Plurifamiliar", "Córdoba", "Córdoba")],
    }

    def predecir(_paquete, x):
        assert x.at[0, "municipio"] == x.at[0, "provincia"] == "Córdoba"
        assert x.at[0, "ascensor"] == 0
        assert pd.isna(x.at[0, "garaje"])
        assert "address" not in x and "proposed_price_eur" not in x
        return pd.DataFrame(
            [
                {
                    "estado": "piloto",
                    "nivel_ajuste": "municipio",
                    "precio_anunciado_estimado_eur": 120_000,
                    "precio_modelo_base_eur": 122_000,
                }
            ]
        )

    aprobado = SimpleNamespace(
        model=SimpleNamespace(model_id="xgb"),
        central_price_eur=130_000,
        interval_low_eur=90_000,
        interval_high_eur=180_000,
    )
    monkeypatch.setattr(comparador, "predecir_piloto", predecir)
    salida = comparador.comparar(caso, SimpleNamespace(valuate=lambda _: aprobado), paquete)
    assert salida["diferencia_catboost_menos_aprobado_eur"] == -10_000
    assert salida["aprobado"]["horquilla_eur"] == [90_000, 180_000]
    assert salida["catboost"]["horquilla_eur"] is None
    assert "Dirección ficticia" not in str(salida)


def test_comparacion_conserva_el_estado_fuera_de_cobertura(comparador, monkeypatch):
    def sin_modelo(_entrada):
        raise NoValidatedModelError

    caso = comparador.Caso(
        id="ficticio",
        entrada={
            "municipality": "Municipio ficticio",
            "province": "Madrid",
            "surface_m2": 85,
            "property_type": "Plurifamiliar",
        },
    )
    paquete = {"manifiesto": {"id_modelo": "catboost-piloto"}, "mercados_entrenados": []}
    monkeypatch.setattr(
        comparador,
        "predecir_piloto",
        lambda *_: pd.DataFrame(
            [
                {
                    "estado": "mercado_sin_soporte",
                    "nivel_ajuste": "sin_estimacion",
                }
            ]
        ),
    )
    salida = comparador.comparar(caso, SimpleNamespace(valuate=sin_modelo), paquete)
    assert salida["aprobado"]["estado"] == salida["catboost"]["estado"] == "mercado_sin_soporte"
    assert salida["diferencia_catboost_menos_aprobado_eur"] is None
    assert "precio_eur" not in salida["catboost"]
