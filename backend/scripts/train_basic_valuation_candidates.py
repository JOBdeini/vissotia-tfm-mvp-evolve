"""Entrena y compara candidatos experimentales para consultas inmobiliarias básicas."""

import argparse
import json
import math
from datetime import UTC
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evaluate_valuation_inputs import later_cohort, metrics
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.feature_builder import build_feature_frame
from vissotia_mvp.valuation.model_loader import load_verified_model
from vissotia_mvp.valuation.model_registry import ModelRegistry
from vissotia_mvp.valuation.schemas import PublicValuationInput

DATE = "fecha_publicacion"
TARGET = "precio_objetivo_eur"
FEATURES = ["municipio", "tipologia", "superficie_m2"]
MIN_WITNESSES = 10
MIN_LOCAL_SELECTION = 30
NOMINAL_COVERAGE = 0.90


def split_april(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = frame.sort_values(DATE)
    selection_start = frame.iloc[math.floor(len(frame) * 0.60)][DATE]
    calibration_start = frame.iloc[math.floor(len(frame) * 0.80)][DATE]
    fit = frame.loc[frame[DATE] < selection_start]
    select = frame.loc[frame[DATE].between(selection_start, calibration_start, inclusive="left")]
    calibrate = frame.loc[frame[DATE] >= calibration_start]
    if fit.empty or select.empty or calibrate.empty:
        raise ValueError("Los cortes temporales dejan alguna partición vacía.")
    return fit, select, calibrate


def train_models(frame: pd.DataFrame) -> dict:
    prices_m2 = frame.assign(price_m2=frame[TARGET] / frame["superficie_m2"])
    grouped = prices_m2.groupby("municipio")["price_m2"].agg(["median", "count"])
    municipal = grouped.loc[grouped["count"] >= MIN_WITNESSES, "median"].to_dict()

    ridge_columns = ColumnTransformer(
        [
            (
                "area",
                make_pipeline(FunctionTransformer(np.log), StandardScaler()),
                ["superficie_m2"],
            ),
            ("location_type", OneHotEncoder(handle_unknown="ignore"), FEATURES[:2]),
        ]
    )
    tree_columns = ColumnTransformer(
        [
            ("area", "passthrough", ["superficie_m2"]),
            ("location_type", OneHotEncoder(handle_unknown="ignore"), FEATURES[:2]),
        ]
    )
    regressors = {
        "ridge_basic": make_pipeline(ridge_columns, Ridge(alpha=10.0)),
        "xgboost_basic": make_pipeline(
            tree_columns,
            XGBRegressor(
                n_estimators=300,
                max_depth=3,
                min_child_weight=10,
                learning_rate=0.035,
                reg_lambda=3.0,
                random_state=42,
                n_jobs=2,
            ),
        ),
    }
    models = {
        "municipal_eur_m2": {
            "municipal": municipal,
            "global": float(prices_m2["price_m2"].median()),
        }
    }
    for name, regressor in regressors.items():
        models[name] = TransformedTargetRegressor(
            regressor=regressor, func=np.log1p, inverse_func=np.expm1
        ).fit(frame[FEATURES], frame[TARGET])
    return models


def predict(name: str, model, frame: pd.DataFrame) -> np.ndarray:
    if name == "municipal_eur_m2":
        rates = frame["municipio"].map(model["municipal"]).fillna(model["global"])
        return (rates * frame["superficie_m2"]).to_numpy()
    return np.maximum(model.predict(frame[FEATURES]).astype(float), 0)


def absolute_errors(models: dict, frame: pd.DataFrame) -> dict[str, float]:
    return {
        name: float(np.abs(predict(name, model, frame) - frame[TARGET].to_numpy()).mean())
        for name, model in models.items()
    }


def residual_quantile(actual: np.ndarray, predicted: np.ndarray) -> float:
    residuals = np.sort(np.abs(np.log1p(actual) - np.log1p(predicted)))
    rank = math.ceil((residuals.size + 1) * NOMINAL_COVERAGE)
    if rank > residuals.size:
        raise ValueError("La muestra es demasiado pequeña para calibrar la cobertura objetivo.")
    return float(residuals[rank - 1])


def champion_predictions(model, frame: pd.DataFrame) -> np.ndarray:
    features = []
    for row in frame.itertuples(index=False):
        request = PublicValuationInput(
            municipality=row.municipio,
            province=row.municipio,
            property_type=row.tipologia,
            surface_m2=row.superficie_m2,
        )
        timestamp = row.fecha_extraccion.to_pydatetime().replace(tzinfo=UTC)
        features.append(build_feature_frame(request, requested_at=timestamp))
    return np.maximum(model.predict(pd.concat(features, ignore_index=True)), 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="Bundle experimental .joblib de salida")
    args = parser.parse_args()
    settings = get_settings()
    registry = ModelRegistry.from_json(
        settings.valuation_model_registry, artifact_override=settings.valuation_model_artifact
    )
    active = registry.evaluation_reference()
    dates = ["fecha_extraccion", DATE]
    reference = pd.read_csv(args.reference, parse_dates=dates)
    evaluation = pd.read_csv(args.evaluation, parse_dates=dates)
    if reference["id_observacion"].duplicated().any() or reference[dates].isna().any().any():
        raise ValueError("La captura inicial contiene IDs repetidos o fechas nulas.")
    cohort, cohort_info = later_cohort(reference, evaluation, active.covered_municipalities)
    april = reference.loc[reference["municipio"].isin(active.covered_municipalities)]
    fit, select, calibrate = split_april(april)
    trial_models = train_models(fit)
    models = train_models(pd.concat([fit, select]))
    champion = load_verified_model(active.artifact_uri, active.artifact_sha256)
    cohort["active_basic"] = champion_predictions(champion, cohort)
    global_errors = absolute_errors(trial_models, select)
    municipalities = {}
    for municipality, observed in cohort.groupby("municipio", sort=True):
        selection = select.loc[select["municipio"] == municipality]
        calibration = calibrate.loc[calibrate["municipio"] == municipality]
        scores = (
            absolute_errors(trial_models, selection)
            if len(selection) >= MIN_LOCAL_SELECTION
            else global_errors
        )
        selected = min(scores, key=scores.__getitem__)
        calibration_data = calibration if len(calibration) >= MIN_LOCAL_SELECTION else calibrate
        actual = observed[TARGET].to_numpy()
        quantiles = {
            name: residual_quantile(
                calibration_data[TARGET].to_numpy(), predict(name, model, calibration_data)
            )
            for name, model in models.items()
        }
        municipalities[municipality] = {
            "selected_in_april": selected,
            "selection_scope": "municipality" if scores is not global_errors else "group",
            "selection_n": int(len(selection) if scores is not global_errors else len(select)),
            "selection_mae_eur": {name: round(score, 2) for name, score in scores.items()},
            "calibration_scope": "municipality" if calibration_data is calibration else "group",
            "calibration_n": int(len(calibration_data)),
            "quantiles": quantiles,
            "evaluation": {
                "active_basic": metrics(
                    actual, observed["active_basic"].to_numpy(), active.interval_log_quantile
                ),
                **{
                    name: metrics(actual, predict(name, model, observed), quantiles[name])
                    for name, model in models.items()
                },
            },
        }
    report = {
        "status": "experimental",
        "features": FEATURES,
        "april_fit": {"n": len(fit), "through": fit[DATE].max().date().isoformat()},
        "april_selection": {"n": len(select), "through": select[DATE].max().date().isoformat()},
        "april_calibration": {
            "n": len(calibrate),
            "from": calibrate[DATE].min().date().isoformat(),
        },
        **cohort_info,
        "municipalities": municipalities,
    }
    if args.candidate:
        artifact_dir = (settings.valuation_model_registry.parent / "artifacts").resolve()
        if args.candidate.resolve().parent != artifact_dir or args.candidate.suffix != ".joblib":
            raise ValueError("El bundle experimental debe ser un .joblib en models/artifacts.")
        with args.candidate.open("xb") as destination:
            joblib.dump({"models": models, "report": report}, destination)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
