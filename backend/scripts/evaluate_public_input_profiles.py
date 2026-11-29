"""Mide el valor de los campos opcionales del formulario público con anuncios posteriores."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from evaluate_municipal_models import CAPTURE, read_gold, split_reference
from evaluate_valuation_inputs import later_cohort, metrics
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from train_basic_valuation_candidates import (
    FEATURES,
    MIN_LOCAL_SELECTION,
    MIN_WITNESSES,
    TARGET,
    residual_quantile,
)
from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation_data.contract import BOOLEAN_COLUMNS
from xgboost import XGBRegressor

ROOMS = ["dormitorios", "banos"]
POSTCODE = "codigo_postal"
BINARIES = ["es_atico", *BOOLEAN_COLUMNS]
XGB_DEFAULTS = {
    "n_estimators": 300,
    "max_depth": 3,
    "min_child_weight": 10,
    "learning_rate": 0.035,
    "reg_lambda": 3.0,
    "random_state": 42,
    "n_jobs": 2,
}
PROFILES = {
    "bedrooms_and_bathrooms": ROOMS,
    "postal_code": [POSTCODE],
    "rooms_and_postal_code": [*ROOMS, POSTCODE],
}


def normalize_optional_fields(frame: pd.DataFrame) -> pd.DataFrame:
    postcode = pd.to_numeric(frame[POSTCODE], errors="coerce")
    postcode = postcode.where(postcode.between(1000, 52999) & postcode.mod(1).eq(0))
    clean = frame.assign(codigo_postal=postcode.astype("Int64").astype("string").str.zfill(5))
    for column, maximum in zip(ROOMS, (15, 10), strict=True):
        values = pd.to_numeric(frame[column], errors="coerce")
        clean[column] = values.where(values.between(0, maximum) & values.mod(1).eq(0))
    return clean


def fit_profile(
    frame: pd.DataFrame, optional: list[str], params: dict | None = None
) -> TransformedTargetRegressor:
    numeric = ["superficie_m2", *(column for column in optional if column != POSTCODE)]
    categorical = FEATURES[:2] + ([POSTCODE] if POSTCODE in optional else [])
    features = ColumnTransformer(
        [
            ("numeric", "passthrough", numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore", min_frequency=10), categorical),
        ],
        sparse_threshold=0.0,
    )
    model = TransformedTargetRegressor(
        regressor=make_pipeline(
            features,
            XGBRegressor(**(XGB_DEFAULTS | (params or {}))),
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return model.fit(frame[FEATURES + optional], frame[TARGET])


def score_pair(models: dict, calibration: pd.DataFrame, test: pd.DataFrame) -> dict:
    scores = {}
    actual = test[TARGET].to_numpy()
    for label, (model, columns) in models.items():
        calibrated = np.maximum(model.predict(calibration[columns]), 0)
        predicted = np.maximum(model.predict(test[columns]), 0)
        q = residual_quantile(calibration[TARGET].to_numpy(), calibrated)
        scores[label] = {
            **metrics(actual, predicted, q),
            "interval_log_quantile": q,
            "mean_signed_error_eur": round(float(np.mean(predicted - actual)), 2),
        }
    baseline, enriched = scores["basic"]["mae_eur"], scores["optional"]["mae_eur"]
    return {
        "calibration_n": len(calibration),
        "metrics": scores,
        "mae_reduction_pct": round(100 * (baseline - enriched) / baseline, 2)
        if baseline > 0
        else None,
    }


def compare_profile(
    optional: list[str], fit: pd.DataFrame, calibration: pd.DataFrame, cohort: pd.DataFrame
) -> tuple[dict, dict]:
    fit = fit.dropna(subset=optional)
    calibration = calibration.dropna(subset=optional)
    available = frozenset(fit["municipio"].value_counts().loc[lambda n: n >= MIN_WITNESSES].index)
    eligible = cohort.dropna(subset=optional)
    eligible = eligible.loc[eligible["municipio"].isin(available)]
    result = {
        "optional_fields": optional,
        "fit_n": len(fit),
        "calibration_n": len(calibration),
        "eligible_n": len(eligible),
    }
    if eligible.empty or len(calibration) < MIN_LOCAL_SELECTION or len(fit) < MIN_LOCAL_SELECTION:
        return {**result, "status": "insufficient_sample"}, {}
    # Ambos candidatos se ajustan y comparan con exactamente los mismos anuncios.
    baseline = fit_profile(fit, [])
    enriched = fit_profile(fit, optional)
    models = {"basic": (baseline, FEATURES), "optional": (enriched, FEATURES + optional)}
    municipalities = {}
    for municipality, test in eligible.groupby("municipio", sort=True):
        local = calibration.loc[calibration["municipio"].eq(municipality)]
        has_local_calibration = len(local) >= MIN_LOCAL_SELECTION
        municipalities[municipality] = {
            **score_pair(models, local if has_local_calibration else calibration, test),
            "calibration_scope": "municipal" if has_local_calibration else "pooled",
            "enough_test_rows": len(test) >= MIN_LOCAL_SELECTION,
        }
    report = {
        **result,
        "status": "evaluated",
        "pooled": score_pair(models, calibration, eligible),
        "municipalities": municipalities,
    }
    return report, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="Opcional. Bundle experimental local nuevo.")
    args = parser.parse_args()
    destination = args.candidate
    if destination:
        artifact_dir = (get_settings().valuation_model_registry.parent / "artifacts").resolve()
        if destination.parent.resolve() != artifact_dir or destination.suffix != ".joblib":
            parser.error("El candidato debe ser un archivo .joblib en models/artifacts.")
        if destination.exists():
            parser.error("El archivo del candidato ya existe.")
    reference = pd.concat([read_gold(path) for path in args.reference], ignore_index=True)
    evaluation = read_gold(args.evaluation)
    if not evaluation[CAPTURE].gt(reference[CAPTURE].max()).all():
        parser.error("La evaluación debe ser posterior a las capturas de referencia.")
    fit, calibration = map(normalize_optional_fields, split_reference(reference))
    cohort, flow = later_cohort(reference, evaluation, frozenset(evaluation["municipio"]))
    cohort = normalize_optional_fields(cohort)
    assessed = {
        name: compare_profile(fields, fit, calibration, cohort) for name, fields in PROFILES.items()
    }
    report = {
        "status": "exploratory_reused_temporal_capture",
        "basic_features": FEATURES,
        "reference_captures": sorted(reference[CAPTURE].dt.strftime("%Y-%m-%d").unique()),
        **flow,
        "temporal_cohort_n": len(cohort),
        "minimum_municipal_test_n": MIN_LOCAL_SELECTION,
        "profiles": {name: profile for name, (profile, _) in assessed.items()},
    }
    if destination:
        candidates = {name: models for name, (_, models) in assessed.items() if models}
        if not candidates:
            parser.error("No hay perfiles entrenados para guardar.")
        with destination.open("xb") as bundle:
            joblib.dump(
                {"format_version": 1, "models": candidates, "report": report}, bundle, compress=3
            )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
