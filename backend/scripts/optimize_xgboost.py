"""Optimiza perfiles públicos de XGBoost sin consultar el Gold de evaluación durante la búsqueda."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from evaluate_municipal_models import CAPTURE, read_gold
from evaluate_public_input_profiles import BINARIES, POSTCODE, ROOMS, XGB_DEFAULTS, fit_profile
from optuna_valuation_data import MARKET, assess, macro_mae, partition, prepare
from train_basic_valuation_candidates import DATE, FEATURES
from vissotia_mvp.core.settings import get_settings

PROFILES = {
    "basic": [],
    "rooms_and_postcode": [*ROOMS, POSTCODE],
    "rooms_postcode_and_binaries": [*ROOMS, POSTCODE, *BINARIES],
}
SEED = 42
SEARCH_DEFAULT = {
    key: XGB_DEFAULTS.get(key, 1.0)
    for key in (
        "n_estimators",
        "max_depth",
        "min_child_weight",
        "learning_rate",
        "reg_lambda",
        "subsample",
        "colsample_bytree",
    )
}


def tune(optional: list[str], folds: list, trials: int) -> optuna.Study:
    columns = FEATURES + optional

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 30),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
        }
        scores = []
        for train, validation in folds:
            model = fit_profile(train, optional, params)
            estimate = np.maximum(model.predict(validation[columns]), 0)
            scores.append(macro_mae(validation, estimate))
        trial.set_user_attr("fold_mae_macro_eur", [round(score, 2) for score in scores])
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(SEARCH_DEFAULT)
    study.optimize(objective, n_trials=trials)
    return study


def compare(reference, evaluation, trials: int) -> tuple[dict, dict]:
    reference, evaluation = prepare(reference), prepare(evaluation)
    if not evaluation[CAPTURE].gt(reference[CAPTURE].max()).all():
        raise ValueError("La evaluación debe tener una fecha de captura posterior.")
    market_counts = (
        pd.concat([reference[MARKET], evaluation[MARKET]]).drop_duplicates().map(lambda x: x[0])
    )
    if market_counts.duplicated().any():
        raise ValueError("Hay municipios homónimos. La clave del modelo requiere revisión.")
    fit, calibration, folds = partition(reference)

    # La captura final no interviene en el ajuste de los modelos ni de los intervalos.
    studies = {name: tune(fields, folds, trials) for name, fields in PROFILES.items()}
    profiles, models = {}, {}
    for name, fields in PROFILES.items():
        study = studies[name]
        columns = FEATURES + fields
        best = study.best_params
        profiles[name] = {
            "features": columns,
            "best_params": best,
            "trials": [
                {
                    "number": trial.number,
                    "params": trial.params,
                    "mean_mae_macro_eur": round(trial.value, 2),
                    **trial.user_attrs,
                }
                for trial in study.trials
            ],
            "evaluation": {},
        }
        for label, params in (("default", SEARCH_DEFAULT), ("optimized", best)):
            model = fit_profile(fit, fields, params)
            assessed = assess(
                evaluation,
                calibration,
                reference,
                np.maximum(model.predict(evaluation[columns]), 0),
                np.maximum(model.predict(calibration[columns]), 0),
            )
            profiles[name]["evaluation"][label] = assessed
            if label == "optimized":
                models[name] = {"model": model, "features": columns}
    report = {
        "status": "experimental_reused_capture_no_promotion",
        "seed": SEED,
        "optuna_version": optuna.__version__,
        "reference_rows": len(reference),
        "fit_rows": len(fit),
        "calibration_rows": len(calibration),
        "evaluation_rows": len(evaluation),
        "reference_captures": sorted(reference[CAPTURE].dt.strftime("%Y-%m-%d").unique()),
        "evaluation_capture": evaluation[CAPTURE].iloc[0].date().isoformat(),
        "binary_value_counts": {
            column: {
                "yes": int(evaluation[column].eq(1).sum()),
                "no": int(evaluation[column].eq(0).sum()),
                "unknown": int(evaluation[column].isna().sum()),
            }
            for column in BINARIES
        },
        "folds": [
            {
                "fit_n": len(train),
                "validation_n": len(valid),
                "train_last_publication": train[DATE].max().date().isoformat(),
                "validation_first_publication": valid[DATE].min().date().isoformat(),
            }
            for train, valid in folds
        ],
        "profiles": profiles,
    }
    return report, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, action="append", type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("Se necesitan al menos dos intentos por perfil.")
    if args.candidate:
        artifact_dir = (get_settings().valuation_model_registry.parent / "artifacts").resolve()
        if args.candidate.parent.resolve() != artifact_dir or args.candidate.suffix != ".joblib":
            parser.error("El candidato debe guardarse como .joblib en models/artifacts.")
        if args.candidate.exists():
            parser.error("El candidato ya existe.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    reference = pd.concat([read_gold(path) for path in args.reference], ignore_index=True)
    report, models = compare(reference, read_gold(args.evaluation), args.trials)
    if args.candidate:
        with args.candidate.open("xb") as bundle:
            joblib.dump(
                {"format_version": 1, "models": models, "report": report}, bundle, compress=3
            )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
