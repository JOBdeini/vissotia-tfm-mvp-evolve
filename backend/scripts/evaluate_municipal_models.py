"""Evalúa modelos básicos por municipio en una captura posterior al ajuste."""

import argparse
import json
from pathlib import Path

import pandas as pd
from evaluate_valuation_inputs import later_cohort, metrics
from train_basic_valuation_candidates import (
    DATE,
    MIN_LOCAL_SELECTION,
    MIN_WITNESSES,
    TARGET,
    champion_predictions,
    predict,
    residual_quantile,
    train_models,
)
from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.model_loader import load_verified_model
from vissotia_mvp.valuation.model_registry import ModelRegistry

CAPTURE = "fecha_extraccion"
IDENTIFIER = "id_observacion"


def read_gold(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=[DATE, CAPTURE])
    required = [
        DATE,
        CAPTURE,
        IDENTIFIER,
        "municipio",
        "provincia",
        "tipologia",
        "superficie_m2",
        TARGET,
    ]
    if (
        frame.empty
        or frame[required].isna().any().any()
        or frame[IDENTIFIER].duplicated().any()
        or frame[CAPTURE].nunique() != 1
        or frame[DATE].gt(frame[CAPTURE]).any()
        or not frame[["superficie_m2", TARGET]].gt(0).all().all()
    ):
        raise ValueError(f"Gold inválido para una sola captura: {path}.")
    return frame


def split_reference(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    unique = reference.sort_values(CAPTURE).drop_duplicates(IDENTIFIER, keep="last")
    calibration_start = unique[DATE].sort_values().iloc[len(unique) * 4 // 5]
    fit = unique.loc[unique[DATE] < calibration_start]
    calibration = unique.loc[unique[DATE] >= calibration_start]
    if fit.empty or len(calibration) < MIN_LOCAL_SELECTION:
        raise ValueError("Las referencias no permiten ajustar y calibrar por fecha de publicación.")
    return fit, calibration


def assess(reference: pd.DataFrame, evaluation: pd.DataFrame) -> dict:
    cutoff = reference[CAPTURE].max()
    if not evaluation[CAPTURE].gt(cutoff).all():
        raise ValueError("La evaluación debe ser posterior a las capturas de referencia.")
    fit, calibration = split_reference(reference)
    models = train_models(fit)
    seen = frozenset(models["municipal_eur_m2"]["municipal"])
    cohort, flow = later_cohort(reference, evaluation, frozenset(evaluation["municipio"]))
    settings = get_settings()
    registry = ModelRegistry.from_json(
        settings.valuation_model_registry, artifact_override=settings.valuation_model_artifact
    )
    active = registry.evaluation_reference()
    champion = load_verified_model(active.artifact_uri, active.artifact_sha256)
    results = []
    for (municipality, province), total in evaluation.groupby(["municipio", "provincia"]):
        test = cohort.loc[cohort["municipio"].eq(municipality) & cohort["provincia"].eq(province)]
        n = len(test)
        entry = {
            "municipality": municipality,
            "province": province,
            "gold_n": len(total),
            "test_n": n,
        }
        results.append(entry)
        if municipality not in seen or n == 0:
            entry["status"] = (
                "no_local_history" if municipality not in seen else "no_temporal_sample"
            )
            continue
        historical = calibration.loc[calibration["municipio"].eq(municipality)]
        local_calibration = len(historical) >= MIN_LOCAL_SELECTION
        calibration_data = historical if local_calibration else calibration
        actual = test[TARGET].to_numpy()
        local = {}
        for name, model in models.items():
            q = residual_quantile(
                calibration_data[TARGET].to_numpy(), predict(name, model, calibration_data)
            )
            local[name] = metrics(actual, predict(name, model, test), q)
        if municipality in active.covered_municipalities:
            local["active_basic"] = metrics(
                actual, champion_predictions(champion, test), active.interval_log_quantile
            )
        entry.update(
            status="ranked" if n >= MIN_LOCAL_SELECTION else "small_temporal_sample",
            calibration_scope="municipality" if local_calibration else "pooled",
            calibration_n=len(calibration_data),
            best_observed=min(local, key=lambda name: local[name]["mae_eur"])
            if n >= MIN_LOCAL_SELECTION
            else None,
            metrics=local,
        )
    return {
        "status": "experimental",
        "reference_captures": sorted(reference[CAPTURE].dt.strftime("%Y-%m-%d").unique()),
        "fit_n": len(fit),
        "calibration_n": len(calibration),
        "calibration_from": calibration[DATE].min().date().isoformat(),
        "minimum_local_witnesses": MIN_WITNESSES,
        "minimum_temporal_test_n_for_ranking": MIN_LOCAL_SELECTION,
        **flow,
        "municipalities": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    args = parser.parse_args()
    reference = pd.concat([read_gold(path) for path in args.reference], ignore_index=True)
    report = assess(reference, read_gold(args.evaluation))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
