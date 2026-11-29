"""Evalúa un candidato congelado con una captura independiente posterior."""

import argparse
import json
from pathlib import Path

import pandas as pd
from evaluate_valuation_inputs import later_cohort, metrics
from train_basic_valuation_candidates import DATE, TARGET, champion_predictions, predict
from vissotia_mvp.core.settings import get_settings
from vissotia_mvp.valuation.model_loader import load_verified_model
from vissotia_mvp.valuation.model_registry import ModelRegistry

CAPTURE = "fecha_extraccion"
IDENTIFIER = "id_observacion"


def require_independent_capture(
    reference: pd.DataFrame, evaluation: pd.DataFrame, report: dict
) -> None:
    known_dates = {
        pd.Timestamp(date)
        for date in [report["publication_after"], *report["evaluated_capture_dates"]]
    }
    if not known_dates.issubset(set(reference[CAPTURE].dropna())):
        raise ValueError("Se requieren las capturas Gold inicial y de evaluación previa.")
    cutoff = reference[CAPTURE].max()
    if evaluation.empty or not evaluation[CAPTURE].gt(cutoff).all():
        message = (
            f"Todo el Gold de validación debe ser de una captura posterior a {cutoff:%Y-%m-%d}."
        )
        raise ValueError(message)
    if evaluation[DATE].isna().any() or not evaluation[DATE].le(evaluation[CAPTURE]).all():
        raise ValueError("El Gold contiene fechas de publicación inválidas.")
    if reference[IDENTIFIER].isna().any() or evaluation[IDENTIFIER].isna().any():
        raise ValueError("Las capturas deben contener identificadores de observación.")


def compare_frozen(bundle: dict, active, champion, cohort: pd.DataFrame) -> dict:
    cohort = cohort.assign(active_basic=champion_predictions(champion, cohort))
    by_municipality = {}
    for municipality, group in cohort.groupby("municipio"):
        plan = bundle["report"]["municipalities"][municipality]
        actual = group[TARGET].to_numpy()
        candidate = plan["selected_in_april"]
        results = {
            "active_basic": metrics(
                actual, group["active_basic"].to_numpy(), active.interval_log_quantile
            ),
        }
        for name in bundle["models"]:
            results[name] = metrics(
                actual, predict(name, bundle["models"][name], group), plan["quantiles"][name]
            )
        by_municipality[municipality] = {"candidate": candidate, "metrics": results}
    return by_municipality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Hash registrado del candidato local")
    args = parser.parse_args()
    settings = get_settings()
    artifact_dir = (settings.valuation_model_registry.parent / "artifacts").resolve()
    candidate = args.candidate.resolve()
    if candidate.parent != artifact_dir or candidate.suffix != ".joblib":
        parser.error("El candidato debe ser un .joblib local en models/artifacts.")
    bundle = load_verified_model(str(candidate), args.sha256)
    report = bundle["report"]
    reference = pd.concat(
        [
            pd.read_csv(path, usecols=[IDENTIFIER, CAPTURE], parse_dates=[CAPTURE])
            for path in args.reference
        ]
    )
    evaluation = pd.read_csv(args.evaluation, parse_dates=[CAPTURE, DATE])
    try:
        require_independent_capture(reference, evaluation, report)
    except ValueError as exc:
        parser.error(str(exc))
    declared = frozenset(report["municipalities"])
    cohort, cohort_info = later_cohort(reference, evaluation, declared)
    registry = ModelRegistry.from_json(
        settings.valuation_model_registry, artifact_override=settings.valuation_model_artifact
    )
    active = registry.evaluation_reference()
    if not declared.issubset(active.covered_municipalities):
        parser.error("El modelo activo no permite comparar todos los municipios del candidato.")
    champion = load_verified_model(active.artifact_uri, active.artifact_sha256)
    municipalities = compare_frozen(bundle, active, champion, cohort)
    print(
        json.dumps(
            {
                "candidate_sha256": args.sha256,
                "comparator": active.model_id,
                **cohort_info,
                "missing_municipalities": sorted(declared.difference(municipalities)),
                "municipalities": municipalities,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
