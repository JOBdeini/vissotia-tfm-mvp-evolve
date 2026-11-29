"""Compara referencias y modelos poblacionales dejando fuera un municipio entero."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from build_municipal_catalog import key
from evaluate_valuation_inputs import metrics
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from train_basic_valuation_candidates import (
    MIN_LOCAL_SELECTION,
    MIN_WITNESSES,
    TARGET,
    residual_quantile,
)
from vissotia_mvp.valuation.model_selector import normalize_place

MANDATORY_COLUMNS = [
    "id_observacion",
    "fecha_extraccion",
    "municipio",
    "provincia",
    "tipologia",
    "superficie_m2",
    TARGET,
]
METHODS = (
    "global_eur_m2",
    "population_band_eur_m2",
    "nearest_population_eur_m2",
    "ridge_basic",
    "ridge_population",
)


def population_from_catalog(path: Path, gold: pd.DataFrame) -> dict:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(path.with_name(catalog["manifest"]).read_text(encoding="utf-8"))
    by_name: dict[str, list[tuple[str, dict]]] = {}
    for code, item in catalog["municipalities"].items():
        by_name.setdefault(key(item["municipality"]), []).append((code, item))
    municipalities = []
    for municipality, province in (
        gold[["municipio", "provincia"]].drop_duplicates().itertuples(index=False)
    ):
        matches = by_name.get(key(municipality), [])
        if len(matches) != 1:
            raise ValueError(
                f"El municipio {municipality}, {province} requiere un código INE revisado."
            )
        code, item = matches[0]
        municipalities.append(
            {
                "code": code,
                "municipality": municipality,
                "province": province,
                "population": item["population"],
            }
        )
    return {
        "reference_date": manifest["population_reference_date"],
        "source": "INE 29005",
        "municipalities": municipalities,
    }


def attach_population(gold: pd.DataFrame, population: dict) -> pd.DataFrame:
    names = ["municipality", "province"]
    population_frame = pd.DataFrame(population["municipalities"])
    for column in names:
        population_frame[column] = population_frame[column].map(normalize_place)
    if (
        population_frame.duplicated(names).any()
        or population_frame["code"].duplicated().any()
        or not population_frame["population"].gt(0).all()
    ):
        raise ValueError("La tabla demográfica contiene duplicados o poblaciones inválidas.")
    frame = gold.assign(
        municipality=gold["municipio"].map(normalize_place),
        province=gold["provincia"].map(normalize_place),
    ).merge(population_frame, how="left", on=names, validate="many_to_one")
    missing = frame.loc[frame["code"].isna(), ["municipio", "provincia"]].drop_duplicates()
    if not missing.empty:
        raise ValueError("Falta población municipal para: " + missing.to_string(index=False))
    frame["population_band"] = pd.cut(
        frame["population"],
        [0, 100_000, 250_000, 500_000, 1_000_000, np.inf],
        labels=["<100k", "100k–249k", "250k–499k", "500k–999k", "≥1M"],
        right=False,
    )
    return frame


def fit_and_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    priced = train.assign(eur_m2=train[TARGET] / train["superficie_m2"])
    municipal = priced.groupby(["population_band", "code"], observed=True)["eur_m2"].agg(
        ["median", "count"]
    )
    municipal = municipal.loc[municipal["count"] >= MIN_WITNESSES]
    if municipal.empty:
        raise ValueError("Se necesitan al menos diez testigos en algún municipio de ajuste.")
    by_band = municipal.groupby(level="population_band", observed=True)["median"].agg(
        ["median", "count"]
    )
    band_rates = by_band.loc[by_band["count"] >= 2, "median"]
    global_rate = municipal["median"].median()
    local_rates = test["population_band"].astype(str).map(band_rates)
    representatives = train.drop_duplicates("code").set_index("code")["population"]
    candidate_codes = municipal.index.get_level_values("code")
    target_population = int(test["population"].iloc[0])
    distances = (np.log(representatives.loc[candidate_codes]) - np.log(target_population)).abs()
    nearest = str(distances.sort_index().idxmin())
    nearest_rate = municipal.xs(nearest, level="code")["median"].iloc[0]
    predictions = {
        "nearest_population_eur_m2": (test["superficie_m2"] * nearest_rate).to_numpy(),
        "global_eur_m2": (test["superficie_m2"] * global_rate).to_numpy(),
        "population_band_eur_m2": (
            test["superficie_m2"] * local_rates.fillna(global_rate)
        ).to_numpy(),
    }
    group_sizes = train.groupby("code")["code"].transform("size")
    weights = (1 / group_sizes) / (1 / group_sizes).mean()
    for method, numeric in (
        ("ridge_basic", ["superficie_m2"]),
        ("ridge_population", ["superficie_m2", "population"]),
    ):
        model = TransformedTargetRegressor(
            regressor=make_pipeline(
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            make_pipeline(FunctionTransformer(np.log), StandardScaler()),
                            numeric,
                        ),
                        ("type", OneHotEncoder(handle_unknown="ignore"), ["tipologia"]),
                    ]
                ),
                Ridge(alpha=10.0),
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        model.fit(train, train[TARGET], ridge__sample_weight=weights)
        predictions[method] = np.maximum(model.predict(test), 0)
    return predictions, {
        "band_used_global_fallback": bool(local_rates.isna().all()),
        "nearest_representative_code": nearest,
        "nearest_representative_population": int(representatives[nearest]),
        "population_ratio_to_representative": round(
            target_population / representatives[nearest], 3
        ),
    }


def evaluate(frame: pd.DataFrame) -> dict:
    if frame["code"].nunique() < 4:
        raise ValueError("Se necesitan al menos cuatro municipios para esta evaluación.")
    results = {}
    for held_code, test in frame.groupby("code", sort=True):
        train = frame.loc[frame["code"] != held_code]
        predictions, transfer = fit_and_predict(train, test)
        # Los cuantiles se estiman sin el municipio de prueba, simulando otras ciudades nuevas.
        calibration_actual = []
        calibration_predictions = {name: [] for name in METHODS}
        for calibration_code, calibration in train.groupby("code", sort=True):
            fit = train.loc[train["code"] != calibration_code]
            estimated, _ = fit_and_predict(fit, calibration)
            calibration_actual.append(calibration[TARGET].to_numpy())
            for name in METHODS:
                calibration_predictions[name].append(estimated[name])
        actual = test[TARGET].to_numpy()
        outcome = {}
        for name in METHODS:
            q = residual_quantile(
                np.concatenate(calibration_actual), np.concatenate(calibration_predictions[name])
            )
            outcome[name] = metrics(actual, predictions[name], q)
        results[held_code] = {
            "municipality": test["municipio"].iloc[0],
            "province": test["provincia"].iloc[0],
            "population_band": str(test["population_band"].iloc[0]),
            "population_outside_training_range": not (
                train["population"].min() <= test["population"].iloc[0] <= train["population"].max()
            ),
            "population": int(test["population"].iloc[0]),
            **transfer,
            "best_observed": min(outcome, key=lambda name: outcome[name]["mae_eur"]),
            "metrics": outcome,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True, help="Gold local de una captura")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--catalog", type=Path)
    sources.add_argument(
        "--population",
        type=Path,
        default=Path(__file__).parent / "data" / "municipal_population_2025.json",
    )
    args = parser.parse_args()
    gold = pd.read_csv(args.gold, usecols=MANDATORY_COLUMNS, parse_dates=["fecha_extraccion"])
    if (
        gold.empty
        or gold.isna().any().any()
        or gold["id_observacion"].duplicated().any()
        or gold["fecha_extraccion"].nunique() != 1
        or not gold[["superficie_m2", TARGET]].gt(0).all().all()
    ):
        raise ValueError("Se requiere una sola captura Gold válida, sin duplicados ni nulos.")
    sizes = gold.groupby(["municipio", "provincia"])["id_observacion"].transform("size")
    excluded = (
        gold.loc[sizes.lt(MIN_LOCAL_SELECTION)]
        .groupby(["municipio", "provincia"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records")
    )
    gold = gold.loc[sizes.ge(MIN_LOCAL_SELECTION)]
    population = (
        population_from_catalog(args.catalog, gold)
        if args.catalog
        else json.loads(args.population.read_text(encoding="utf-8"))
    )
    if pd.Timestamp(population["reference_date"]) > gold["fecha_extraccion"].iloc[0]:
        raise ValueError("La referencia de población debe ser anterior a la captura.")
    results = evaluate(attach_population(gold, population))
    macro = {
        name: {
            metric: round(
                float(np.mean([item["metrics"][name][metric] for item in results.values()])), 2
            )
            for metric in (
                "mae_eur",
                "mdape_pct",
                "coverage_pct",
                "median_interval_width_pct_of_actual",
            )
        }
        for name in METHODS
    }
    print(
        json.dumps(
            {
                "status": "exploratory_geographic_backtest",
                "capture_date": gold["fecha_extraccion"].iloc[0].date().isoformat(),
                "population_reference_date": population["reference_date"],
                "population_source": population["source"],
                "total_listings": len(gold),
                "minimum_test_n_per_municipality": MIN_LOCAL_SELECTION,
                "excluded_small_municipalities": excluded,
                "municipality_macro_average": macro,
                "municipalities": results,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
