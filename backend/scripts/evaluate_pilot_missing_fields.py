"""Simula características ausentes con el candidato congelado del MVP."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_municipal_models import read_gold
from evaluate_valuation_inputs import later_cohort, metrics
from optuna_valuation_data import prepare
from vissotia_mvp.valuation.model_loader import load_verified_model
from vissotia_mvp.valuation.model_selector import normalize_place
from vissotia_mvp.valuation.pilot import BINARY_INPUTS, FEATURES, PROFILE, OptunaPilot

SCENARIOS = {
    "as_observed": (),
    "attic_unknown": ("es_atico",),
    "four_binaries_unknown": ("trastero", "piscina", "zonas_verdes", "zona_deportiva"),
    "all_binaries_unknown": tuple(BINARY_INPUTS),
    "rooms_unknown": ("dormitorios", "banos"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, action="append")
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, default=Path("models/pilot.json"))
    args = parser.parse_args()
    pilot = OptunaPilot(args.pilot.resolve())
    candidate = load_verified_model(pilot.artifact, pilot.sha256)["models"][PROFILE]["model"]
    histories = pd.concat([read_gold(path) for path in args.reference], ignore_index=True)
    evaluation = read_gold(args.evaluation)
    supported = (
        evaluation["municipio"].map(normalize_place).isin({city for city, _ in pilot.quantiles})
    )
    cohort, flow = later_cohort(
        histories, evaluation, frozenset(evaluation.loc[supported, "municipio"])
    )
    cohort = prepare(cohort)
    outcomes = {}
    for name, missing in SCENARIOS.items():
        outcomes[name] = {}
        for (city, province), group in cohort.groupby(["municipio", "provincia"]):
            q = pilot.quantiles[normalize_place(city), normalize_place(province)]
            sample = group[FEATURES].copy()
            for column in missing:
                sample[column] = np.nan
            prediction = np.maximum(candidate.predict(sample), 0)
            outcomes[name][city] = metrics(group["precio_objetivo_eur"].to_numpy(), prediction, q)
    print(
        json.dumps({**flow, "n": len(cohort), "scenarios": outcomes}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
