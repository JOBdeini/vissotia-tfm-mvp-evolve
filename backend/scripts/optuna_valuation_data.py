"""Particiones sin referencias compartidas y métricas del ensayo XGBoost."""

import numpy as np
import pandas as pd
from evaluate_municipal_models import CAPTURE, IDENTIFIER
from evaluate_public_input_profiles import BINARIES, POSTCODE, normalize_optional_fields
from evaluate_valuation_inputs import metrics
from train_basic_valuation_candidates import DATE, MIN_LOCAL_SELECTION, TARGET, residual_quantile

MARKET = "_market"


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    frame = normalize_optional_fields(frame)
    frame[POSTCODE] = frame[POSTCODE].astype(object).mask(frame[POSTCODE].isna(), np.nan)
    for column in BINARIES:
        values = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = values.where(values.isin([0, 1])).astype(float)
    # La provincia evita mezclar municipios homónimos. Bilbao cambió de grafía entre capturas.
    province = frame["provincia"].replace({"Vizcaya": "Bizkaia"})
    frame[MARKET] = list(zip(frame["municipio"], province, strict=True))
    return frame


def partition(reference: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    group_dates = reference.groupby(IDENTIFIER)[DATE].max().sort_values()
    if len(group_dates) < 100:
        raise ValueError("Se necesitan al menos 100 referencias históricas.")
    cut = group_dates.iloc[len(group_dates) * 4 // 5]
    calibration_ids = group_dates.index[group_dates.ge(cut)]
    calibration = reference.loc[
        reference[IDENTIFIER].isin(calibration_ids) & reference[DATE].ge(cut)
    ]
    fit = reference.loc[~reference[IDENTIFIER].isin(calibration_ids)]
    fit_dates = group_dates.loc[group_dates.lt(cut)]
    starts = [fit_dates.iloc[len(fit_dates) * portion // 10] for portion in (5, 7, 8)] + [cut]
    folds = []
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        valid_ids = fit_dates.index[fit_dates.between(start, end, inclusive="left")]
        train = fit.loc[fit[DATE].lt(start) & ~fit[IDENTIFIER].isin(valid_ids)]
        valid = fit.loc[fit[IDENTIFIER].isin(valid_ids) & fit[DATE].ge(start)]
        witnessed = set(train[MARKET].value_counts().loc[lambda n: n >= 10].index)
        valid = valid.loc[valid[MARKET].isin(witnessed)]
        if train.empty or len(valid) < MIN_LOCAL_SELECTION:
            raise ValueError("Una ventana temporal no tiene suficientes observaciones.")
        folds.append((train, valid))
    return fit, calibration, folds


def macro_mae(frame: pd.DataFrame, predicted: np.ndarray) -> float:
    errors = np.abs(frame[TARGET].to_numpy() - predicted)
    return float(frame.assign(error=errors).groupby(MARKET)["error"].mean().mean())


def assess(evaluation, calibration, historical, estimate, calibrated) -> dict:
    actual = evaluation[TARGET].to_numpy()
    q = residual_quantile(calibration[TARGET].to_numpy(), calibrated)
    repeated = evaluation[IDENTIFIER].isin(historical[IDENTIFIER])
    latest = historical[CAPTURE].max()
    new_publications = evaluation[DATE].gt(latest)
    seen = evaluation[MARKET].isin(set(historical[MARKET]))

    def summarize(mask, quantile):
        return (
            {
                **metrics(actual[mask], estimate[mask], quantile),
                "mae_macro_municipal_eur": round(
                    macro_mae(evaluation.loc[mask], estimate[mask]), 2
                ),
            }
            if mask.any()
            else {"n": 0}
        )

    cohorts = {
        "all": pd.Series(True, index=evaluation.index),
        "known_markets": seen,
        "unknown_markets": ~seen,
        "exact_id_seen_in_history": repeated,
        "exact_id_unseen_in_history": ~repeated,
        "unseen_id_published_after_reference": ~repeated & new_publications,
        "new_publication_in_known_market": ~repeated & new_publications & seen,
    }
    municipalities = []
    for market in sorted(evaluation[MARKET].unique()):
        mask = evaluation[MARKET].isin([market])
        local = calibration[MARKET].isin([market])
        local_q = (
            residual_quantile(calibration.loc[local, TARGET].to_numpy(), calibrated[local])
            if local.sum() >= MIN_LOCAL_SELECTION
            else q
        )
        municipalities.append(
            {
                "municipality": market[0],
                "province": market[1],
                "seen_in_history": bool((seen & mask).any()),
                "calibration_n": int(local.sum()),
                "interval_log_quantile": local_q,
                "all": summarize(mask, local_q),
                "new_publications": summarize(mask & ~repeated & new_publications, local_q),
            }
        )
    return {
        "interval_log_quantile": q,
        "cohorts": {name: summarize(mask, q) for name, mask in cohorts.items()},
        "municipalities": municipalities,
    }
