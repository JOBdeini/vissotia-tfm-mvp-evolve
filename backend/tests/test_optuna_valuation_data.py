from pathlib import Path

import pandas as pd


def test_repeated_reference_does_not_cross_training_and_calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from optuna_valuation_data import DATE, IDENTIFIER, MARKET, partition

    days = pd.date_range("2026-01-01", periods=420)
    history = pd.DataFrame(
        {
            DATE: days,
            IDENTIFIER: [f"listing-{i}" for i in range(len(days))],
            MARKET: [("Madrid", "Madrid")] * len(days),
        }
    )
    repeated = pd.DataFrame(
        [{DATE: days[0], IDENTIFIER: "listing-419", MARKET: ("Madrid", "Madrid")}]
    )
    fit, calibration, folds = partition(pd.concat([history, repeated], ignore_index=True))

    assert "listing-419" not in set(fit[IDENTIFIER])
    assert "listing-419" in set(calibration[IDENTIFIER])
    assert set(fit[IDENTIFIER]).isdisjoint(calibration[IDENTIFIER])
    for train, validation in folds:
        assert train[DATE].max() < validation[DATE].min()
        assert set(train[IDENTIFIER]).isdisjoint(validation[IDENTIFIER])
