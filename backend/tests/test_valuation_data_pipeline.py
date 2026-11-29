import json
from datetime import date

import pandas as pd
from vissotia_mvp.valuation_data.pipeline import process_capture, sha256


def test_pipeline_deduplicates_across_files_without_exporting_contact_data(tmp_path):
    day = date(2026, 11, 27)
    bronze = tmp_path / "data/bronze/fotocasa/2026-11-27"
    bronze.mkdir(parents=True)
    sample = {
        "Referencia": "00123",
        "Operación": "Venta",
        "Tipología": "Plurifamiliar",
        "Municipio": "Madrid",
        "Provincia": "Madrid",
        "Latitud": 40.41,
        "Longitud": -3.7,
        "Fecha de creación": "2026-11-27 12:00:00",
        "Superficie": 80,
        "Precio": 300000,
        "Teléfono": "contacto ficticio",
        "Ascensor": "No informado",
    }
    for filename in ("a.csv", "b.csv"):
        pd.DataFrame([sample]).to_csv(bronze / filename, index=False)
    before = {path.name: sha256(path) for path in bronze.glob("*.csv")}

    silver, gold, report = process_capture(tmp_path, "fotocasa", day)
    assert report["filas_bronze"] == 2
    assert report["duplicados_eliminados"] == 1
    assert report["filas_gold"] == 1
    for frame in (pd.read_parquet(silver), pd.read_csv(gold)):
        assert {"referencia", "telefono"}.isdisjoint(frame.columns)
        assert frame["ascensor"].isna().all()
    quality_file = gold.with_name("quality_report.json")
    assert json.loads(quality_file.read_text())["output_sha256"][gold.name] == sha256(gold)
    _, _, repeated = process_capture(tmp_path, "fotocasa", day)
    assert repeated["output_sha256"] == report["output_sha256"]
    assert before == {path.name: sha256(path) for path in bronze.glob("*.csv")}
