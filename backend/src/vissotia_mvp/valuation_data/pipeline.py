"""Procesa una captura local desde Bronze hasta Silver y Gold."""

import argparse
import hashlib
import json
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

from vissotia_mvp.valuation_data.contract import build_gold, validate_gold_contract
from vissotia_mvp.valuation_data.exploration import summarize_gold
from vissotia_mvp.valuation_data.preparation import (
    build_silver,
    normalize_column,
    validate_source_columns,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_capture(root: Path) -> tuple[pd.DataFrame, list[dict]]:
    files = sorted(root.rglob("*.csv"))
    if not files:
        raise ValueError(f"No hay CSV en {root}.")
    frames, inputs = [], []
    row_offset = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        fingerprint = sha256(path)
        frame = pd.read_csv(
            path, encoding="utf-8-sig", dtype={"Referencia": "string", "URL": "string"}
        )
        frame.columns = frame.columns.map(normalize_column)
        if frame.columns.duplicated().any():
            raise ValueError(f"Columnas ambiguas en {relative}.")
        frame["origen_dataset"] = frame["municipio"].astype("string").str.strip()
        validate_source_columns(frame, context=relative)
        frame["_source_file"] = relative
        frame["_source_row_number"] = range(row_offset, row_offset + len(frame))
        row_offset += len(frame)
        if sha256(path) != fingerprint:
            raise ValueError(f"El fichero cambió durante la lectura: {relative}.")
        inputs.append({"file": relative, "sha256": fingerprint, "rows": len(frame)})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), inputs


def process_capture(root: Path, source: str, capture: date) -> tuple[Path, Path, dict]:
    suffix = Path(source) / capture.isoformat()
    bronze_dir = root / "data" / "bronze" / suffix
    silver_dir = root / "data" / "silver" / suffix
    gold_dir = root / "data" / "gold" / suffix
    bronze, inputs = read_capture(bronze_dir)
    silver, report = build_silver(bronze, capture.isoformat())
    gold = build_gold(silver)
    if gold.empty:
        raise ValueError("La captura carece de observaciones válidas.")
    report.update(
        source=source,
        inputs=inputs,
        filas_gold=len(gold),
        municipios_gold=int(gold[["municipio", "provincia"]].drop_duplicates().shape[0]),
        validacion_contrato_gold=validate_gold_contract(gold),
        eda=summarize_gold(gold),
    )
    silver_path = silver_dir / "vissotia_valoracion_silver.parquet"
    gold_path = gold_dir / "vissotia_valoracion_gold.csv"
    report_path = gold_dir / "quality_report.json"
    with tempfile.TemporaryDirectory(dir=root / "data") as temp:
        staging = Path(temp)
        silver.to_parquet(staging / silver_path.name, index=False)
        gold.to_csv(staging / gold_path.name, index=False)
        report["output_sha256"] = {
            path.name: sha256(staging / path.name) for path in (silver_path, gold_path)
        }
        (staging / report_path.name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        for path in (silver_path, gold_path, report_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            (staging / path.name).replace(path)
    return silver_path, gold_path, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--source", required=True, choices=("fotocasa", "datavenues"))
    parser.add_argument("--capture", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    silver, gold, _ = process_capture(args.root, args.source, args.capture)
    print(f"Silver: {silver}\nGold: {gold}\nCalidad: {gold.parent / 'quality_report.json'}")


if __name__ == "__main__":
    main()
