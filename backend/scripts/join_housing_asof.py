"""Une anuncios con referencias municipales ya publicadas en la fecha elegida."""

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from build_municipal_catalog import URBAN_CODES, key, unique_names, write_json

PRESS_URL = "https://www.ine.es/dyngs/Prensa/UA2025.htm"
PRESS_DATE = "2025-10-23"
REFERENCE_YEAR = 2024


def read_archived_edition(path: Path, municipalities: pd.DataFrame) -> pd.DataFrame:
    page = path.read_text(encoding="utf-8")
    if not re.search(r'"datePublished"\s*:\s*"2025-10-23\b', page):
        raise ValueError("La nota archivada no corresponde a Indicadores Urbanos de 2025.")
    codes = unique_names(municipalities)
    available_codes = set(municipalities["municipality_code"])
    codes.update({name: code for name, code in URBAN_CODES.items() if code in available_codes})
    datasets = []
    for table, measure, label in (
        ("tabla1_data", "eur_per_dwelling", "Mayor precio medio"),
        ("tabla2_data", "eur_per_m2", "Mayor precio medio por metro cuadrado"),
    ):
        match = re.search(rf'<textarea\s+aria-labelledby="{table}">(.*?)</textarea>', page, re.S)
        if match is None:
            raise ValueError(f"No se encontró la tabla de 2025: {measure}.")
        payload = json.loads(html.unescape(match[1]))
        if payload["category"][0] != label or len(payload["data"]) % 4:
            raise ValueError(f"La estructura de la tabla de 2025 ha cambiado: {measure}.")
        for name, value in zip(payload["data"][::2], payload["data"][1::2], strict=True):
            code = codes.get(key(name))
            if code is None:
                raise ValueError(f"Municipio histórico sin código único: {name}.")
            datasets.append(
                {
                    "municipality_code": code,
                    "year": REFERENCE_YEAR,
                    "housing_type": "total",
                    "measure": measure,
                    "value": int(value.replace(".", "")),
                    "status": "published",
                    "source_table": f"IU2025:{table}",
                    "edition_published_at": PRESS_DATE,
                }
            )
    return pd.DataFrame(datasets)


def join_asof(
    gold: pd.DataFrame,
    crosswalk: pd.DataFrame,
    prices: pd.DataFrame,
    date_column: str,
    measure: str,
    housing_type: str,
) -> pd.DataFrame:
    aliases = crosswalk.rename(
        columns={"mun_name_gold": "municipio", "province_name_gold": "provincia"}
    )
    rows = gold.merge(aliases, on=["municipio", "provincia"], how="left", validate="many_to_one")
    rows = rows.assign(
        as_of=pd.to_datetime(rows[date_column], errors="raise"), row_order=range(len(rows))
    )
    if rows["as_of"].isna().any():
        raise ValueError("Hay anuncios sin fecha de valoración válida.")
    selected = prices.loc[
        prices["measure"].eq(measure)
        & prices["housing_type"].eq(housing_type)
        & prices["status"].eq("published")
        & prices["value"].notna()
    ].copy()
    selected["published_at"] = pd.to_datetime(selected.pop("edition_published_at"), errors="raise")
    keys = ["municipality_code", "published_at", "year"]
    if selected[keys].isna().any().any() or selected.duplicated(keys).any():
        raise ValueError("Hay fechas, códigos o series históricas duplicadas o incompletas.")
    # Dentro de una edición, toma el último año con dato publicado.
    selected = selected.sort_values("year").drop_duplicates(keys[:2], keep="last")
    # Si una edición posterior solo trae un año anterior, conserva la referencia más reciente.
    selected = selected.sort_values("published_at")
    best_year = selected.groupby("municipality_code")["year"].cummax()
    selected = selected.loc[selected["year"].eq(best_year)].copy()
    rows["municipality_code"] = rows["municipality_code"].astype("string")
    selected["municipality_code"] = selected["municipality_code"].astype("string")
    out = pd.merge_asof(
        rows.sort_values("as_of"),
        selected,
        left_on="as_of",
        right_on="published_at",
        by="municipality_code",
        direction="backward",
    ).sort_values("row_order")
    if len(out) != len(gold) or out["published_at"].gt(out["as_of"]).any():
        raise ValueError("El cruce alteró la cardinalidad o incorporó una edición futura.")
    return out[
        [
            "id_observacion",
            "fecha_extraccion",
            "municipality_code",
            "as_of",
            "published_at",
            "year",
            "source_table",
            "value",
        ]
    ].rename(columns={"year": "housing_reference_year", "value": "housing_reference_value"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--archived-press", type=Path, required=True)
    parser.add_argument("--gold", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--date-column",
        choices=["fecha_extraccion", "fecha_publicacion"],
        default="fecha_extraccion",
    )
    parser.add_argument(
        "--measure", choices=["eur_per_m2", "eur_per_dwelling"], default="eur_per_m2"
    )
    parser.add_argument("--housing-type", choices=["total", "piso", "unifamiliar"], default="total")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("La versión de salida ya existe.")
    tables = args.catalog / "tables"
    historical = read_archived_edition(
        args.archived_press, pd.read_parquet(tables / "municipalities.parquet")
    )
    current = pd.read_parquet(tables / "housing_indicators.parquet")
    prices = pd.concat([historical, current], ignore_index=True)
    aliases = pd.read_parquet(tables / "gold_municipality_crosswalk.parquet")
    with args.archived_press.open("rb") as document:
        checksum = hashlib.file_digest(document, "sha256").hexdigest()
    report = {
        "date_column": args.date_column,
        "measure": args.measure,
        "housing_type": args.housing_type,
        "catalog_snapshot": args.catalog.name,
        "historical_archive": {
            "url": PRESS_URL,
            "published_at": PRESS_DATE,
            "sha256": checksum,
            "scope": "municipal_extremes_published_in_press_release",
            "indicators_extracted": len(historical),
        },
        "gold": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".housing-asof-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        historical.to_parquet(stage / "housing_2025_press_extract.parquet", index=False)
        for path in args.gold:
            if path.stem in report["gold"]:
                parser.error("Cada Gold debe tener un nombre de archivo distinto.")
            gold = pd.read_csv(
                path,
                dtype="string",
                usecols=[
                    "id_observacion",
                    "municipio",
                    "provincia",
                    "fecha_extraccion",
                    "fecha_publicacion",
                ],
            )
            out = join_asof(
                gold, aliases, prices, args.date_column, args.measure, args.housing_type
            )
            out.to_parquet(stage / f"{path.stem}_housing_asof.parquet", index=False)
            matches = out["published_at"].dt.strftime("%Y-%m-%d").value_counts()
            report["gold"][path.stem] = {
                "rows": len(out),
                "without_reference": int(out["published_at"].isna().sum()),
                "without_municipality_code": int(out["municipality_code"].isna().sum()),
                "by_edition_published_at": {edition: int(n) for edition, n in matches.items()},
                "future_references": int(out["published_at"].gt(out["as_of"]).sum()),
            }
        write_json(stage / "manifest.json", report)
        stage.rename(output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
