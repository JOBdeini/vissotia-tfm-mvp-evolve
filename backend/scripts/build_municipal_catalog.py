"""Genera una versión local y reproducible del catálogo territorial de VISSOTIA."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

TABLES = {"population": "29005", "housing": "69330"}
DOWNLOAD = "https://www.ine.es/jaxiT3/files/t/es/csv_bdsc/{}.csv"
URBAN_CODES_SOURCE = "https://www.ine.es/metodologia/iu/metodologia_IU.pdf"
URBAN_CODES = {
    "arroyomolinos": "28015",
    "castello de la plana": "12040",
    "cieza": "30019",
    "mieres": "33037",
    "palma de mallorca": "07040",
    "torrent": "46244",
}
PRICE_PATTERN = re.compile(
    r"^Precio medio( por metro cuadrado)? de la vivienda"
    r"(?: tipo (piso|unifamiliar))? \((Euros|Euros/m2)\)$"
)


def key(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    trailing = re.fullmatch(r"(.+?)\s*[,\(] *(el|la|las|los|a|o|as|os|l')\)?", name)
    if trailing:
        name = f"{trailing[2]} {trailing[1]}"
    return " ".join(re.findall(r"[a-z0-9]+", name))


def read_source(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype="string", keep_default_na=False, encoding="utf-8-sig")


def parse_population(raw: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    population = raw.loc[raw["Sexo"].eq("Total"), ["Municipios", "Periodo", "Total"]].copy()
    codes = population["Municipios"].str.extract(r"^(\d{5})\s+(.+)$")
    population[["municipality_code", "municipality"]] = codes
    population = population.dropna(subset=["municipality_code"])
    count = population["Total"].str.replace(".", "", regex=False)
    population = population.loc[count.str.fullmatch(r"\d+")].copy()
    population["population"] = count.loc[population.index].astype("int64")
    population["year"] = population["Periodo"].astype("int64")
    population = population[["municipality_code", "municipality", "year", "population"]]
    if population.duplicated(["municipality_code", "year"]).any():
        raise ValueError("El padrón contiene más de una cifra por municipio y año.")
    municipalities = population.loc[population["year"].eq(year)].copy()
    if municipalities.empty:
        raise ValueError(f"No se encontró el año {year} en el padrón.")
    municipalities["province_code"] = municipalities["municipality_code"].str[:2]
    return municipalities, population


def unique_names(municipalities: pd.DataFrame) -> dict[str, str]:
    names = municipalities.assign(name_key=municipalities["municipality"].map(key))
    unique = names.loc[~names["name_key"].duplicated(keep=False)]
    return dict(zip(unique["name_key"], unique["municipality_code"], strict=True))


def parse_prices(
    raw: pd.DataFrame, municipalities: pd.DataFrame, published: date
) -> tuple[pd.DataFrame, list[str]]:
    prices = raw.loc[raw["Indicadores"].str.fullmatch(PRICE_PATTERN)].copy()
    prices = prices.loc[prices["Municipios"].str.strip().ne("")].copy()
    if prices.empty:
        raise ValueError("No se localizaron los indicadores de compraventa.")
    codes = unique_names(municipalities)
    present = set(municipalities["municipality_code"])
    codes.update({name: code for name, code in URBAN_CODES.items() if code in present})
    prices["municipality_code"] = prices["Municipios"].map(key).map(codes)
    data = prices["Total"].str.strip()
    values = data.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    numeric = pd.to_numeric(values, errors="coerce")
    known_missing = data.isin(["", ".", "..", "...", "-", "–", "…"])
    if (numeric.isna() & ~known_missing).any():
        raise ValueError("El INE devolvió un formato de precio no reconocido.")
    unmapped = sorted(prices.loc[prices["municipality_code"].isna(), "Municipios"].unique())
    prices["value"] = numeric.astype("Float64")
    prices["status"] = prices["value"].notna().map({True: "published", False: "unavailable"})
    parsed = prices["Indicadores"].str.extract(PRICE_PATTERN)
    prices["measure"] = parsed[0].notna().map({True: "eur_per_m2", False: "eur_per_dwelling"})
    prices["housing_type"] = parsed[1].fillna("total")
    prices["year"] = prices["Periodo"].astype("int64")
    prices["source_table"] = TABLES["housing"]
    prices["edition_published_at"] = published.isoformat()
    prices = prices.loc[
        prices["municipality_code"].notna(),
        [
            "municipality_code",
            "year",
            "housing_type",
            "measure",
            "value",
            "status",
            "source_table",
            "edition_published_at",
        ],
    ]
    if prices.duplicated(["municipality_code", "year", "housing_type", "measure"]).any():
        raise ValueError("Hay indicadores de compraventa duplicados para una misma clave.")
    return prices, unmapped


def observed_postal_links(
    gold_paths: list[Path], municipalities: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    columns = ["municipality_code", "postal_code", "capture_date", "observations"]
    alias_columns = ["mun_name_gold", "province_name_gold", "municipality_code"]
    if not gold_paths:
        frame = pd.DataFrame(
            {
                column: pd.Series(dtype="int64" if column == "observations" else "string")
                for column in columns
            }
        )
        aliases = pd.DataFrame({column: pd.Series(dtype="string") for column in alias_columns})
        return frame, aliases, {}
    codes = unique_names(municipalities)
    frames = []
    for path in gold_paths:
        frame = pd.read_csv(
            path,
            dtype="string",
            usecols=[
                "id_observacion",
                "municipio",
                "provincia",
                "codigo_postal",
                "fecha_extraccion",
            ],
        )
        frames.append(frame)
    observed = pd.concat(frames, ignore_index=True).drop_duplicates()
    observed["municipality_code"] = observed["municipio"].fillna("").map(key).map(codes)
    observed["postal_code"] = observed["codigo_postal"].str.strip().str.zfill(5)
    observed["capture_date"] = pd.to_datetime(observed["fecha_extraccion"], errors="raise").dt.date
    mapped = observed["municipality_code"].notna()
    valid_postal = observed["postal_code"].str.fullmatch(r"\d{5}").fillna(False)
    prefix_ok = observed["postal_code"].str[:2].eq(observed["municipality_code"].str[:2])
    eligible = observed.loc[mapped & valid_postal & prefix_ok.fillna(False)]
    links = eligible.groupby(columns[:3])["id_observacion"].nunique().rename("observations")
    aliases = (
        eligible[["municipio", "provincia", "municipality_code"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"municipio": "mun_name_gold", "provincia": "province_name_gold"})
    )
    return (
        links.reset_index(),
        aliases[alias_columns],
        {
            "rows_without_matched_municipality": int((~mapped).sum()),
            "rows_without_valid_postal_code": int((~valid_postal).sum()),
            "rows_with_postal_and_province_prefix_mismatch": int(
                (mapped & valid_postal & ~prefix_ok.fillna(False)).sum()
            ),
        },
    )


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def build(args: argparse.Namespace, work: Path) -> dict:
    raw = work / "raw"
    tables = work / "tables"
    raw.mkdir()
    tables.mkdir()
    sources = {}
    for kind, table in TABLES.items():
        url = DOWNLOAD.format(table)
        path = raw / f"ine_{table}.csv"
        if args.raw_dir:
            shutil.copyfile(args.raw_dir / path.name, path)
        else:
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--retry",
                    "2",
                    "--max-time",
                    "90",
                    "--output",
                    str(path),
                    url,
                ],
                check=True,
            )
        with path.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        sources[kind] = {
            "table": table,
            "url": url,
            "sha256": checksum,
        }
    municipalities, population = parse_population(
        read_source(raw / f"ine_{TABLES['population']}.csv"), args.population_year
    )
    prices, unmapped = parse_prices(
        read_source(raw / f"ine_{TABLES['housing']}.csv"), municipalities, args.housing_published
    )
    links, aliases, postal_quality = observed_postal_links(args.gold, municipalities)
    frames = {
        "municipalities": municipalities,
        "population_history": population,
        "housing_indicators": prices,
        "postal_municipality_observed": links,
        "gold_municipality_crosswalk": aliases,
    }
    for name, frame in frames.items():
        frame.to_parquet(tables / f"{name}.parquet", engine="pyarrow", index=False)

    year = args.housing_year
    available = prices.loc[prices["year"].eq(year) & prices["value"].notna()]
    if available.empty:
        raise ValueError(f"No hay indicadores publicados y cruzados para {year}.")
    housing = {
        code: group.drop(columns=["municipality_code", "status"]).to_dict("records")
        for code, group in available.groupby("municipality_code")
    }
    catalogue = {
        row.municipality_code: {
            "municipality": row.municipality,
            "province_code": row.province_code,
            "population": row.population,
            "housing_indicators": housing.get(row.municipality_code, []),
        }
        for row in municipalities.sort_values("municipality_code").itertuples(index=False)
    }
    manifest = {
        "format_version": 1,
        "snapshot": args.output.name,
        "sources": sources,
        "population_reference_date": f"{args.population_year}-01-01",
        "housing_reference_year": year,
        "housing_edition_published_at": args.housing_published.isoformat(),
        "counts": {name: len(frame) for name, frame in frames.items()},
        "municipalities_with_published_housing_indicators": len(housing),
        "municipalities_with_published_total_eur_per_m2": int(
            available.loc[
                available["measure"].eq("eur_per_m2") & available["housing_type"].eq("total"),
                "municipality_code",
            ].nunique()
        ),
        "housing_alias_source": URBAN_CODES_SOURCE,
        "unmatched_housing_names": unmapped,
        "postal_quality": postal_quality,
        "postal_scope": "observed_in_local_gold_only",
    }
    write_json(work / "manifest.json", manifest)
    write_json(
        work / "municipal_catalog.json",
        {
            "manifest": "manifest.json",
            "municipalities": catalogue,
        },
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Reutiliza una descarga oficial archivada")
    parser.add_argument("--population-year", type=int, default=2025)
    parser.add_argument("--housing-year", type=int, default=2025)
    parser.add_argument("--housing-published", type=date.fromisoformat, default=date(2026, 10, 21))
    parser.add_argument("--gold", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        parser.error("La versión ya existe. Especifica un directorio nuevo.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".catalog-", dir=args.output.parent) as temporary:
        work = Path(temporary) / "snapshot"
        work.mkdir()
        manifest = build(args, work)
        work.rename(args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
