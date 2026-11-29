# Modelos locales

`registry.json` contiene metadatos, cobertura, hash e intervalo de los modelos aprobados para el MVP.

Los binarios se guardan en `models/artifacts/`, ruta ignorada por Git. Para el primer modelo:

```text
models/artifacts/modelo_valoracion_inicial_xgboost.joblib
```

El backend verifica el SHA-256 antes de cargar el artefacto. No deben añadirse a Git datasets, predicciones por observación, residuos individuales ni modelos sin revisar sus restricciones de publicación.

Las versiones de joblib, NumPy, pandas, scikit-learn y XGBoost están fijadas en `backend/pyproject.toml` porque los artefactos serializados no deben cargarse con un runtime diferente del empleado durante el entrenamiento.

## Artefactos para la entrega

La demo usa el artefacto base en `models/artifacts/`. El piloto académico
necesita además el bundle Optuna. Obtén ambos binarios por un canal autorizado
y comprueba el SHA-256 antes de iniciar la API.

| Archivo local | SHA-256 |
|---|---|
| `modelo_valoracion_inicial_xgboost.joblib` | `70f2ec2efd0c30a91a967c6ad70b2f290bc8fede405c465c2c66c18f687ab0bc` |
| `optuna-xgboost-experimental-v1.joblib` | `de6865ef76d0c391a10be4fa5808630c12938cad874e680a76403f329b76b467` |

```bash
shasum -a 256 models/artifacts/*.joblib
```

El candidato del piloto se entrenó con abril y el 16 de noviembre. El ensayo
con campos ausentes se reproducirá sobre la captura del 27 con:

```bash
.venv/bin/python backend/scripts/evaluate_pilot_missing_fields.py \
  --reference data/gold/datavenues/2026-04-06/vissotia_valoracion_gold.csv \
  --reference data/gold/datavenues/2026-11-16/vissotia_valoracion_gold_2026-11-16.csv \
  --evaluation data/gold/fotocasa/2026-11-27/vissotia_valoracion_gold.csv
```

## Candidatos para consultas con datos básicos

Desde la raíz se puede reproducir el experimento con el Gold inicial y el Gold de la captura posterior.

```bash
.venv/bin/python backend/scripts/train_basic_valuation_candidates.py \
  --reference "/ruta/local/al/gold-inicial.csv" \
  --evaluation "/ruta/local/al/gold-posterior.csv"
```

El script separa cronológicamente ajuste, selección y calibración en la primera
captura. En la segunda evalúa publicaciones posteriores y excluye coincidencias
exactas de identificador. Imprime métricas agregadas por municipio para la mediana
municipal por metro cuadrado, Ridge, XGBoost y el modelo activo con entradas básicas.

La opción `--candidate models/artifacts/nombre-nuevo.joblib` guarda los modelos y
el informe agregado en un bundle experimental local. Usa un nombre nuevo en cada
ejecución. El valorador carga el artefacto que figura en el registro aprobado.

## Validación temporal del candidato congelado

El bundle experimental `basic-valuation-experimental-v1.joblib` se generó con SHA-256
`6d670a362a36a783db3339afa74d262b28efae8720e8318333ab5a3018b2dd1d`.
Desde la raíz, indica los Gold de abril, del 16 de noviembre y de la captura nueva.

```bash
.venv/bin/python backend/scripts/validate_basic_valuation_candidate.py \
  --candidate models/artifacts/basic-valuation-experimental-v1.joblib \
  --sha256 6d670a362a36a783db3339afa74d262b28efae8720e8318333ab5a3018b2dd1d \
  --reference "/ruta/local/al/gold-de-abril.csv" \
  --reference "/ruta/local/al/gold-del-16-de-noviembre.csv" \
  --evaluation "/ruta/local/al/gold-de-la-captura-nueva.csv"
```

La comparación conserva los modelos y cuantiles originales. Filtra por fecha de
publicación y elimina coincidencias exactas con las capturas de referencia.
Informa por municipio del error, la cobertura y la amplitud mediana del intervalo.
La salida consiste en métricas agregadas para revisar antes de decidir una promoción.

## Comparar los datos opcionales del formulario

`evaluate_public_input_profiles.py` compara XGBoost con municipio, tipología y
superficie frente a tres perfiles. Los perfiles añaden dormitorios y baños,
código postal introducido en el formulario, o los tres campos. En cada perfil,
ambos modelos usan los mismos anuncios para ajuste, calibración y prueba. La
comparación incluye el error medio, el sesgo firmado y la cobertura del intervalo
por municipio. Un sesgo negativo indica que, en promedio, la estimación queda
por debajo del precio anunciado.

```bash
.venv/bin/python backend/scripts/evaluate_public_input_profiles.py \
  --reference data/gold/datavenues/2026-04-06/vissotia_valoracion_gold.csv \
  --reference data/gold/datavenues/2026-11-16/vissotia_valoracion_gold_2026-11-16.csv \
  --evaluation data/gold/fotocasa/2026-11-27/vissotia_valoracion_gold.csv \
  > artifacts/valuation/2026-11-27/input_profiles.json
```

Añade `--candidate models/artifacts/NOMBRE-NUEVO.joblib` para congelar los
modelos, sus columnas y cuantiles calibrados en un artefacto local. El ensayo
reutiliza la prueba del 27 de noviembre y es exploratorio. Una captura posterior
independiente permite comprobar si la mejora y la cobertura se mantienen.
El registro operativo sigue apuntando a la versión aprobada.

## Optimización de XGBoost con Optuna

El ejecutable [`backend/scripts/optimize_xgboost.py`](../backend/scripts/optimize_xgboost.py)
busca hiperparámetros para tres perfiles. El básico usa municipio, tipología y
superficie. Los siguientes añaden dormitorios, baños, código postal y, en el
último perfil, características binarias del inmueble. Los valores desconocidos
se conservan como ausentes. El estudio no necesita INE, Google ni ajustes por
reforma para estos perfiles.

```bash
.venv/bin/python -m pip install -r backend/scripts/requirements-tuning.txt
mkdir -p artifacts/valuation/2026-11-27
.venv/bin/python backend/scripts/optimize_xgboost.py \
  --reference data/gold/datavenues/2026-04-06/vissotia_valoracion_gold.csv \
  --reference data/gold/datavenues/2026-11-16/vissotia_valoracion_gold_2026-11-16.csv \
  --evaluation data/gold/fotocasa/2026-11-27/vissotia_valoracion_gold.csv \
  --trials 15 \
  > artifacts/valuation/2026-11-27/optuna_xgboost.json
```

La búsqueda minimiza el MAE con el mismo peso para cada municipio dentro de
tres ventanas ordenadas por fecha de publicación. Agrupa las observaciones del
mismo identificador al separar ajuste, validación y calibración. Las fechas de
publicación permiten ordenar los anuncios, pero el precio se observa el día de
la captura. La validación histórica es retrospectiva.

La evaluación del 27 de noviembre incluye las **15.999 filas**. El informe
separa los identificadores repetidos y nuevos, y distingue entre municipios
con y sin histórico. La misma captura ya se utilizó en ensayos previos. Los
resultados describen el rendimiento observado y los modelos siguen en estado
experimental. El perfil básico y los perfiles con datos adicionales se
evalúan con sus propias entradas, según su disponibilidad.

El argumento opcional `--candidate models/artifacts/NOMBRE-NUEVO.joblib` congela
los predictores optimizados, sus columnas y el informe. El fichero debe ser
nuevo. Estos artefactos y los resultados permanecen excluidos de Git.

## Experimento offline de generalización territorial

```bash
.venv/bin/python backend/scripts/evaluate_population_generalization.py \
  --gold "/ruta/local/al/gold-de-una-captura.csv"
```

El evaluador reserva un municipio completo en cada ronda y compara referencias
globales y por población con dos Ridge de la misma estructura, uno con población
y otro con superficie y tipología. Usa la misma captura para esta comparación
territorial. La validación temporal del candidato congelado utiliza otra captura.
El informe indica dónde la población queda fuera del rango de ajuste y dónde se
recurre a la referencia global por falta de municipios comparables.

La tabla demográfica de referencia contiene los ocho municipios del piloto.
Para ampliar el experimento, usa `--population` con un JSON del mismo formato.
El cruce usa municipio y provincia, y conserva el código municipal en el informe.
Este fichero se utiliza exclusivamente fuera del servicio de valoración.

## Catálogo municipal y tablas para análisis

Instala la dependencia de exportación y ejecuta desde la raíz:

```bash
.venv/bin/python -m pip install -r backend/scripts/requirements-data.txt
.venv/bin/python backend/scripts/build_municipal_catalog.py \
  --output "artifacts/municipal_catalog/NUEVA-VERSION" \
  --gold "/ruta/local/al/gold-de-abril.csv" \
  --gold "/ruta/local/al/gold-de-noviembre.csv"
```

Cada versión conserva los CSV oficiales en `raw/`, su procedencia y hash en
`manifest.json`, un JSON indexado por código INE y tablas Parquet separadas.
El comando exige un destino nuevo. Con `--raw-dir` se puede reproducir una
versión desde una descarga archivada. Cuando cambie la edición del INE,
indica los periodos y la fecha de publicación con `--population-year`,
`--housing-year` y `--housing-published`.

| Tabla | Clave |
| --- | --- |
| `municipalities` | `municipality_code` |
| `population_history` | Código INE y año |
| `housing_indicators` | Código INE, año, tipología y medida |
| `postal_municipality_observed` | Código INE, código postal y fecha de captura |
| `gold_municipality_crosswalk` | Nombre de municipio y provincia tal como aparecen en el Gold |

Para enriquecer los Gold utilizados en la generación, enlaza primero sus columnas
`municipio` y `provincia` con la tabla de correspondencias. Une después por
`municipality_code`. Conserva los códigos como texto. Antes de incorporar cifras
de vivienda, selecciona un año, una tipología y una medida para evitar que el cruce
duplique anuncios. Para una evaluación histórica, selecciona además una edición
publicada antes de la fecha de evaluación.

El mapa postal contiene pares observados en los Gold, con un recuento por captura.
No es una delimitación postal nacional ni determina por sí solo el municipio de una dirección.
El catálogo se genera localmente fuera del servicio público y las descargas y
tablas derivadas se mantienen en `artifacts/`, fuera de Git.

## Cruce histórico de precios de compraventa

Desde la raíz, usa una versión del catálogo y la nota de prensa archivada.

```bash
.venv/bin/python backend/scripts/join_housing_asof.py \
  --catalog "artifacts/municipal_catalog/2026-11-27-v2" \
  --archived-press "artifacts/municipal_catalog/ine-edition-2025/raw/UA2025.htm" \
  --gold "/ruta/local/al/gold.csv" \
  --output "artifacts/municipal_catalog/asof-NUEVA-VERSION"
```

Por defecto simula una valoración en la fecha de extracción y usa el precio
medio de compraventa por m² para el total de viviendas. Con
`--date-column fecha_publicacion` se simula la consulta el día de publicación
del anuncio. La nota de octubre de 2025 solo aporta los municipios de sus
tablas de extremos. El cruce deja el valor vacío cuando no existe una cifra
elegible. La tabla de 2026 se guarda con la fecha de su edición, incluso para
filas referidas a años anteriores.

La salida Parquet conserva una fila por anuncio y se une al Gold por
`id_observacion` y `fecha_extraccion`. El manifiesto registra la cobertura
por edición y verifica que no se hayan incorporado publicaciones futuras.
