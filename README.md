# VISSOTIA TFM MVP · Evolve

![VISSOTIA TFM — Evolve](docs/figuras/vissotia-portada.png)

MVP funcional e independiente del TFM de Job Delgado Iniesta para Evolve.

El proyecto reúne dos capacidades públicas:

1. Un valorador inmobiliario básico, orientativo y sin autenticación obligatoria.
2. El asistente «Qué es VISSOTIA», con frontend React y respuestas basadas en un corpus público aprobado.

## Límites del valorador público

El valorador público es deliberadamente distinto del valorador privado de la aplicación real de VISSOTIA.

- No aplica ajustes por reforma.
- No utiliza información territorial del INE.
- No utiliza información de entorno obtenida de Google.
- Google Places podrá facilitar la introducción y normalización de la dirección, pero no enriquecerá la predicción con datos adicionales.
- No utiliza datos personales ni el precio propuesto como variables del modelo.
- Mantiene separados la predicción, el intervalo de incertidumbre, las reglas comerciales y la revisión humana.
- Mantiene la cobertura pública aprobada de Córdoba, Madrid y Sevilla. La demo muestra una sola estimación por consulta.

## Arquitectura inicial

```text
frontend/  React + TypeScript + Vite
backend/   FastAPI y dominio Python
docs/      Decisiones, documentación técnica y figuras del TFM
notebooks/ Evaluación y entrenamiento reproducibles
models/    Registro de modelos y artefactos locales
data/      Capturas y datos derivados, excluidos de Git
artifacts/ Catálogo municipal e informes locales, excluidos de Git
```

El repositorio académico, el asistente original y la aplicación real de VISSOTIA se mantienen separados y se tratan como fuentes de referencia.

## Estado de la demo

En [evolve.vissotia.es](https://evolve.vissotia.es) el valorador usa
**CatBoost con ajuste geográfico como modelo principal**. La decisión se
documenta en la [evaluación con la captura del 5 de diciembre](#evaluación-con-la-captura-del-5-de-diciembre-de-2026).
La demo devuelve una estimación puntual del precio anunciado e indica que
todavía no hay una horquilla validada para esa estimación. En «Cómo se calcula esta estimación» muestra el nombre y la
versión del modelo que atendió la consulta. La comparación entre modelos
se realiza con una [herramienta interna](docs/experimentos/ajuste-local-valoracion.md#comparación-interna).

XGBoost se mantiene como respaldo para las consultas que CatBoost no pueda
atender dentro del ámbito aprobado. Sus resultados conservan su propio
intervalo y los escenarios comerciales. La demo de Evolve tiene su propio
despliegue, separado de VISSOTIA V1 y V2.

## Resultados del TFM

### Evaluación con la captura del 5 de diciembre de 2026

La comparación se hizo sobre **1.557 anuncios de vivienda** de esa captura,
comunes a los tres métodos. Se entrenó con la captura del **16 de noviembre**
y se usaron grupos separados de la del **27 de noviembre** para seleccionar
parámetros y calibrar las horquillas. La captura del 5 de diciembre ya se
había consultado en el TFM. Por eso estas cifras corresponden a una
evaluación retrospectiva.

| Método | MAE | Cobertura observada | Anchura media |
| --- | ---: | ---: | ---: |
| XGBoost | 152.348 € | 86,51 % | 462.560 € |
| CatBoost de referencia | 155.194 € | 84,14 % | 439.462 € |
| Testigos históricos | 164.395 € | 87,28 % | 641.966 € |

El MAE es el error absoluto medio en euros. La cobertura indica qué
proporción de precios anunciados quedó dentro de la horquilla.

![Sesgo medio y cobertura por tramo de precio. Los tres métodos sobreestiman el tramo más barato, subestiman el más caro y pierden cobertura en ambos extremos.](docs/figuras/valoracion/01-sesgo-y-cobertura-por-tramo.png)

**Figura 1.** Los tres métodos superaron el 90 % de cobertura en los
tramos entre 150.000 y 600.000 €, con resultados inferiores en ambos
extremos. El sesgo negativo indica subestimación.

![Cobertura observada frente a anchura media. Los testigos tienen la mayor cobertura y la horquilla más ancha. Los tres métodos quedan por debajo del objetivo del 90 %.](docs/figuras/valoracion/02-cobertura-frente-a-anchura.png)

**Figura 2.** Los testigos ganaron 0,77 puntos porcentuales de cobertura
frente a XGBoost, con una horquilla media unos 179.400 € más ancha.

### Decisión de despliegue y papel de los testigos

Las dos figuras muestran la comparación inicial. El CatBoost de referencia
empezó con un MAE de **155.194 €**. En el ensayo posterior, con ajuste
geográfico y sobre los mismos 1.557 anuncios del **5 de diciembre**, su MAE
bajó a **151.786 €**, frente a los **152.348 €** de XGBoost. Se activó el
CatBoost ajustado como modelo principal de Evolve para estimaciones
puntuales. La horquilla experimental quedó fuera de la demo por su anchura
y su cobertura inferior al objetivo. XGBoost quedó como respaldo.

Los **testigos históricos** de la tabla son un método de referencia separado.
Estiman el precio aplicando a la superficie la **mediana histórica del
precio anunciado por m²** de los comparables disponibles. CatBoost aplica
una corrección aprendida de los **errores de predicción** en grupos
geográficos, con menor peso cuando hay pocos comparables. La inferencia
publicada usa esa corrección y las características del inmueble. El
precio por m² calculado por el método de testigos queda fuera de las
variables de entrada del CatBoost publicado.

El Joblib de Evolve se reentrenó después con **34.170 viviendas del Gold
residencial**. Las cifras anteriores corresponden al ensayo retrospectivo.
El rendimiento fuera de muestra del artefacto reentrenado queda por medir.

El [notebook de ajuste local](notebooks/valoracion/VISSOTIA_ajuste_local_piloto_V2.ipynb)
reproduce el ensayo y el reentrenamiento. La [guía del experimento](docs/experimentos/ajuste-local-valoracion.md)
documenta el contrato, la comparación y el registro en MLflow local.
Los CSV, los Joblib y los informes generados se conservan fuera de Git.

## Ejecución local

El entorno local utiliza Python 3.14 porque es la versión con la que se generó el primer artefacto académico.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e backend
npm --prefix frontend ci
```

El artefacto aprobado debe existir en:

```text
models/artifacts/modelo_valoracion_inicial_xgboost.joblib
```

Backend:

```bash
.venv/bin/uvicorn vissotia_mvp.main:app --app-dir backend/src --reload
```

Frontend, en otra terminal:

```bash
npm --prefix frontend run dev
```

Direcciones de desarrollo:

- Frontend: `http://localhost:5173`
- API: `http://localhost:8000`
- OpenAPI: `http://localhost:8000/docs`

También puede utilizarse:

```bash
docker compose up --build
```

### Despliegue de Evolve

El servicio de Dokploy usa la rama `deploy/evolve` y
[`docker-compose.evolve.yml`](docker-compose.evolve.yml). El Joblib de
CatBoost se instala en el directorio de modelos del servidor, que el
backend monta en modo de solo lectura y verifica por SHA-256 antes de la
carga. La [guía de activación](docs/experimentos/ajuste-local-valoracion.md#activación-en-evolve)
explica cómo comprobar el archivo y cómo volver a XGBoost con
`EVOLVE_CATBOOST_ENABLED=false`.

## Pipeline local de datos y evaluación

El **pipeline de capturas del valorador** se ejecuta desde la raíz con
`vissotia_mvp.valuation_data.pipeline`. Está alojado en
[`backend/src/vissotia_mvp/valuation_data/`](backend/src/vissotia_mvp/valuation_data)
y adapta las reglas de la Entrega 02 del TFM. `pipeline.py` lee, verifica y exporta
una captura. `preparation.py` limpia los anuncios y genera las claves técnicas.
`contract.py` define y valida la tabla Gold. El procesamiento y las evaluaciones
se ejecutan fuera de FastAPI.

```mermaid
flowchart TD
    B["Bronze · archivos originales y huellas SHA-256"]
    S["Silver · normalización, deduplicación y controles de calidad"]
    G["Gold · 30 columnas validadas para evaluación"]
    Q["Informe local · entradas, descartes y huellas de salida"]
    H["Gold de abril y del 16 de noviembre"]
    P["Catálogo de población municipal"]
    T["Prueba temporal · ajuste histórico, prueba en anuncios nuevos"]
    M["Prueba geográfica · un municipio entero reservado"]
    R["Revisión humana y registro de rutas aprobadas"]
    I["FastAPI · selección del modelo por municipio y provincia"]

    B --> S --> G
    G --> Q
    G --> T
    H --> T
    G --> M
    P --> M
    T --> R
    M --> R
    R --> I
```

### Procesar una captura

Deja los CSV bajo `data/bronze/<fuente>/<fecha>/`. Las carpetas históricas usan
`datavenues`; la captura del 27 de noviembre usa `fotocasa`.

```bash
.venv/bin/python -m pip install -r backend/scripts/requirements-data.txt
.venv/bin/python -m vissotia_mvp.valuation_data.pipeline \
  --source fotocasa --capture 2026-11-27
```

- **Bronze** conserva los originales y permite comprobar su integridad con el manifiesto del informe.
- **Silver** normaliza fechas, tipos y campos binarios. Conserva los desconocidos
  como nulos. Deduplica por referencia o URL exacta en el mismo municipio y retiene
  el primer registro según el orden de fichero y fila. Aplica las reglas de
  calidad para venta residencial y elimina los campos de contacto y el texto libre.
- **Gold** valida el contrato y exporta el CSV compatible con los scripts del
  valorador. `quality_report.json` reúne recuentos, descartes y SHA-256 de entradas y salidas.
  Su sección `eda` contiene percentiles de precios y superficie, nulos, perfiles
  de los binarios y recuentos por municipio y tipología.

Para el 27 de noviembre se procesaron **18.042 filas** de 18 CSV.
Se quitaron **2.043 repeticiones** y se exportaron **15.999 filas** en cada capa
derivada, con **18 municipios** en Gold. Los destinos son
`data/silver/fotocasa/2026-11-27/vissotia_valoracion_silver.parquet` y
`data/gold/fotocasa/2026-11-27/vissotia_valoracion_gold.csv`.
Las capturas de referencia conservan sus Gold históricos.

### Validar modelos por municipio

La prueba temporal restringe la evaluación a anuncios publicados después de la
última captura de referencia y excluye identificadores ya observados.
Los anuncios republicados con identificadores distintos pueden escapar a ese
control. La similitud de características por sí sola no identifica una vivienda.

```bash
mkdir -p artifacts/valuation/2026-11-27
april_gold=data/gold/datavenues/2026-04-06/vissotia_valoracion_gold.csv
november_gold=data/gold/datavenues/2026-11-16/vissotia_valoracion_gold_2026-11-16.csv
test_gold=data/gold/fotocasa/2026-11-27/vissotia_valoracion_gold.csv
reports=artifacts/valuation/2026-11-27

.venv/bin/python backend/scripts/evaluate_municipal_models.py \
  --reference "$april_gold" --reference "$november_gold" \
  --evaluation "$test_gold" > "$reports/temporal.json"

.venv/bin/python backend/scripts/validate_basic_valuation_candidate.py \
  --candidate models/artifacts/basic-valuation-experimental-v1.joblib \
  --sha256 6d670a362a36a783db3339afa74d262b28efae8720e8318333ab5a3018b2dd1d \
  --reference "$april_gold" --reference "$november_gold" \
  --evaluation "$test_gold" > "$reports/frozen.json"
```

El primer comando ajusta Ridge, XGBoost y la referencia municipal de €/m² con los
Gold históricos, y reserva las publicaciones históricas más recientes para
calibrar. El segundo evalúa el candidato congelado de abril. Ambos comparan
contra el XGBoost activo cuando su cobertura lo permite. Los modelos básicos
usan municipio, tipología y superficie. Se exige un mínimo de 10 testigos para
la referencia municipal y de 30 anuncios temporales para publicar un ganador
experimental por MAE. Los informes también incluyen el error porcentual mediano,
la cobertura y la amplitud del intervalo.

Para medir cuánto aportan los campos públicos opcionales en las mismas
viviendas, consulta [la comparación por perfil](models/README.md#comparar-los-datos-opcionales-del-formulario).

El [ensayo con Optuna](models/README.md#optimización-de-xgboost-con-optuna)
compara tres perfiles de XGBoost en las 15.999 filas del 27 de noviembre. Se
informan por separado referencias repetidas, anuncios nuevos y municipios sin
histórico.

### Comprobar si se puede extrapolar a otro municipio

Genera primero el catálogo según [la documentación de modelos](models/README.md)
si no dispones de una versión local. Para replicar el ensayo usa el mismo
catálogo versionado, cuya referencia de población es el 1 de enero de 2025.

```bash
.venv/bin/python backend/scripts/evaluate_population_generalization.py \
  --gold "$test_gold" \
  --catalog artifacts/municipal_catalog/2026-11-27-v2/municipal_catalog.json \
  > "$reports/geographic.json"
```

Por cada municipio reservado, se ajustan los modelos con los demás municipios.
Se comparan el €/m² general, por tramo, y del municipio más próximo en población
en escala logarítmica, más Ridge con y sin población. Los intervalos se calibran
reservando también municipios dentro del conjunto de ajuste. La media de errores
da el mismo peso a cada municipio. Este ensayo geográfico usa una sola captura
y mide transferencia entre municipios en ese periodo.

En esta ejecución, el MAE medio por municipio fue **138.652 €** para el €/m²
general, **138.721 €** para Ridge básico y **170.394 €** para el representante
más cercano por población. La geografía explica diferencias que el tamaño
municipal por sí solo no captura. El resultado mantiene el uso de población
dentro de la evaluación local.

### Elegir el modelo al valorar

[`models/registry.json`](models/registry.json) define la cobertura pública
y el modelo de referencia. Sus
`municipal_routes` vinculan municipio y provincia con un `model_id` aprobado y
con cobertura declarada. El selector lee esas rutas antes de intentar
CatBoost en Evolve. Sin ruta explícita, aplica la prioridad por ámbito
del registro. Si el municipio queda fuera de cobertura, el servicio devuelve
un error de cobertura. `evaluation_reference_model_id` fija la referencia
de los experimentos aunque se aprueben varios modelos.

Los informes de `artifacts/valuation/` permiten comparar candidatos por
municipio. La publicación de una horquilla requiere comprobar tanto su
cobertura como su anchura. El piloto CatBoost se publica como estimación puntual.

## Perfiles del formulario

El perfil básico pide municipio, superficie y tipología. El formulario
completa la provincia a partir del municipio. El perfil detallado pide
también código postal, dormitorios, baños y una respuesta sobre el ascensor.
Se admite «No informado» para el ascensor. Los asteriscos indican los campos
obligatorios del perfil seleccionado. La API valida la solicitud usando
`profile=basic` o `profile=detailed`, con el básico por defecto.

## Piloto académico de Optuna

La instalación local por defecto carga el XGBoost aprobado por el registro
general. El piloto académico previo de Optuna se activa al arrancar FastAPI con
`VALUATION_PILOT_ENABLED=true`. Usa [`models/pilot.json`](models/pilot.json)
para verificar el artefacto y aplicar el cuantil de cada municipio.

Para activar el piloto hacen falta los dos artefactos autorizados que se
describen en [la guía de modelos](models/README.md#artefactos-para-la-entrega).
Desde la raíz del MVP:

```bash
VALUATION_PILOT_ENABLED=true .venv/bin/python -m uvicorn \
  vissotia_mvp.main:app --app-dir backend/src --reload
```

El piloto responde en Madrid, Sevilla y Córdoba si la consulta incluye código
postal, dormitorios, baños y las ocho características que figuran en el
archivo de configuración. La condición de ático puede quedar sin informar.
Para consultas con menos datos o si falla la carga del artefacto del piloto,
se usa el modelo aprobado. El resultado identifica el modelo que respondió.

Para volver al modo habitual, reinicia el backend con
`VALUATION_PILOT_ENABLED=false`. Este piloto de Optuna queda desactivado
en el Compose de Evolve, que utiliza el interruptor separado de CatBoost.

## Endpoints iniciales

- `GET /health`
- `GET /api/v1/valuations/models`
- `POST /api/v1/valuations`
- `POST /api/v1/assistant/messages`

## Asistente Qué es VISSOTIA

El chat de React muestra las respuestas con sus fuentes. Debajo de la última respuesta, **¿Quieres saber…?** ofrece hasta tres preguntas relacionadas. Al pulsar una, se envía en la misma conversación con el perfil seleccionado.

- **Modo `corpus` (predeterminado).** Busca en los documentos públicos aprobados, devuelve extractos con su fuente y propone preguntas predefinidas para los temas que tienen seguimiento preparado.
- **Modo `gemini`.** Genera la respuesta y las preguntas de seguimiento a partir de los fragmentos públicos recuperados del índice Chroma.

El historial visible vive en la pestaña. FastAPI recibe la pregunta actual y, cuando existe, la anterior como contexto breve. El endpoint `POST /api/v1/assistant/messages` devuelve `answer`, `sources`, `mode` y `follow_up_questions`. Si no hay sugerencias aplicables, `follow_up_questions` es una lista vacía y el chat omite la sección.

### Demo local con Gemini

Crea el archivo `.env` en la raíz a partir de `.env.example` y configura allí
`GEMINI_API_KEY` con tu clave. Usa estos valores para la demo:

```dotenv
ASSISTANT_MODE=gemini
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
GEMINI_EMBEDDING_DIMENSIONS=768
CHROMA_DIRECTORY=data/chroma/2026-11-29-fotocasa
```

`CHROMA_DIRECTORY` se resuelve desde `backend/`. Si la carpeta del índice aún
no existe, créalo desde la raíz del repositorio:

```bash
.venv/bin/python -m vissotia_mvp.assistant.build_index
```

La versión de la demo contiene 131 fragmentos, incluidos ocho de la candidatura
Fotocasa Pro 2026. Si cambia el corpus, el modelo de embeddings o la dimensión,
elige una ruta nueva y vacía en `CHROMA_DIRECTORY` y ejecuta de nuevo el
generador. El modelo de embeddings y la dimensión deben coincidir al crear y
consultar el índice. Tanto el índice local como `.env` quedan fuera de Git.
Gemini recibe los fragmentos públicos al crear el índice y la consulta con el
contexto recuperado al generar una respuesta.

Detén el backend anterior y, desde la raíz, arranca FastAPI leyendo el `.env`:

```bash
.venv/bin/python -m uvicorn vissotia_mvp.main:app --app-dir backend/src --reload
```

En otra terminal puedes comprobar que la API responde con `"mode": "gemini"` y revisar
`follow_up_questions`. En el chat, haz la misma pregunta y pulsa una sugerencia para
comprobar que se envía en la conversación:

```bash
curl -fsS http://127.0.0.1:8000/api/v1/assistant/messages \
  -H 'Content-Type: application/json' \
  -d '{"question":"¿Qué es un Proyecto Vivo en VISSOTIA?","profile":"owner"}'
```

### Volver al modo corpus

Detén el backend con Ctrl+C y arranca FastAPI con la variable de entorno
`ASSISTANT_MODE=corpus`. Ese valor tiene prioridad sobre el del `.env` para
este proceso.

```bash
ASSISTANT_MODE=corpus .venv/bin/python -m uvicorn \
  vissotia_mvp.main:app --app-dir backend/src --reload
```

El modo `corpus` devuelve extractos de la documentación local y permite usar la
demo sin configurar una clave ni crear un índice. La ruta de valoración es
independiente del modo que se elija para el asistente.

Se adaptaron el corpus y los módulos RAG del asistente académico original, revisión `2ebd3a1`.
