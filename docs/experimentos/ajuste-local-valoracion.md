# Ajuste geográfico de la valoración

Experimento local del TFM para estimar el precio anunciado de viviendas.
El candidato combina CatBoost con una corrección geográfica por tipología,
provincia, municipio, distrito y barrio. Las correcciones se estiman con
errores fuera de pliegue y se reducen cuando hay pocos comparables.

## Reproducir

Abre el [notebook de ajuste local](../../notebooks/valoracion/VISSOTIA_ajuste_local_piloto_V2.ipynb).
Usa los dos CSV auditados y el JSON de la evaluación inicial de Colab.
El notebook indica sus nombres y verifica las huellas SHA-256 de las
fuentes. Los datos se proporcionan por separado.

La corrección geográfica se ajusta con la captura del 16 de noviembre.
La del 27 de noviembre se separa por grupos de anuncios en selección y
calibración. La captura del 5 de diciembre, ya consultada en experimentos
previos del TFM, aporta 1.557 anuncios a la evaluación retrospectiva.

| Variante | MAE | Cobertura | Anchura media |
|---|---:|---:|---:|
| CatBoost de referencia | 155.194 € | 84,14 % | 439.462 € |
| CatBoost con ajuste local | 151.786 € | 84,59 % | 445.890 € |

El segundo resultado usa la horquilla simétrica del experimento. La
cobertura quedó por debajo del objetivo nominal del 90 % y la anchura
sigue siendo elevada. El piloto exportado genera estimaciones puntuales.

## Artefactos locales

| Archivo | Ruta desde la raíz |
|---|---|
| Joblib piloto | `models/artifacts/vissotia_catboost_ajuste_local_piloto_v2.joblib` |
| Manifiesto y resultados agregados | `artifacts/valuation/ajuste-local/` |
| Base SQLite, identificadores y artefactos de MLflow | `artifacts/valuation/ajuste-local/tracking/` |

El Joblib se reentrena con las 34.170 viviendas residenciales del Gold.
El manifiesto indica las versiones de dependencias, el esquema de entrada
y la huella del binario. MLflow guarda dos ejecuciones: la evaluación con
métricas y el reentrenamiento con el artefacto. El rendimiento fuera de
muestra del Joblib queda pendiente de las pruebas de integración.

El [módulo de inferencia](../../backend/scripts/valoracion_experimental/inferencia.py)
recibe un DataFrame con `tipologia`, `provincia`, `municipio` y
`superficie_m2`, además de los campos opcionales del manifiesto. Devuelve
la estimación base, la ajustada, el nivel geográfico y el estado. En un
municipio y tipología sin soporte devuelve `mercado_sin_soporte` y deja
el precio ausente.

El candidato se prueba en un entorno con las versiones declaradas en el
manifiesto, incluida CatBoost. Para una integración posterior habrá que
adaptar el contrato de inferencia y decidir cómo tratar la respuesta
pública, que exige una horquilla. El registro de modelos de la aplicación
se gestiona por separado.

## Comparación interna

Ejecuta el comparador desde la raíz del repositorio. Usa el extra de
CatBoost y los Joblib locales descritos arriba y en la guía de modelos.
Los casos de demostración son ficticios.

```bash
.venv/bin/python -m pip install -e 'backend[valoracion-experimental]'
PYTHONPATH=backend/src .venv/bin/python \
  backend/scripts/valoracion_experimental/comparar.py \
  backend/scripts/valoracion_experimental/casos_demo.json
```

El comparador valida cada entrada con el mismo contrato que el formulario.
El modelo aprobado se invoca a través del servicio del backend. El
candidato se carga después de verificar la huella del Joblib y conserva
los campos opcionales sin informar. Para otros artefactos de confianza,
indica sus rutas con `--joblib` y `--manifiesto`.

El informe muestra la estimación y el intervalo del modelo aprobado,
la estimación puntual del piloto, su nivel de ajuste y la diferencia
entre ambos cuando hay dos estimaciones. Los casos sin soporte quedan
identificados. La diferencia entre estimaciones no mide exactitud: los
casos ficticios no tienen precio observado.

El comando escribe el resultado en la salida estándar sin reproducir
la dirección, la puerta ni el precio propuesto de la entrada. El
comparador interno se ejecuta por separado del servicio público.

## Activación en Evolve

El Compose de Evolve instala CatBoost y conserva el ámbito público
aprobado. Coloca el Joblib de confianza en `artifacts/` dentro del
directorio del servidor que indica `EVOLVE_MODEL_DIR`. El backend
verifica la huella registrada antes de deserializarlo. Define
`EVOLVE_CATBOOST_ENABLED=true` en Dokploy para usarlo y revisa una
valoración de Córdoba y otra de Madrid tras desplegar.

Antes de activar el candidato, verifica la copia desde la terminal del
contenedor backend. El comando comprueba el archivo sin cargarlo.

```sh
sha256sum /app-models/artifacts/vissotia_catboost_ajuste_local_piloto_v2.joblib
```

La huella debe coincidir con la del manifiesto del modelo. El montaje
del backend es de solo lectura y la copia se realiza desde el servidor.

Con CatBoost activo, la web muestra una referencia de precio anunciado.
En «Cómo se calcula esta estimación» figura el nombre y la versión del
modelo que atendió esa valoración.
La API devuelve los límites en `null` y la comparación entre modelos
se conserva como herramienta interna. Ante un error de carga o una
entrada sin soporte de CatBoost, el servicio usa el valorador aprobado
cuando su ámbito lo permite. Para volver al comportamiento anterior,
establece `EVOLVE_CATBOOST_ENABLED=false` y redepliega el servicio.
