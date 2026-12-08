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
