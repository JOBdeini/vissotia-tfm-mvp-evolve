# ADR 0002 · Selección geográfica de modelos

## Estado

Rutas municipales implementadas en el MVP. Los umbrales de promoción están pendientes.

## Contexto

La evaluación ha mostrado que el mejor enfoque puede variar entre municipios. Un único modelo nacional no debe utilizarse por defecto cuando no existe evidencia de generalización.

## Decisión

La selección del modelo será una responsabilidad centralizada y declarativa. El backend podrá registrar modelos municipales, provinciales, agrupados o generales, junto con su estado de aprobación y su cobertura validada.

Cuando hay una ruta explícita para el par municipio y provincia en
`models/registry.json`, se comprueba que apunte a un modelo aprobado con
cobertura declarada. Para el resto de consultas se usa este orden:

1. Modelo municipal aprobado.
2. Modelo de un ámbito superior aprobado y validado para el municipio.
3. Baseline territorial basado en zona y superficie, si existen suficientes testigos.
4. Abstención y revisión humana.

No se aplicarán correcciones demográficas o poblacionales posteriores a la predicción del MVP público.

## Promoción futura

Antes de aprobar un modelo para un municipio se evaluarán, como mínimo:

- validación temporal independiente;
- comparación con el baseline;
- MAE, MdAPE y cobertura del intervalo;
- número y representatividad de observaciones;
- estabilidad por periodo y tramo de precio;
- exclusión de republicaciones entre entrenamiento y prueba;
- compatibilidad del contrato de variables.

MLflow se incorporará más adelante para registrar estos experimentos y controlar la promoción. Su existencia no se presupone en esta fase.
