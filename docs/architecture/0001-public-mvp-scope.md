# ADR 0001 · Alcance del MVP público

## Estado

Aceptada el 26 de noviembre de 2026.

## Decisión

El MVP funcionará de manera independiente y ofrecerá públicamente un valorador básico y el asistente «Qué es VISSOTIA». Ambos utilizarán React como interfaz y FastAPI como backend.

El valorador público no reutilizará las reglas avanzadas del valorador privado de VISSOTIA. Quedan fuera de su contrato:

- ajustes por reforma;
- indicadores territoriales del INE;
- información de entorno obtenida de Google;
- demanda o días de publicación;
- datos personales;
- precio propuesto como entrada del modelo.

Google Places se limitará a facilitar la dirección y a devolver municipio, provincia, código postal y coordenadas. Estos datos podrán emplearse únicamente cuando formen parte del contrato validado del modelo.

## Consecuencias

- El contrato de entrada rechazará campos avanzados en lugar de ignorarlos silenciosamente.
- El resultado identificará el modelo utilizado, su ámbito y su versión.
- Las reglas comerciales se calcularán después de la predicción y se mostrarán como reglas, no como estimaciones independientes.
- Una integración futura con la aplicación privada se hará mediante contratos y artefactos aprobados.
