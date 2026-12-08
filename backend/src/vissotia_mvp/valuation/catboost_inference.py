"""Inferencia del Joblib de CatBoost con ajuste geográfico."""

import numpy as np
import pandas as pd


def preparar_piloto(datos, contrato):
    obligatorias = contrato["obligatorias"]
    faltan = sorted(set(obligatorias) - set(datos.columns))
    if faltan or datos.empty:
        raise ValueError(f"Se necesita al menos una fila. Columnas ausentes: {faltan}")
    x = datos.reindex(columns=contrato["columnas"]).copy()
    for campo in contrato["categoricas"]:
        x[campo] = x[campo].astype("string").str.strip().replace("", pd.NA)
    x["codigo_postal"] = x.codigo_postal.str.replace(r"\.0$", "", regex=True)
    for campo in contrato["numericas"]:
        x[campo] = pd.to_numeric(x[campo], errors="raise").astype(float)
    if x[obligatorias].isna().any().any():
        raise ValueError("Hay valores ausentes en campos obligatorios.")
    if np.isinf(x[contrato["numericas"]].to_numpy()).any() or x.superficie_m2.le(0).any():
        raise ValueError("Se necesita superficie positiva y valores numéricos finitos.")
    for campo, minimo, maximo in [("latitud_aprox", -90, 90), ("longitud_aprox", -180, 180)]:
        if not x[campo].dropna().between(minimo, maximo).all():
            raise ValueError(f"Coordenada no válida: {campo}")
    if not x.tipologia.isin(["Plurifamiliar", "Unifamiliar"]).all():
        raise ValueError("El piloto admite Plurifamiliar y Unifamiliar.")
    return x


def predecir_piloto(paquete, datos):
    """Devuelve estimaciones puntuales, nivel geográfico y estado por fila."""
    meta = paquete["manifiesto"]
    if meta["version_contrato"] != 1:
        raise ValueError("Versión de contrato incompatible.")
    x = preparar_piloto(datos, meta["contrato"])
    preparado = x.copy()
    for campo in meta["contrato"]["categoricas"]:
        preparado[campo] = preparado[campo].fillna("__AUSENTE__").astype(object)

    centro_log = paquete["modelo"].predict(preparado)
    referencia = paquete["referencias_geograficas"]
    nivel_aplicado = np.full(len(x), "sin_ajuste", dtype=object)
    delta = np.zeros(len(x))
    for nivel, claves in meta["niveles"].items():
        ajustes = x[claves].join(referencia[nivel], on=claves, validate="many_to_one")["ajuste"]
        nivel_aplicado[ajustes.notna().to_numpy()] = nivel
        delta += ajustes.fillna(0).to_numpy()

    claves_ambito = ["tipologia", "provincia", "municipio"]
    mercado = pd.MultiIndex.from_frame(x[claves_ambito])
    entrenados = pd.MultiIndex.from_tuples(paquete["mercados_entrenados"], names=claves_ambito)
    # Usamos el mismo mínimo de soporte que el ajuste local.
    dentro = mercado.isin(entrenados)
    estimacion = np.maximum(0, np.expm1(centro_log + delta))
    base = np.maximum(0, np.expm1(centro_log))
    if not np.isfinite(estimacion).all() or not np.isfinite(base).all():
        raise ValueError("El modelo devolvió una estimación no finita.")
    return pd.DataFrame({
        "precio_anunciado_estimado_eur": np.where(dentro, estimacion, np.nan),
        "precio_modelo_base_eur": np.where(dentro, base, np.nan),
        "nivel_ajuste": np.where(dentro, nivel_aplicado, "sin_estimacion"),
        "estado": np.where(dentro, "piloto", "mercado_sin_soporte"),
    }, index=datos.index)
