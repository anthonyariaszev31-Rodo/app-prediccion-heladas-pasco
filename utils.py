from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MODEL_PATH = Path("models/modelo_heladas_light.json")
TARGET_SOURCE_COLUMN = "Temperatura mínima"
SENTINEL_VALUES = [-999, -999.9]
DEFAULT_THRESHOLD = 0.50
MODEL_VERSION_FALLBACK = "v1.0-fast"

PREDICTOR_COLUMNS = [
    "Year",
    "month",
    "day",
    "Irradiancia solar total",
    "Irradiancia solar",
    "Radiación PAR total",
    "Índice UV",
    "Temperatura media",
    "Temperatura máxima",
    "Temperatura superficial terrestre",
    "Punto de rocío",
    "Humedad específica",
    "Humedad relativa",
    "Precipitación",
    "Velocidad viento",
    "Dirección viento",
    "Velocidad máxima viento",
    "Velocidad mínima viento",
    "Presión superficial",
    "Humedad del suelo superficial",
    "Humedad del suelo zona radicular",
    "Irradiancia solar difusa",
    "Presión corregida por altitud",
    "Velocidad viento corregida por altitud",
]

SAMPLE_VALUES = {
    "Year": 2025,
    "month": 4,
    "day": 26,
    "Irradiancia solar total": 18.5,
    "Irradiancia solar": 210.0,
    "Radiación PAR total": 8.4,
    "Índice UV": 5.0,
    "Temperatura media": 3.5,
    "Temperatura máxima": 10.2,
    "Temperatura superficial terrestre": 2.8,
    "Punto de rocío": -2.1,
    "Humedad específica": 4.2,
    "Humedad relativa": 72.0,
    "Precipitación": 0.0,
    "Velocidad viento": 3.4,
    "Dirección viento": 180.0,
    "Velocidad máxima viento": 8.2,
    "Velocidad mínima viento": 0.8,
    "Presión superficial": 620.0,
    "Humedad del suelo superficial": 0.24,
    "Humedad del suelo zona radicular": 0.28,
    "Irradiancia solar difusa": 65.0,
    "Presión corregida por altitud": 1012.0,
    "Velocidad viento corregida por altitud": 4.1,
}


def cargar_modelo(model_path: Path | str = MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError("No se encontró models/modelo_heladas_light.json")
    model = json.loads(model_path.read_text(encoding="utf-8"))
    return model, model


def validar_columnas(df: pd.DataFrame, required_columns: Iterable[str] = PREDICTOR_COLUMNS):
    required = list(required_columns)
    missing = [col for col in required if col not in df.columns]
    extra = [col for col in df.columns if col not in required and col != TARGET_SOURCE_COLUMN]
    return missing, extra


def preparar_datos(df: pd.DataFrame, required_columns: Iterable[str] = PREDICTOR_COLUMNS) -> pd.DataFrame:
    required = list(required_columns)
    missing, _ = validar_columnas(df, required)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    data = df[required].copy().replace(SENTINEL_VALUES, np.nan)
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def predecir(model: dict, df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    data = preparar_datos(df, model.get("variables_predictoras", PREDICTOR_COLUMNS))
    x = data.to_numpy(dtype=float)

    imputer_statistics = np.array(model["imputer_statistics"], dtype=float)
    scaler_mean = np.array(model["scaler_mean"], dtype=float)
    scaler_scale = np.array(model["scaler_scale"], dtype=float)
    coefficients = np.array(model["coeficients"], dtype=float)
    intercept = float(model["intercept"])

    nan_rows, nan_cols = np.where(np.isnan(x))
    if len(nan_rows):
        x[nan_rows, nan_cols] = imputer_statistics[nan_cols]

    x_scaled = (x - scaler_mean) / scaler_scale
    logits = x_scaled @ coefficients + intercept
    probabilities = 1 / (1 + np.exp(-logits))
    predictions = (probabilities >= threshold).astype(int)

    result = df.copy()
    result["probabilidad_helada"] = probabilities
    result["prediccion_modelo"] = predictions
    result["resultado"] = np.where(predictions == 1, "Helada", "No helada")
    result["nivel_alerta"] = [asignar_nivel_alerta(p) for p in probabilities]
    result["recomendacion"] = [generar_recomendacion(level) for level in result["nivel_alerta"]]
    result["fecha_evaluada"] = construir_fecha(result)
    return result


def asignar_nivel_alerta(probability: float) -> str:
    if probability < 0.30:
        return "Bajo"
    if probability < 0.60:
        return "Moderado"
    if probability < 0.80:
        return "Alto"
    return "Crítico"


def generar_recomendacion(level: str) -> str:
    recommendations = {
        "Bajo": "Monitoreo rutinario de condiciones meteorológicas.",
        "Moderado": "Mantener vigilancia preventiva y revisar condiciones de cultivos, ganado o población vulnerable.",
        "Alto": "Activar medidas preventivas: protección de cultivos, abrigo de ganado y comunicación preventiva.",
        "Crítico": "Emitir alerta prioritaria y activar acciones inmediatas de protección ante posible helada.",
    }
    return recommendations.get(level, recommendations["Bajo"])


def construir_fecha(df: pd.DataFrame) -> pd.Series:
    if not {"Year", "month", "day"}.issubset(df.columns):
        return pd.Series([None] * len(df), index=df.index, dtype="object")
    date_parts = df[["Year", "month", "day"]].rename(
        columns={"Year": "year", "month": "month", "day": "day"}
    )
    dates = pd.to_datetime(date_parts, errors="coerce")
    return dates.dt.strftime("%Y-%m-%d").where(dates.notna(), None)


def clasificar_validacion(predicted: int, actual: int) -> str:
    if predicted == 1 and actual == 1:
        return "Verdadero positivo"
    if predicted == 1 and actual == 0:
        return "Falso positivo"
    if predicted == 0 and actual == 1:
        return "Falso negativo"
    return "Verdadero negativo"


def calcular_metricas(validated_df: pd.DataFrame) -> dict:
    if validated_df.empty:
        return _empty_metrics()

    y_true = validated_df["helada_real"].astype(int).to_numpy()
    y_pred = validated_df["prediccion_modelo"].astype(int).to_numpy()

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "n": int(len(validated_df)),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "falsas_alarmas": fp,
        "heladas_no_detectadas": fn,
    }


def variables_to_json(row: pd.Series | dict) -> str:
    data = {col: _json_safe(row.get(col)) for col in PREDICTOR_COLUMNS}
    return json.dumps(data, ensure_ascii=False)


def _empty_metrics() -> dict:
    return {
        "n": 0,
        "accuracy": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1_score": np.nan,
        "tn": 0,
        "fp": 0,
        "fn": 0,
        "tp": 0,
        "falsas_alarmas": 0,
        "heladas_no_detectadas": 0,
    }


def _json_safe(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value
