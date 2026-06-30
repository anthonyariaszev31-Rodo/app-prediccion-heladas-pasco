from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils import calcular_metricas, variables_to_json


DB_PATH = Path("heladas_app.sqlite3")


def get_connection(db_path: Path | str = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predicciones_heladas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha_registro TEXT,
                fecha_evaluada TEXT,
                fuente_datos TEXT,
                probabilidad_helada REAL,
                prediccion_modelo INTEGER,
                nivel_alerta TEXT,
                recomendacion TEXT,
                temperatura_minima_observada REAL,
                helada_real INTEGER,
                resultado_validacion TEXT,
                validado INTEGER,
                version_modelo TEXT,
                variables_json TEXT
            )
            """
        )
        conn.commit()


def guardar_prediccion(
    row,
    fuente_datos: str,
    version_modelo: str = "v1.0",
    db_path: Path | str = DB_PATH,
) -> int:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predicciones_heladas (
                fecha_registro, fecha_evaluada, fuente_datos, probabilidad_helada,
                prediccion_modelo, nivel_alerta, recomendacion, temperatura_minima_observada,
                helada_real, resultado_validacion, validado, version_modelo, variables_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                _get(row, "fecha_evaluada"),
                fuente_datos,
                float(_get(row, "probabilidad_helada")),
                int(_get(row, "prediccion_modelo")),
                _get(row, "nivel_alerta"),
                _get(row, "recomendacion"),
                None,
                None,
                None,
                0,
                version_modelo,
                variables_to_json(row),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def guardar_predicciones_masivas(
    df: pd.DataFrame,
    fuente_datos: str,
    version_modelo: str = "v1.0",
    db_path: Path | str = DB_PATH,
) -> int:
    init_db(db_path)
    count = 0
    with get_connection(db_path) as conn:
        for _, row in df.iterrows():
            conn.execute(
                """
                INSERT INTO predicciones_heladas (
                    fecha_registro, fecha_evaluada, fuente_datos, probabilidad_helada,
                    prediccion_modelo, nivel_alerta, recomendacion, temperatura_minima_observada,
                    helada_real, resultado_validacion, validado, version_modelo, variables_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    _get(row, "fecha_evaluada"),
                    fuente_datos,
                    float(_get(row, "probabilidad_helada")),
                    int(_get(row, "prediccion_modelo")),
                    _get(row, "nivel_alerta"),
                    _get(row, "recomendacion"),
                    None,
                    None,
                    None,
                    0,
                    version_modelo,
                    variables_to_json(row),
                ),
            )
            count += 1
        conn.commit()
    return count


def obtener_predicciones(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM predicciones_heladas ORDER BY id DESC",
            conn,
        )


def obtener_predicciones_no_validadas(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT * FROM predicciones_heladas
            WHERE validado = 0
            ORDER BY id DESC
            """,
            conn,
        )


def validar_prediccion(
    prediccion_id: int,
    temperatura_minima_observada: float,
    helada_real: int,
    resultado_validacion: str,
    db_path: Path | str = DB_PATH,
) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE predicciones_heladas
            SET temperatura_minima_observada = ?,
                helada_real = ?,
                resultado_validacion = ?,
                validado = 1
            WHERE id = ?
            """,
            (
                float(temperatura_minima_observada),
                int(helada_real),
                resultado_validacion,
                int(prediccion_id),
            ),
        )
        conn.commit()


def obtener_metricas_validadas(db_path: Path | str = DB_PATH) -> tuple[pd.DataFrame, dict]:
    df = obtener_predicciones(db_path)
    validated = df[df["validado"] == 1].copy()
    metrics = calcular_metricas(validated)
    return validated, metrics


def _get(row, key):
    if hasattr(row, "get"):
        return row.get(key)
    return row[key]
