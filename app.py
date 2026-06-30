from __future__ import annotations

from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from database import (
    guardar_prediccion,
    guardar_predicciones_masivas,
    init_db,
    obtener_metricas_validadas,
    obtener_predicciones,
    obtener_predicciones_no_validadas,
    validar_prediccion,
)
from utils import (
    DEFAULT_THRESHOLD,
    MODEL_VERSION_FALLBACK,
    PREDICTOR_COLUMNS,
    SAMPLE_VALUES,
    TARGET_SOURCE_COLUMN,
    cargar_modelo,
    clasificar_validacion,
    predecir,
    validar_columnas,
)


st.set_page_config(
    page_title="Predicción de Heladas - Cerro de Pasco",
    page_icon="❄️",
    layout="wide",
)


ALERT_COLORS = {
    "Bajo": "#2E7D32",
    "Moderado": "#F9A825",
    "Alto": "#EF6C00",
    "Crítico": "#C62828",
}


def main() -> None:
    init_db()
    st.sidebar.title("Heladas Pasco")
    page = st.sidebar.radio(
        "Menú",
        [
            "Inicio",
            "Predicción manual",
            "Predicción por Excel/CSV",
            "Historial de predicciones",
            "Validación posterior",
            "Métricas del sistema",
            "Acerca del modelo",
        ],
    )

    model, metadata, model_error = load_model_safely()

    st.sidebar.divider()
    threshold = st.sidebar.slider(
        "Umbral de decisión",
        min_value=0.10,
        max_value=0.90,
        value=float(metadata.get("umbral_decision", DEFAULT_THRESHOLD)) if metadata else DEFAULT_THRESHOLD,
        step=0.05,
    )
    version = metadata.get("version_modelo", MODEL_VERSION_FALLBACK) if metadata else MODEL_VERSION_FALLBACK

    if page == "Inicio":
        render_inicio(model_error)
    elif page == "Predicción manual":
        render_prediccion_manual(model, model_error, threshold, version)
    elif page == "Predicción por Excel/CSV":
        render_prediccion_archivo(model, model_error, threshold, version)
    elif page == "Historial de predicciones":
        render_historial()
    elif page == "Validación posterior":
        render_validacion()
    elif page == "Métricas del sistema":
        render_metricas()
    elif page == "Acerca del modelo":
        render_acerca(metadata)


@st.cache_resource(show_spinner=False)
def load_model_safely():
    try:
        model, metadata = cargar_modelo()
        return model, metadata, None
    except Exception as exc:
        return None, {}, str(exc)


def render_inicio(model_error: str | None) -> None:
    st.title("Prototipo web para predicción y validación de heladas")
    st.caption("Estación Cerro de Pasco | Minería de Datos | Clasificación supervisada")

    if model_error:
        st.warning(model_error)

    col1, col2, col3 = st.columns(3)
    col1.metric("Variables predictoras", len(PREDICTOR_COLUMNS))
    col2.metric("Variable excluida", TARGET_SOURCE_COLUMN)
    col3.metric("Base local", "SQLite")

    st.subheader("Objetivo")
    st.write(
        "El sistema estima el riesgo de helada antes del evento usando variables meteorológicas "
        "diarias y luego permite validar el resultado observado registrando la temperatura mínima real."
    )

    st.subheader("Flujo de uso")
    st.markdown(
        """
        1. Ingresa datos meteorológicos manualmente o mediante Excel/CSV.
        2. Obtén probabilidad de helada, predicción, nivel de alerta y recomendación preventiva.
        3. Guarda la predicción en SQLite.
        4. Después del evento, registra la temperatura mínima observada.
        5. Revisa métricas acumuladas del prototipo.
        """
    )


def render_prediccion_manual(model, model_error: str | None, threshold: float, version: str) -> None:
    st.title("Predicción manual")
    if model_unavailable(model_error):
        return

    with st.form("manual_prediction_form"):
        values = {}
        for i in range(0, len(PREDICTOR_COLUMNS), 3):
            cols = st.columns(3)
            for col_name, container in zip(PREDICTOR_COLUMNS[i : i + 3], cols):
                default = float(SAMPLE_VALUES.get(col_name, 0.0))
                step = 1.0 if col_name in {"Year", "month", "day"} else 0.1
                values[col_name] = container.number_input(
                    col_name,
                    value=default,
                    step=step,
                    format="%.4f" if step != 1.0 else "%.0f",
                )

        submitted = st.form_submit_button("Predecir helada", type="primary")

    if submitted:
        df = pd.DataFrame([values])
        result = predecir(model, df, threshold=threshold)
        row = result.iloc[0]
        render_prediction_result(row)

        if st.button("Guardar predicción", type="primary"):
            pred_id = guardar_prediccion(row, fuente_datos="Manual", version_modelo=version)
            st.success(f"Predicción guardada con ID {pred_id}.")


def render_prediccion_archivo(model, model_error: str | None, threshold: float, version: str) -> None:
    st.title("Predicción por Excel/CSV")
    if model_unavailable(model_error):
        return

    uploaded = st.file_uploader("Cargar archivo meteorológico", type=["xlsx", "csv"])
    if uploaded is None:
        st.info("Usa la plantilla incluida en data/plantilla_prediccion_heladas.xlsx.")
        return

    try:
        df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    except Exception as exc:
        st.error(f"No se pudo leer el archivo: {exc}")
        return

    missing, extra = validar_columnas(df)
    if missing:
        st.error("El archivo no contiene todas las columnas requeridas.")
        st.write(missing)
        return
    if extra:
        st.warning("El archivo contiene columnas adicionales. Serán ignoradas para la predicción.")
        st.write(extra)

    try:
        result = predecir(model, df, threshold=threshold)
    except Exception as exc:
        st.error(f"No se pudo generar la predicción: {exc}")
        return

    view_cols = [
        "fecha_evaluada",
        "probabilidad_helada",
        "prediccion_modelo",
        "resultado",
        "nivel_alerta",
        "recomendacion",
    ]
    st.dataframe(result[view_cols], use_container_width=True)

    col1, col2 = st.columns(2)
    if col1.button("Guardar todas las predicciones", type="primary"):
        count = guardar_predicciones_masivas(result, fuente_datos=uploaded.name, version_modelo=version)
        st.success(f"Se guardaron {count} predicciones.")

    excel_bytes = dataframe_to_excel(result)
    col2.download_button(
        "Descargar resultados Excel",
        data=excel_bytes,
        file_name="predicciones_heladas.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.subheader("Distribución de niveles de alerta")
    alert_counts = result["nivel_alerta"].value_counts().reset_index()
    alert_counts.columns = ["nivel_alerta", "cantidad"]
    fig = px.bar(
        alert_counts,
        x="nivel_alerta",
        y="cantidad",
        color="nivel_alerta",
        color_discrete_map=ALERT_COLORS,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_historial() -> None:
    st.title("Historial de predicciones")
    df = obtener_predicciones()
    if df.empty:
        st.info("Aún no hay predicciones guardadas.")
        return

    col1, col2, col3 = st.columns(3)
    levels = ["Todos"] + sorted(df["nivel_alerta"].dropna().unique().tolist())
    level = col1.selectbox("Nivel de alerta", levels)
    validation = col2.selectbox("Estado", ["Todos", "Validadas", "No validadas"])
    source = col3.selectbox("Fuente", ["Todos"] + sorted(df["fuente_datos"].dropna().unique().tolist()))

    filtered = df.copy()
    if level != "Todos":
        filtered = filtered[filtered["nivel_alerta"] == level]
    if validation == "Validadas":
        filtered = filtered[filtered["validado"] == 1]
    elif validation == "No validadas":
        filtered = filtered[filtered["validado"] == 0]
    if source != "Todos":
        filtered = filtered[filtered["fuente_datos"] == source]

    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "Exportar historial CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="historial_predicciones_heladas.csv",
        mime="text/csv",
    )


def render_validacion() -> None:
    st.title("Validación posterior")
    df = obtener_predicciones_no_validadas()
    if df.empty:
        st.info("No hay predicciones pendientes de validación.")
        return

    labels = [
        f"ID {row.id} | {row.fecha_evaluada or 'sin fecha'} | {row.nivel_alerta} | prob={row.probabilidad_helada:.3f}"
        for row in df.itertuples()
    ]
    selected = st.selectbox("Predicción pendiente", labels)
    pred_id = int(selected.split("|")[0].replace("ID", "").strip())
    row = df[df["id"] == pred_id].iloc[0]

    st.dataframe(row.to_frame("valor"), use_container_width=True)

    temperatura = st.number_input(
        "Temperatura mínima observada (°C)",
        value=0.0,
        step=0.1,
        format="%.2f",
    )

    if st.button("Guardar validación", type="primary"):
        actual = 1 if temperatura <= 0 else 0
        resultado = clasificar_validacion(int(row["prediccion_modelo"]), actual)
        validar_prediccion(pred_id, temperatura, actual, resultado)
        st.success(f"Validación guardada: {resultado}.")
        st.rerun()


def render_metricas() -> None:
    st.title("Métricas del sistema")
    validated, metrics = obtener_metricas_validadas()
    if validated.empty:
        st.info("Aún no hay predicciones validadas.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col2.metric("Precision", f"{metrics['precision']:.3f}")
    col3.metric("Recall", f"{metrics['recall']:.3f}")
    col4.metric("F1-score", f"{metrics['f1_score']:.3f}")

    col5, col6, col7 = st.columns(3)
    col5.metric("Falsas alarmas", metrics["falsas_alarmas"])
    col6.metric("Heladas no detectadas", metrics["heladas_no_detectadas"])
    col7.metric("Validaciones", metrics["n"])

    cm = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred. No helada", "Pred. Helada"],
            y=["Real No helada", "Real Helada"],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )
    fig_cm.update_layout(title="Matriz de confusión")
    st.plotly_chart(fig_cm, use_container_width=True)

    c1, c2 = st.columns(2)
    alert_counts = validated["nivel_alerta"].value_counts().reset_index()
    alert_counts.columns = ["nivel_alerta", "cantidad"]
    c1.plotly_chart(
        px.bar(
            alert_counts,
            x="nivel_alerta",
            y="cantidad",
            color="nivel_alerta",
            color_discrete_map=ALERT_COLORS,
            title="Distribución de niveles de alerta",
        ),
        use_container_width=True,
    )

    correctness = validated["resultado_validacion"].value_counts().reset_index()
    correctness.columns = ["resultado_validacion", "cantidad"]
    c2.plotly_chart(
        px.pie(
            correctness,
            names="resultado_validacion",
            values="cantidad",
            title="Resultados de validación",
        ),
        use_container_width=True,
    )

    st.dataframe(validated, use_container_width=True)


def render_acerca(metadata: dict) -> None:
    st.title("Acerca del modelo")
    st.markdown(
        f"""
        **Modelo:** {metadata.get("modelo", "Regresión Logística con SMOTE")}

        **Variable objetivo:** helada construida con la regla `Temperatura mínima <= 0 °C`.

        **Control de fuga de información:** la columna `{TARGET_SOURCE_COLUMN}` no se usa como predictor.
        Solo aparece en la validación posterior, cuando el evento ya fue observado.

        **Variables predictoras:** {len(PREDICTOR_COLUMNS)} variables meteorológicas y temporales.

        **Alcance:** prototipo de apoyo a la decisión para la estación Cerro de Pasco. No reemplaza
        avisos oficiales ni criterio meteorológico especializado.
        """
    )

    st.subheader("Variables usadas por el modelo")
    st.dataframe(pd.DataFrame({"variable": PREDICTOR_COLUMNS}), use_container_width=True)

    if metadata:
        st.subheader("Metadata")
        st.json(metadata)


def render_prediction_result(row: pd.Series) -> None:
    probability = float(row["probabilidad_helada"])
    prediction = "Helada" if int(row["prediccion_modelo"]) == 1 else "No helada"
    level = row["nivel_alerta"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Probabilidad de helada", f"{probability:.2%}")
    col2.metric("Predicción", prediction)
    col3.metric("Nivel de alerta", level)

    st.info(row["recomendacion"])


def model_unavailable(model_error: str | None) -> bool:
    if model_error:
        st.error(model_error)
        st.code("python train_model.py --data \"ruta/al/dataset.xlsx\"", language="bash")
        return True
    return False


def dataframe_to_excel(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="predicciones")
    return buffer.getvalue()


if __name__ == "__main__":
    main()
