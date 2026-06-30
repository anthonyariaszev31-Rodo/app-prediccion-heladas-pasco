# Prototipo Web Para Predicción Y Validación De Heladas

Aplicativo web en Streamlit para la tesis:

**Prototipo web para la predicción y validación de eventos de helada mediante Machine Learning en la estación Cerro de Pasco**

El sistema estima el riesgo de helada antes del evento usando 24 variables meteorológicas y permite validar posteriormente la predicción con la temperatura mínima observada.

## Estructura

```text
app.py
train_model.py
database.py
utils.py
requirements.txt
README.md
data/plantilla_prediccion_heladas.xlsx
models/modelo_heladas.pkl
models/metadata_modelo.json
```

## Instalación

```bash
pip install -r requirements.txt
```

## Versión Ligera Para Streamlit Cloud

Esta versión usa `models/modelo_heladas_light.json` para realizar inferencia sin cargar archivos `.pkl`, `scikit-learn` ni `imbalanced-learn`. Esto reduce el tiempo de despliegue en Streamlit Cloud y evita errores por incompatibilidad de versiones de Python.

## Entrenar O Reentrenar El Modelo

Usa el dataset histórico en Excel o CSV. Debe contener la columna `Temperatura mínima` y las 24 variables predictoras.

```bash
python train_model.py --data "ruta/del/dataset.xlsx"
```

El entrenamiento original guarda:

```text
models/modelo_heladas.pkl
models/metadata_modelo.json
```

Para despliegue rápido se usa:

```text
models/modelo_heladas_light.json
```

## Ejecutar La Aplicación

```bash
streamlit run app.py
```

## Predicción Manual

1. Abre la sección `Predicción manual`.
2. Ingresa las 24 variables meteorológicas.
3. Presiona `Predecir helada`.
4. Revisa probabilidad, resultado, nivel de alerta y recomendación.
5. Guarda la predicción en SQLite.

## Predicción Por Excel/CSV

1. Abre `Predicción por Excel/CSV`.
2. Usa la plantilla `data/plantilla_prediccion_heladas.xlsx`.
3. Carga el archivo.
4. La app valida columnas, genera predicciones y permite descargar resultados.
5. Puedes guardar todas las predicciones en la base SQLite.

## Validación Posterior

1. Abre `Validación posterior`.
2. Selecciona una predicción pendiente.
3. Ingresa la `Temperatura mínima observada`.
4. El sistema calcula la helada real:

```text
helada_real = 1 si Temperatura mínima observada <= 0 °C
helada_real = 0 si Temperatura mínima observada > 0 °C
```

5. La app clasifica el resultado como verdadero positivo, falso positivo, falso negativo o verdadero negativo.

## Métricas Del Sistema

Las métricas se calculan solo con predicciones validadas:

- Accuracy
- Precision
- Recall
- F1-score
- Matriz de confusión
- Falsas alarmas
- Heladas no detectadas
- Distribución de niveles de alerta

## Variables Predictoras

La app usa exactamente 24 variables. La columna `Temperatura mínima` no se usa como predictora porque fue usada para construir la variable objetivo y generaría fuga de información.

## Limitaciones

- Es un prototipo académico de apoyo a la decisión.
- No reemplaza avisos oficiales ni criterio meteorológico especializado.
- Para fechas futuras se requieren datos meteorológicos futuros o pronosticados con la misma estructura.
- El modelo fue desarrollado para la estación Cerro de Pasco; no debe generalizarse a otras zonas sin validación local.
