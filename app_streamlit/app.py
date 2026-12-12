import json
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# 1. Configuración básica de la página
st.set_page_config(page_title="ROI Patrocinios F1", page_icon="🏎️", layout="centered")

# Definir rutas de forma dinámica (funciona tanto desde la raíz como desde la carpeta app/)
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
MODELS_DIR = ROOT_DIR / "models"

st.title("🏎️ Simulador de Rentabilidad en Patrocinios de F1")
st.write(
    "Introduce los datos previos al Gran Premio de una escudería y piloto para predecir "
    "la **probabilidad de que el patrocinio sea Rentable (Alto ROI)**."
)

# 2. Cargar el modelo ganador, transformadores y metadatos
@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load(MODELS_DIR / 'final_model.pkl')
    scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
    kmeans = joblib.load(MODELS_DIR / 'kmeans_cluster.pkl')
    scaler_cluster = joblib.load(MODELS_DIR / 'scaler_cluster.pkl')
    with open(MODELS_DIR / 'model_metadata.json', 'r', encoding='utf-8') as f:
        meta = json.load(f)
    return modelo, scaler, kmeans, scaler_cluster, meta

try:
    final_model, scaler, kmeans, scaler_cluster, metadata = cargar_artefactos()
    st.caption(
        f"🤖 **Modelo activo:** `{metadata['winner_model_name']}` | "
        f"**F1-Score en Test:** `{metadata['test_f1']:.2f}` | "
        f"**ROC-AUC:** `{metadata['test_roc_auc']:.2f}`"
    )
except Exception as e:
    st.error(f"Error cargando los modelos desde {MODELS_DIR}. Ejecuta primero `python src/training.py`. Detalle: {e}")
    st.stop()

st.divider()

# 3. Controles sencillos para que el usuario elija los datos
st.subheader("Datos previos al Gran Premio")

col1, col2 = st.columns(2)

with col1:
    presupuesto = st.slider("Presupuesto Anual Escudería (Millones $)", 90, 150, 135)
    grid_limpio = st.slider("Posición de Salida en Parrilla (1 = Pole)", 1, 20, 6)
    round_num = st.slider("Número de Carrera en la Temporada", 1, 24, 10)
    edad_piloto = st.slider("Edad del Piloto", 18, 44, 27)

with col2:
    media_piloto = st.slider("Media Puntos Piloto (Últimas 5 carreras)", 0.0, 25.0, 8.0, step=0.5)
    media_equipo = st.slider("Media Puntos Equipo (Últimas 5 carreras)", 0.0, 25.0, 7.5, step=0.5)
    fiabilidad = st.slider("Fiabilidad Mecánica del Equipo (%)", 50, 100, 90) / 100.0

st.divider()

# 4. Botón para hacer la predicción
if st.button("Calcular Rentabilidad del Patrocinio", type="primary", use_container_width=True):
    
    # Paso A: Calcular primero el segmento comercial con K-Means
    datos_cluster = pd.DataFrame([{
        'presupuesto_anual_M': presupuesto,
        'media_puntos_equipo_5': media_equipo,
        'fiabilidad_equipo_10': fiabilidad
    }])
    datos_cluster_scaled = scaler_cluster.transform(datos_cluster)
    segmento = int(kmeans.predict(datos_cluster_scaled)[0])

    # Paso B: Preparar los datos completos respetando el orden exacto de features
    datos_entrada = pd.DataFrame([{
        'grid_limpio': grid_limpio,
        'round': round_num,
        'edad_piloto': edad_piloto,
        'presupuesto_anual_M': presupuesto,
        'media_puntos_piloto_5': media_piloto,
        'media_puntos_equipo_5': media_equipo,
        'fiabilidad_equipo_10': fiabilidad,
        'segmento_comercial': segmento
    }])[metadata['features']]

    # Aplicar escalado solo si el modelo ganador lo requiere (ej. Regresión Logística)
    datos_eval = scaler.transform(datos_entrada) if metadata['requires_scaling'] else datos_entrada

    # Predecir clase y probabilidad calibrada (0% - 100%)
    es_rentable = int(final_model.predict(datos_eval)[0])
    prob_rentable = float(final_model.predict_proba(datos_eval)[0, 1])

    # Mostrar resultados en pantalla
    st.subheader("Resultado de la Predicción")
    
    c1, c2 = st.columns(2)
    c1.metric("Probabilidad de Alto ROI", f"{prob_rentable * 100:.1f}%")
    c2.metric("Segmento Comercial (K-Means)", f"Cluster {segmento}")

    st.progress(prob_rentable, text=f"Confianza de rentabilidad: {prob_rentable * 100:.1f}%")

    if es_rentable == 1:
        st.success(
            "✅ **PATROCINIO RENTABLE (Alto ROI):** Se estima una probabilidad superior al 50% "
            "de obtener puntos por millón invertido por encima de la mediana histórica."
        )
    else:
        st.error(
            "⚠️ **BAJO RETORNO (No Rentable):** El coste operativo por carrera es elevado frente "
            "a los puntos esperados en este escenario."
        )