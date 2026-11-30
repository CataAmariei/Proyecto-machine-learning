import streamlit as st
import pandas as pd
import joblib

# 1. Configuracion basica de la pagina
st.set_page_config(page_title="ROI Patrocinios F1", page_icon="🏎️")

st.title("🏎️ Simulador de Rentabilidad en Patrocinios de F1")
st.write("Introduce los datos de una escudería y piloto antes de la carrera para predecir si el patrocinio será **Rentable (Alto ROI)**.")

# 2. Cargar el modelo ganador 
final_model = joblib.load('models/final_model.pkl')
scaler = joblib.load('models/scaler.pkl')
poly = joblib.load('models/poly.pkl')
kmeans = joblib.load('models/trained_model_6.pkl')
scaler_cluster = joblib.load('models/scaler_cluster.pkl')

st.divider()

# Controles sencillos para que el usuario elija los datos
st.subheader("Datos previos al Gran Premio")

col1, col2 = st.columns(2)

with col1:
    presupuesto = st.slider("Presupuesto Anual Escuderia (Millones $)", 90, 150, 135)
    grid_limpio = st.slider("Posición de Salida en Parrilla (1 = Pole)", 1, 20, 6)
    round_num = st.slider("Número de Carrera en la Temporada", 1, 24, 10)
    edad_piloto = st.slider("Edad del Piloto", 18, 44, 27)

with col2:
    media_piloto = st.slider("Media Puntos Piloto (Últimas 5 carreras)", 0.0, 25.0, 8.0)
    media_equipo = st.slider("Media Puntos Equipo (Últimas 5 carreras)", 0.0, 25.0, 7.5)
    fiabilidad = st.slider("Fiabilidad Mecánica del Equipo (%)", 50, 100, 90) / 100.0

st.divider()

# Boton para hacer la prediccion
if st.button("Calcular Rentabilidad del Patrocinio", type="primary"):
    
    # Paso A: Calcular primero el segmento comercial con K-Means
    datos_cluster = pd.DataFrame([{
        'presupuesto_anual_M': presupuesto,
        'media_puntos_equipo_5': media_equipo,
        'fiabilidad_equipo_10': fiabilidad
    }])
    datos_cluster_scaled = scaler_cluster.transform(datos_cluster)
    segmento = int(kmeans.predict(datos_cluster_scaled)[0])

    # Paso B: Preparar los datos completos para el modelo ganador
    datos_entrada = pd.DataFrame([{
        'grid_limpio': grid_limpio,
        'round': round_num,
        'edad_piloto': edad_piloto,
        'presupuesto_anual_M': presupuesto,
        'media_puntos_piloto_5': media_piloto,
        'media_puntos_equipo_5': media_equipo,
        'fiabilidad_equipo_10': fiabilidad,
        'segmento_comercial': segmento
    }])

    # Escalar y transformar a Grado 2 
    datos_scaled = scaler.transform(datos_entrada)
    datos_poly = poly.transform(datos_scaled)

    # Predecir valor continuo y aplicar umbral 0.5
    valor_predicho = float(final_model.predict(datos_poly)[0])
    es_rentable = 1 if valor_predicho >= 0.5 else 0

    # Mostrar resultados en pantalla
    st.subheader("Resultado de la Prediccion")
    
    c1, c2 = st.columns(2)
    c1.metric("Puntuacion del Modelo (Umbral 0.5)", f"{valor_predicho:.2f}")
    c2.metric("Segmento Comercial (K-Means)", f"Grupo {segmento}")

    if es_rentable == 1:
        st.success("✅ **PATROCINIO RENTABLE (Alto ROI):** Se espera un retorno de puntos por millon invertido superior a la mediana del campeonato.")
    else:
        st.error("⚠️ **BAJO RETORNO (No Rentable):** El coste por carrera es elevado frente a los puntos esperados en este escenario.")