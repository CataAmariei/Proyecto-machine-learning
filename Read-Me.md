# 🏎️ Predicción de Rentabilidad (ROI) en Patrocinios de Fórmula 1

Sistema de Machine Learning orientado a marcas, patrocinadores y agencias de marketing deportivo para estimar, **antes de cada Gran Premio**, la probabilidad de que patrocinar a una escudería y piloto genere un retorno de puntos por millón de dólares superior a la mediana histórica del campeonato.

---

## 🎯 Problema de Negocio y Objetivo
El patrocinio en Fórmula 1 implica inversiones multimillonarias donde gastar más presupuesto no siempre garantiza mayor eficiencia relativa. El objetivo de este proyecto es responder a una pregunta clave antes de apagarse los semáforos:
> *Dado el presupuesto de la escudería, su fiabilidad mecánica, la racha reciente de piloto/equipo y su posición de salida en parrilla, ¿superará esta participación la mediana de rentabilidad (`puntos / millón $`)?*

El sistema combina:
1. **Segmentación Comercial (`K-Means`):** Clasificación no supervisada en 3 perfiles de escuderías según inversión, puntos recientes y fiabilidad.
2. **Clasificación Binaria Probabilística (`Random Forest`):** Predicción calibrada de probabilidad de Alto ROI (`0% - 100%`), desplegada en una aplicación interactiva en Streamlit.

---

## 📊 Origen de los Datos y Supuestos Financieros
* **Fuente de datos:** Dataset histórico del Campeonato Mundial de Fórmula 1 (*Ergast Developer API / Kaggle F1 World Championship*), integrando `results.csv`, `races.csv`, `drivers.csv` y `constructors.csv`.
* **Corte temporal (`year >= 2014`):** Se analiza exclusivamente la era híbrida moderna para mantener consistencia reglamentaria y del sistema actual de puntuación.
* **Capa financiera documentada:**
  * Se asigna un presupuesto anual estimado en millones de dólares basado en el techo presupuestario FIA (*Cost Cap* ~135M–145M para equipos *top*, 105M–140M para zona media).
  * **Valor por defecto (`100M$`):** Aplicado a escuderías menores o sin dato público consolidado como suelo operativo mínimo.
  * **Normalización por carrera (`22 GPs/año`):** Permite calcular el coste unitario por Gran Premio y la métrica `puntos_por_millon`.
  * **Análisis de sensibilidad:** Validado en `notebooks/01_fuentes_y_extraccion.ipynb` bajo escenarios pesimista (+20% costes / 20 carreras) y optimista (-15% costes / 24 carreras), confirmando la estabilidad del ranking relativo.

---

## 🛡️ Rigor Metodológico (Prevención de Data Leakage)
Para garantizar métricas realistas y sin sobreajuste:
1. **Partición Temporal Estricta:**
   * **Train (`2014–2021`):** Entrenamiento y ajuste de hiperparámetros (`GridSearchCV`, `cv=5`).
   * **Validación (`2022`):** Selección objetiva del mejor clasificador.
   * **Test (`2023+`):** Evaluación única final sobre temporadas futuras.
2. **Target sin fuga de datos:** El umbral de rentabilidad (`mediana` de `puntos_por_millon`) se calcula **únicamente sobre `Train`** y se aplica fijo a Validación y Test.
3. **Variables estrictamente previas a la carrera:** Todas las medias móviles de puntos y fiabilidad se calculan con desplazamiento temporal (`shift(1)`).

---

## 🏆 Resultados Principales

### Comparativa en Validación (Temporada 2022 - Selección de Modelo)

| Modelo |                     Val Accuracy | Val F1-Score | Val ROC-AUC |
| :--- |                         :---: |        :---: |        :---: |
| **Random Forest (Ganador)** | **0.7795** | **0.7830** | **0.8390** |
| Logistic Regression |          0.7591 |       0.7675 |    0.8254 |
| K-Nearest Neighbors (KNN) |    0.7545 |       0.7611 |    0.8246 |
| Decision Tree |                 0.7523 |      0.7594 |    0.8123 |

### Evaluación Final en Test (Temporadas 2023+)
* **Modelo seleccionado:** `RandomForestClassifier` (`max_depth=8`, `min_samples_leaf=10`)
* **Accuracy en Test:** `0.8150`
* **F1-Score en Test:** `0.8229`
* **ROC-AUC en Test:** `0.8858`

---

## 📁 Estructura del Repositorio

```text
├── app/
│   ├── app.py                   # Aplicación interactiva en Streamlit (probabilidades calibradas)
│   └── requirements.txt         # Dependencias con versiones fijadas
├── data/
│   ├── raw/                     # CSV originales (results, races, drivers, constructors)
│   ├── processed/               # Datasets limpios e integrados
│   ├── train/                   # Partición de entrenamiento (2014-2021)
│   ├── val/                     # Partición de validación (2022)
│   └── test/                    # Partición de evaluación final (2023+)
├── docs/
│   ├── Memoria_Proyecto_F1.md   # Memoria técnica y de negocio completa
│   ├── Presentacion_Negocio.pdf # Presentación ejecutiva (ROI, sensibilidad y próximos pasos)
│   ├── Presentacion_Tecnica.pdf # Presentación técnica (arquitectura, modelos y métricas)
│   └── *.png                    # Gráficos exportados del EDA y evaluación
├── models/
│   ├── final_model.pkl          # Modelo ganador unificado (Random Forest)
│   ├── kmeans_cluster.pkl       # Modelo de segmentación comercial
│   ├── scaler.pkl               # Escalador de variables
│   ├── scaler_cluster.pkl       # Escalador para clustering
│   └── model_metadata.json      # Metadatos y métricas del modelo activo
├── notebooks/
│   ├── 01_fuentes_y_extraccion.ipynb
│   ├── 02_eda_y_feature_engineering.ipynb
│   └── 03_modelado_y_evaluacion.ipynb
└── src/
    ├── data_processing.py       # Pipeline reproducible de limpieza y target sin leakage
    ├── training.py              # Entrenamiento, validación y exportación de modelos
    └── evaluation.py            # Evaluación final y ranking de rentabilidad en Test
```

---

## 🚀 Instrucciones de Ejecución
Todos los comandos deben ejecutarse **desde la raíz del repositorio**:

1. **Instalar dependencias:**
   ```bash
   pip install -r app/requirements.txt
   ```
2. **Ejecutar el pipeline completo de datos, entrenamiento y evaluación:**
   ```bash
   python src/data_processing.py
   python src/training.py
   python src/evaluation.py
   ```
3. **Lanzar la aplicación web interactiva:**
   ```bash
   streamlit run app/app.py
   ```