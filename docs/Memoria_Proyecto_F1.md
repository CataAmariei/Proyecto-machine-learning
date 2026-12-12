# Memoria del Proyecto: Predicción de Rentabilidad (ROI) en Patrocinios de Fórmula 1

## 1. Resumen Ejecutivo y Problema de Negocio
El patrocinio en Fórmula 1 representa una de las inversiones de marketing deportivo más costosas a nivel global. Sin embargo, el análisis histórico demuestra que **invertir en la escudería con mayor presupuesto no siempre garantiza la mayor eficiencia relativa**.

El objetivo de este proyecto es desarrollar un sistema predictivo capaz de estimar, **antes del inicio de cada Gran Premio**, la probabilidad de que patrocinar a un piloto y escudería genere una eficiencia financiera (`puntos por millón de dólares invertido`) superior a la mediana histórica del campeonato.

* **Solución desarrollada:** Un pipeline reproducible de Machine Learning que combina segmentación comercial no supervisada (`K-Means`) y clasificación binaria probabilística (`Random Forest`), desplegado en una aplicación web interactiva en Streamlit.
* **Resultado clave:** El modelo ganador seleccionado en validación (`RandomForestClassifier`) alcanza un **81.50% de Accuracy**, un **F1-Score de 0.8229** y un **ROC-AUC de 0.8858** sobre temporadas futuras nunca vistas (`Test: 2023+`).

---

## 2. Origen de los Datos y Supuestos Financieros
Se emplea el dataset histórico oficial del Campeonato Mundial de Fórmula 1 (*Ergast Developer API / Kaggle F1 World Championship*), integrando cuatro tablas relacionales principales: `results.csv`, `races.csv`, `drivers.csv` y `constructors.csv`.

### Decisiones de Diseño y Capa Financiera
1. **Corte Temporal (`year >= 2014`):** Se selecciona exclusivamente la era híbrida moderna para asegurar homogeneidad normativa y mantener el sistema vigente de puntuación (25 puntos al ganador, puntuando los 10 primeros).
2. **Estimación de Presupuestos Anuales:** Dado que los balances financieros exactos de las escuderías son confidenciales, se modela una escala basada en el techo presupuestario de la FIA (*Cost Cap* de ~135M–145M$ para equipos de fábrica *top* como Mercedes, Red Bull y Ferrari, y entre 105M$ y 140M$ para escuderías de zona media).
3. **Valor por defecto (`100M$`):** Asignado a escuderías menores o desaparecidas sin estimación pública consolidada como suelo operativo mínimo en la categoría.
4. **Normalización por Gran Premio (`22 carreras`):** El presupuesto anual se divide entre un calendario estándar promedio de 22 carreras por temporada para obtener el `coste_por_carrera_M` y la métrica objetivo base `puntos_por_millon`.
5. **Análisis de Sensibilidad Financiera:** Para comprobar que las conclusiones no dependen de supuestos rígidos, se contrastaron tres escenarios (**Base**, **Pesimista +20% coste / 20 carreras** y **Optimista -15% coste / 24 carreras**), demostrando que el orden relativo de eficiencia entre escuderías permanece estable.

---

## 3. Metodología, Ingeniería de Variables y Prevención de Data Leakage
Para garantizar métricas realistas, evitar sobreajuste y asegurar la validez del modelo en un entorno real previo a cada carrera:

* **Variables estrictamente previas al Gran Premio:**
  * `grid_limpio`: Posición de salida en parrilla tras la clasificación del sábado (recodificando `grid == 0`, salida desde *pitlane*, como posición `20`).
  * `media_puntos_piloto_5` y `media_puntos_equipo_5`: Medias móviles de puntos en las últimas 5 participaciones calculadas con desplazamiento temporal (`shift(1)`).
  * `fiabilidad_equipo_10`: Tasa de carreras terminadas sin abandono mecánico en las últimas 10 participaciones (`shift(1)`).
  * `edad_piloto` y `round`: Experiencia del piloto y momento de la temporada.
  * `segmento_comercial`: Perfil comercial asignado mediante `K-Means` (`k=3`) ajustado exclusivamente sobre entrenamiento.
* **Partición Temporal Estricta:**
  * **Train (`2014–2021`):** Entrenamiento, escalado y búsqueda de hiperparámetros (`GridSearchCV`, `cv=5`).
  * **Validación (`2022`):** Selección objetiva del algoritmo ganador.
  * **Test (`2023+`):** Evaluación final única sobre temporadas futuras.
* **Cálculo aislado del Target (`rentable`):** La mediana de `puntos_por_millon` que separa las participaciones de **Alto ROI (1)** frente a **Bajo ROI (0)** se calcula **únicamente sobre el conjunto de `Train`** y se aplica como umbral fijo a Validación y Test, eliminando cualquier fuga de información futura.

---

## 4. Resultados de Modelado e Interpretación de Negocio
Se entrenaron y optimizaron cuatro algoritmos clásicos de clasificación binaria calibrada (descartando regresiones continuas por carecer de probabilidades acotadas entre `0%` y `100%`):

### Comparativa en Validación (Temporada 2022 - Criterio de Selección)

| Modelo | Val Accuracy | Val F1-Score | Val ROC-AUC | Hiperparámetros Óptimos |
| :--- | :---: | :---: | :---: | :--- |
| **Random Forest (Seleccionado)** | **0.7795** | **0.7830** | **0.8390** | `max_depth=8, min_samples_leaf=10, n_estimators=100` |
| Logistic Regression | 0.7591 | 0.7675 | 0.8254 | `C=0.1` |
| K-Nearest Neighbors (KNN) | 0.7545 | 0.7611 | 0.8246 | `n_neighbors=11, weights='uniform'` |
| Decision Tree | 0.7523 | 0.7594 | 0.8123 | `max_depth=3, min_samples_split=2` |

### Evaluación Única Final en Test (Temporadas 2023+)
* **Modelo desplegado en producción:** `RandomForestClassifier`
* **Accuracy en Test:** `0.8150` (`81.50%`)
* **F1-Score en Test:** `0.8229` (`82.29%`)
* **ROC-AUC en Test:** `0.8858` (`88.58%`)

### Interpretación Comercial y Gestión del Riesgo
* **Factores determinantes:** La posición de salida en parrilla (`grid_limpio`) y la inercia reciente de puntos de equipo y piloto concentran la mayor importancia predictiva, moduladas por el presupuesto anual que fija el nivel de exigencia financiera.
* **Impacto en la toma de decisiones:** Al proporcionar probabilidades calibradas (`predict_proba`) en la aplicación de Streamlit, el patrocinador puede ajustar su apetito de riesgo: exigir probabilidades superiores al `70%` para evitar **Falsos Positivos** (invertir capital en carreras sin retorno en puntos) o detectar oportunidades eficientes en escuderías de zona media.

---

## 5. Limitaciones y Próximos Pasos
* **Limitaciones actuales:**
  * Uso de presupuestos anuales estimados en lugar de importes reales de contratos individuales de patrocinio por Gran Premio.
  * Ausencia de variables meteorológicas (probabilidad de lluvia en carrera, que altera drásticamente los resultados en zona media) y tipología de circuito (urbano vs. alta velocidad).
* **Próximos pasos:**
  * Incorporar datos históricos de meteorología y características del trazado.
  * Añadir métricas de audiencia televisiva e impacto en redes sociales por Gran Premio para modelar un **ROI mediático** complementario al rendimiento deportivo.
  * Automatizar el reentrenamiento tras cada Gran Premio mediante un pipeline CI/CD y desplegar la aplicación en Streamlit Community Cloud.