import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

print("Iniciando evaluación del modelo final...")

# Cargar datos de test y el modelo ganador (Polynomial Regression Grado 2)
test = pd.read_csv('data/test/test.csv')
final_model = joblib.load('models/final_model.pkl')
scaler = joblib.load('models/scaler.pkl')
poly = joblib.load('models/poly.pkl')

# 2. Preparar variables de test
features = [
    'grid_limpio', 'round', 'edad_piloto', 'presupuesto_anual_M',
    'media_puntos_piloto_5', 'media_puntos_equipo_5',
    'fiabilidad_equipo_10', 'segmento_comercial'
]
X_test = test[features]
y_test = test['rentable']

# Aplicar el mismo escalado y transformación polinómica que en el entrenamiento
X_test_scaled = scaler.transform(X_test)
X_test_poly = poly.transform(X_test_scaled)

# 3. Realizar predicciones con umbral 0.5
pred_continua = final_model.predict(X_test_poly)
predicciones = (pred_continua >= 0.5).astype(int)

# 4. Mostrar metricas de evaluación
print("\nMETRICAS DE EVALUACION ")
print(f"Accuracy: {accuracy_score(y_test, predicciones):.4f}")
print(f"F1-Score: {f1_score(y_test, predicciones):.4f}")

print("\nReporte de Clasificacion:")
print(classification_report(y_test, predicciones, target_names=['No Rentable (0)', 'Rentable (1)']))

print("Matriz de Confusión:")
print(confusion_matrix(y_test, predicciones))

# 5. Resumen de rentabilidad proyectada por escudería
test['prediccion_rentable'] = predicciones
ranking = test.groupby('team_name')[['rentable', 'prediccion_rentable', 'puntos_por_millon']].mean()
print("\n=== RANKING DE RENTABILIDAD POR ESCUDERÍA (TEST) ===")
print(ranking.sort_values('prediccion_rentable', ascending=False).round(3))