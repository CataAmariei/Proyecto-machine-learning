import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

print("Iniciando evaluación final del modelo ganador en Test...")

# Definir rutas desde la raíz del repositorio
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

# 1. Cargar datos de test, metadatos y artefactos del modelo ganador
test = pd.read_csv(DATA_DIR / 'test' / 'test.csv')
final_model = joblib.load(MODELS_DIR / 'final_model.pkl')
scaler = joblib.load(MODELS_DIR / 'scaler.pkl')

with open(MODELS_DIR / 'model_metadata.json', 'r', encoding='utf-8') as f:
    metadata = json.load(f)

modelo_nombre = metadata['winner_model_name']
requiere_escalado = metadata['requires_scaling']
features = metadata['features']

print(f"Modelo cargado: {modelo_nombre} (Escalado requerido: {requiere_escalado})")

# 2. Preparar variables de test
X_test = test[features]
y_test = test['rentable']

X_test_eval = scaler.transform(X_test) if requiere_escalado else X_test

# 3. Realizar predicciones de clase y probabilidades calibradas
predicciones = final_model.predict(X_test_eval)
probabilidades = final_model.predict_proba(X_test_eval)[:, 1]

# 4. Mostrar métricas de evaluación
print("\n=== MÉTRICAS FINALES EN TEST (2023+) ===")
print(f"Accuracy: {accuracy_score(y_test, predicciones):.4f}")
print(f"F1-Score: {f1_score(y_test, predicciones):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, probabilidades):.4f}")

print("\nReporte de Clasificación:")
print(classification_report(y_test, predicciones, target_names=['No Rentable (0)', 'Rentable (1)']))

print("Matriz de Confusión:")
print(confusion_matrix(y_test, predicciones))

# 5. Resumen de rentabilidad proyectada por escudería
test['prediccion_rentable'] = predicciones
test['prob_rentable'] = probabilidades

ranking = test.groupby('team_name')[['rentable', 'prediccion_rentable', 'prob_rentable', 'puntos_por_millon']].mean()
print("\n=== RANKING DE RENTABILIDAD POR ESCUDERÍA (TEST) ===")
print(ranking.sort_values('prob_rentable', ascending=False).round(3))