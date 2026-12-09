import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

print("Iniciando entrenamiento de modelos de clasificación...")

ROOT_DIR = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

df = pd.read_csv(DATA_DIR / 'processed' / '02_datos_limpios.csv')

train = df[df['split'] == 'train'].copy()
val = df[df['split'] == 'val'].copy()
test = df[df['split'] == 'test'].copy()

# 1. K-Means Clustering (Segmentación Comercial)
cols_cluster = ['presupuesto_anual_M', 'media_puntos_equipo_5', 'fiabilidad_equipo_10']
scaler_cluster = StandardScaler()
X_train_cluster = scaler_cluster.fit_transform(train[cols_cluster])
X_val_cluster = scaler_cluster.transform(val[cols_cluster])
X_test_cluster = scaler_cluster.transform(test[cols_cluster])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train['segmento_comercial'] = kmeans.fit_predict(X_train_cluster)
val['segmento_comercial'] = kmeans.predict(X_val_cluster)
test['segmento_comercial'] = kmeans.predict(X_test_cluster)

for folder in ['train', 'val', 'test']:
    (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)

train.to_csv(DATA_DIR / 'train' / 'train.csv', index=False)
val.to_csv(DATA_DIR / 'val' / 'val.csv', index=False)
test.to_csv(DATA_DIR / 'test' / 'test.csv', index=False)

# 2. Preparar variables X e y
features = [
    'grid_limpio', 'round', 'edad_piloto', 'presupuesto_anual_M',
    'media_puntos_piloto_5', 'media_puntos_equipo_5',
    'fiabilidad_equipo_10', 'segmento_comercial'
]
target = 'rentable'

X_train, y_train = train[features], train[target]
X_val, y_val = val[features], val[target]
X_test, y_test = test[features], test[target]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

modelos_candidatos = {}

# Modelo 1: KNN
param_knn = {'n_neighbors': list((3, 5, 7, 11, 15)), 'weights': ['uniform', 'distance']}
grid_knn = GridSearchCV(KNeighborsClassifier(), param_knn, cv=5, scoring='f1')
grid_knn.fit(X_train_scaled, y_train)
modelos_candidatos['KNN'] = {'model': grid_knn.best_estimator_, 'use_scaled': True}

# Modelo 2: Logistic Regression
grid_log = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), {'C': [0.01, 0.1, 1, 10]}, cv=5, scoring='f1')
grid_log.fit(X_train_scaled, y_train)
modelos_candidatos['Logistic_Regression'] = {'model': grid_log.best_estimator_, 'use_scaled': True}

# Modelo 3: Decision Tree
param_dt = {'max_depth': list((3, 5, 8, 12)), 'min_samples_split': list((2, 10, 20))}
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), param_dt, cv=5, scoring='f1')
grid_dt.fit(X_train, y_train)
modelos_candidatos['Decision_Tree'] = {'model': grid_dt.best_estimator_, 'use_scaled': False}

# Modelo 4: Random Forest
param_rf = {'n_estimators': list((50, 100, 150)), 'max_depth': list((5, 8, 12)), 'min_samples_leaf': list((2, 5, 10))}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_rf, cv=5, scoring='f1', n_jobs=-1)
grid_rf.fit(X_train, y_train)
modelos_candidatos['Random_Forest'] = {'model': grid_rf.best_estimator_, 'use_scaled': False}

# 3. Selección en VALIDACIÓN (2022)
print("\n--- RESULTADOS EN VALIDACIÓN (Selección de Modelo) ---")
mejor_nombre = None
mejor_f1_val = -1

for nombre, info in modelos_candidatos.items():
    modelo = info['model']
    X_v = X_val_scaled if info['use_scaled'] else X_val
    preds = modelo.predict(X_v)
    probs = modelo.predict_proba(X_v)[:, 1]
    acc, f1, auc = accuracy_score(y_val, preds), f1_score(y_val, preds), roc_auc_score(y_val, probs)
    print(f"{nombre:20s} -> Accuracy: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
    if f1 > mejor_f1_val:
        mejor_f1_val = f1
        mejor_nombre = nombre

# 4. Evaluación ÚNICA en TEST (2023+)
ganador_info = modelos_candidatos[mejor_nombre]
modelo_final = ganador_info['model']
requiere_escalado = ganador_info['use_scaled']

X_t = X_test_scaled if requiere_escalado else X_test
preds_test = modelo_final.predict(X_t)
probs_test = modelo_final.predict_proba(X_t)[:, 1]

print(f"\n=======================================================")
print(f"MODELO GANADOR (elegido por F1 en Validación): {mejor_nombre}")
print(f"=======================================================")
print(f"EVALUACIÓN FINAL EN TEST (2023+):")
print(f"Accuracy: {accuracy_score(y_test, preds_test):.4f}")
print(f"F1-Score: {f1_score(y_test, preds_test):.4f}")
print(f"ROC-AUC:  {roc_auc_score(y_test, probs_test):.4f}")
print("\nReporte de Clasificación en Test:\n", classification_report(y_test, preds_test))

# 5. Guardar modelos y metadatos
MODELS_DIR.mkdir(parents=True, exist_ok=True)
for idx, (nombre, info) in enumerate(modelos_candidatos.items(), 1):
    joblib.dump(info['model'], MODELS_DIR / f'trained_model_{idx}_{nombre.lower()}.pkl')

joblib.dump(kmeans, MODELS_DIR / 'kmeans_cluster.pkl')
joblib.dump(scaler_cluster, MODELS_DIR / 'scaler_cluster.pkl')
joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
joblib.dump(modelo_final, MODELS_DIR / 'final_model.pkl')

metadata = {
    'winner_model_name': mejor_nombre,
    'requires_scaling': requiere_escalado,
    'features': features,
    'val_f1': round(mejor_f1_val, 4),
    'test_f1': round(f1_score(y_test, preds_test), 4),
    'test_accuracy': round(accuracy_score(y_test, preds_test), 4),
    'test_roc_auc': round(roc_auc_score(y_test, probs_test), 4)
}
with open(MODELS_DIR / 'model_metadata.json', 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=4)

print("\n¡Entrenamiento finalizado! Modelo ganador y metadatos guardados en models/.")