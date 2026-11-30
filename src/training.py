import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score

print("Iniciando entrenamiento de modelos...")

# 1. Cargar datos procesados
df = pd.read_csv('data/processed/02_datos_limpios.csv')

# 2. División temporal en Train y Test
train = df[df['year'] <= 2022].copy()
test = df[df['year'] >= 2023].copy()

# 3. Modelo No Supervisado: K-Means Clustering (Segmentación Comercial)
cols_cluster = ['presupuesto_anual_M', 'media_puntos_equipo_5', 'fiabilidad_equipo_10']
scaler_cluster = StandardScaler()
X_train_cluster = scaler_cluster.fit_transform(train[cols_cluster])
X_test_cluster = scaler_cluster.transform(test[cols_cluster])

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
train['segmento_comercial'] = kmeans.fit_predict(X_train_cluster)
test['segmento_comercial'] = kmeans.predict(X_test_cluster)

# 4. Guardar los datasets de train y test en sus carpetas
os.makedirs('data/train', exist_ok=True)
os.makedirs('data/test', exist_ok=True)
train.to_csv('data/train/train.csv', index=False)
test.to_csv('data/test/test.csv', index=False)
print("Datasets guardados en data/train/train.csv y data/test/test.csv")

# 5. Preparar variables X e y
features = [
    'grid_limpio', 'round', 'edad_piloto', 'presupuesto_anual_M',
    'media_puntos_piloto_5', 'media_puntos_equipo_5',
    'fiabilidad_equipo_10', 'segmento_comercial'
]
target = 'rentable'

X_train = train[features]
y_train = train[target]
X_test = test[features]
y_test = test[target]

# Escalado para modelos lineales y logísticos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Entrenamiento de los 5 modelos supervisados
# Modelo 1: Linear Regression (umbral 0.5)
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
pred_lr = (lr.predict(X_test_scaled) >= 0.5).astype(int)
print(f"1. Linear Regression -> Accuracy: {accuracy_score(y_test, pred_lr):.4f} | F1: {f1_score(y_test, pred_lr):.4f}")

# Modelo 2: Polynomial Regression Grado 2 (umbral 0.5)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_lr = LinearRegression()
poly_lr.fit(X_train_poly, y_train)
pred_poly = (poly_lr.predict(X_test_poly) >= 0.5).astype(int)
print(f"2. Polynomial Regression -> Accuracy: {accuracy_score(y_test, pred_poly):.4f} | F1: {f1_score(y_test, pred_poly):.4f}")

# Modelo 3: Logistic Regression (GridSearchCV)
grid_log = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), {'C': [0.01, 0.1, 1, 10]}, cv=5, scoring='f1')
grid_log.fit(X_train_scaled, y_train)
best_log = grid_log.best_estimator_
pred_log = best_log.predict(X_test_scaled)
print(f"3. Logistic Regression -> Accuracy: {accuracy_score(y_test, pred_log):.4f} | F1: {f1_score(y_test, pred_log):.4f}")

# Modelo 4: Decision Tree (GridSearchCV)
param_dt = {'max_depth': list((3, 5, 8, 12)), 'min_samples_split': list((2, 10, 20))}
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), param_dt, cv=5, scoring='f1')
grid_dt.fit(X_train, y_train)
best_dt = grid_dt.best_estimator_
pred_dt = best_dt.predict(X_test)
print(f"4. Decision Tree -> Accuracy: {accuracy_score(y_test, pred_dt):.4f} | F1: {f1_score(y_test, pred_dt):.4f}")

# Modelo 5: Random Forest (GridSearchCV)
param_rf = {'n_estimators': list((50, 100, 150)), 'max_depth': list((5, 8, 12)), 'min_samples_leaf': list((2, 5, 10))}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_rf, cv=5, scoring='f1', n_jobs=-1)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_
pred_rf = best_rf.predict(X_test)
print(f"5. Random Forest -> Accuracy: {accuracy_score(y_test, pred_rf):.4f} | F1: {f1_score(y_test, pred_rf):.4f}")

# 7. Guardar todos los modelos en models/
os.makedirs('models', exist_ok=True)
joblib.dump(lr, 'models/trained_model_1.pkl')
joblib.dump(poly_lr, 'models/trained_model_2.pkl')
joblib.dump(best_log, 'models/trained_model_3.pkl')
joblib.dump(best_dt, 'models/trained_model_4.pkl')
joblib.dump(best_rf, 'models/trained_model_5.pkl')
joblib.dump(kmeans, 'models/trained_model_6.pkl')

# Guardamos el modelo ganador (Polynomial Regression Grado 2) y sus transformadores
joblib.dump(poly_lr, 'models/final_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(poly, 'models/poly.pkl')
joblib.dump(scaler_cluster, 'models/scaler_cluster.pkl')

print("\n¡Todos los modelos guardados con éxito en la carpeta models/!")python src/evaluation.py