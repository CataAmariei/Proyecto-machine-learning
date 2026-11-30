import os
import pandas as pd
import numpy as np

print("Iniciando procesamiento de datos...")

# Cargar los archivos originales desde data/raw/
results = pd.read_csv('../data/raw/results.csv')
races = pd.read_csv('../data/raw/races.csv')
drivers = pd.read_csv('../data/raw/drivers.csv')
constructors = pd.read_csv('../data/raw/constructors.csv')

# Seleccionar columnas relevantes y renombrar para evitar duplicados
races_small = races[['raceId', 'year', 'round', 'name', 'date']].rename(columns={'name': 'gp_name'})
drivers_small = drivers[['driverId', 'driverRef', 'dob', 'nationality']]
constructors_small = constructors[['constructorId', 'constructorRef', 'name']].rename(columns={'name': 'team_name'})

# Unir las tablas
df = pd.merge(results, races_small, on='raceId', how='left')
df = pd.merge(df, drivers_small, on='driverId', how='left')
df = pd.merge(df, constructors_small, on='constructorId', how='left')

# Filtrar desde 2014 (era moderna de la F1)
df = df[df['year'] >= 2014].copy()

# Capa financiera: presupuesto anual estimado por escuderia (en millones $)
presupuestos = {
    'mercedes': 145, 'red_bull': 145, 'ferrari': 145, 'mclaren': 140,
    'aston_martin': 135, 'alpine': 135, 'renault': 135, 'racing_point': 120,
    'force_india': 100, 'alphatauri': 115, 'rb': 120, 'toro_rosso': 105,
    'williams': 110, 'alfa': 110, 'sauber': 110, 'haas': 105
}
df['presupuesto_anual_M'] = df['constructorRef'].map(presupuestos).fillna(100)
df['coste_por_carrera_M'] = df['presupuesto_anual_M'] / 22
df['puntos_por_millon'] = df['points'] / df['coste_por_carrera_M']

# Limpieza basica y orden cronologico
df = df.replace('\\N', np.nan)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['year', 'round', 'positionOrder']).reset_index(drop=True)

# 7. Feature Engineering (variables historicas antes de la carrera)
df['grid_limpio'] = df['grid'].replace(0, 20)

df['dob'] = pd.to_datetime(df['dob'])
df['edad_piloto'] = ((df['date'] - df['dob']).dt.days / 365.25).round(1)

df['media_puntos_piloto_5'] = df.groupby('driverId')['points'].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
).fillna(0)

df['media_puntos_equipo_5'] = df.groupby('constructorId')['points'].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean()
).fillna(0)

df['termino_carrera'] = (df['statusId'] == 1).astype(int)
df['fiabilidad_equipo_10'] = df.groupby('constructorId')['termino_carrera'].transform(
    lambda x: x.shift(1).rolling(10, min_periods=1).mean()
).fillna(0.8)

# 8. Variable Objetivo Binaria (1 = Rentable, 0 = No Rentable)
umbral_roi = df['puntos_por_millon'].median()
df['rentable'] = (df['puntos_por_millon'] > umbral_roi).astype(int)

# 9. Guardar datos procesados en data/processed/
os.makedirs('data/processed', exist_ok=True)
df.to_csv('data/processed/02_datos_limpios.csv', index=False)

print(f"Archivo guardado en data/processed/02_datos_limpios.csv ({df.shape} filas).")