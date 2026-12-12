from pathlib import Path
import pandas as pd
import numpy as np

print("Iniciando procesamiento de datos...")

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

results = pd.read_csv(RAW_DIR / 'results.csv')
races = pd.read_csv(RAW_DIR / 'races.csv')
drivers = pd.read_csv(RAW_DIR / 'drivers.csv')
constructors = pd.read_csv(RAW_DIR / 'constructors.csv')

races_small = races[['raceId', 'year', 'round', 'name', 'date']].rename(columns={'name': 'gp_name'})
drivers_small = drivers[['driverId', 'driverRef', 'dob', 'nationality']]
constructors_small = constructors[['constructorId', 'constructorRef', 'name']].rename(columns={'name': 'team_name'})

df = pd.merge(results, races_small, on='raceId', how='left')
df = pd.merge(df, drivers_small, on='driverId', how='left')
df = pd.merge(df, constructors_small, on='constructorId', how='left')

df = df[df['year'] >= 2014].copy()

presupuestos = {
    'mercedes': 145, 'red_bull': 145, 'ferrari': 145, 'mclaren': 140,
    'aston_martin': 135, 'alpine': 135, 'renault': 135, 'racing_point': 120,
    'force_india': 100, 'alphatauri': 115, 'rb': 120, 'toro_rosso': 105,
    'williams': 110, 'alfa': 110, 'sauber': 110, 'haas': 105
}
CARRERAS_TEMPORADA = 22
PRESUPUESTO_DEFAULT = 100

df['presupuesto_anual_M'] = df['constructorRef'].map(presupuestos).fillna(PRESUPUESTO_DEFAULT)
df['coste_por_carrera_M'] = df['presupuesto_anual_M'] / CARRERAS_TEMPORADA
df['puntos_por_millon'] = df['points'] / df['coste_por_carrera_M']

df = df.replace('\\N', np.nan)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['year', 'round', 'positionOrder']).reset_index(drop=True)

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

# Partición temporal y creación del Target SIN DATA LEAKAGE
df['split'] = np.where(df['year'] <= 2021, 'train',
              np.where(df['year'] == 2022, 'val', 'test'))

umbral_roi_train = df.loc[df['split'] == 'train', 'puntos_por_millon'].median()
print(f"Umbral ROI (mediana calculada solo en Train <= 2021): {umbral_roi_train:.4f} pts/M$")

df['rentable'] = (df['puntos_por_millon'] > umbral_roi_train).astype(int)

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
output_file = PROCESSED_DIR / '02_datos_limpios.csv'
df.to_csv(output_file, index=False)

print(f"Archivo guardado correctamente en {output_file} ({df.shape[0]} filas).")