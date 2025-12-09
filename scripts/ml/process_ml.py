import dask.dataframe as dd
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

# Конфігурація шляхів
TRAIN_FILE = "data/silver/train_dataset.csv"
NEW_DATA_FILE = "data/silver/new_data_for_forecast.csv"
OUTPUT_FILE = "data/gold/weather_analytics_ready.csv"

def run_ml_core():
    # 1. Завантаження даних
    print(f"[1] Завантаження даних")
    
    # Використовуємо Dask для читання файлів 
    ddf_train = dd.read_csv(TRAIN_FILE)
    ddf_new = dd.read_csv(NEW_DATA_FILE)
    
    # Матеріалізація даних (Lazy Evaluation -> Compute)
    # Перетворення Dask DF в Pandas DF для обробки в пам'яті
    train_df = ddf_train.compute()
    new_df = ddf_new.compute()
    
    # Приведення типів даних після матеріалізації
    train_df['timestamp'] = pd.to_datetime(train_df['timestamp'])
    new_df['timestamp'] = pd.to_datetime(new_df['timestamp'])

    # 2. Навчання моделі
    print("[2] Навчання моделі")

    # Визначення ознак (Features) та цільової змінної (Target)
    features = ['temp_lag_1', 'temp_lag_24', 'humidity', 'wind_speed', 'cloudcover', 'precipitation']
    target = 'temperature'

    # Ініціалізація та тренування регресійної моделі
    model = LinearRegression()
    model.fit(train_df[features], train_df[target])
    
    # 3. Прогнозування
    print("[3] Прогнозування")

    # Генерація прогнозу для тестового набору
    new_df['predicted_temp'] = model.predict(new_df[features])

    # Для історичних даних заповнюємо прогноз фактичними даними
    train_df['predicted_temp'] = train_df['temperature']
    
    # 4. Кластеризація
    print("[4] Виконання кластеризації (K-Means)")

    # Об'єднуємо для кластеризації
    full_df = pd.concat([train_df, new_df]).sort_values('timestamp')
    
    # Ознаки для кластеризації
    cluster_features = ['temperature', 'humidity', 'wind_speed', 'cloudcover', 'precipitation']

    # Кластеризація методом K-Means
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(full_df[cluster_features])

    # Шукаємо 5 кластерів
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
    full_df['cluster_id'] = kmeans.fit_predict(X_scaled)
    
    # Збереження результату в шар Gold
    if not os.path.exists('data/gold'):
        os.makedirs('data/gold')
    full_df.to_csv(OUTPUT_FILE, index=False)
    print(f"[SUCCESS] Результат: {OUTPUT_FILE}")

if __name__ == "__main__":
    run_ml_core()