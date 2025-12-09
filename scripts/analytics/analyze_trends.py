import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, max_error, silhouette_score
from sklearn.preprocessing import StandardScaler
import os

# Конфігурація шляхів
INPUT_FILE = "data/gold/weather_analytics_ready.csv"
FINAL_FILE = "data/gold/weather_analytics_ready.csv" 
REPORT_DIR = "reports"

# Дата початку прогнозування
SPLIT_DATE = "2025-11-21"

# Генерує семантичну назву кластера на основі його центроїдів
def generate_smart_name(row):
    temp = row['temperature']
    humid = row['humidity']
    wind = row['wind_speed']
    rain = row['precipitation']
    cloud = row['cloudcover']

    labels = []

    # 1. Температурний режим
    if temp < -5: t_label = "Deep Freeze"
    elif temp < 0: t_label = "Freezing"
    elif temp < 10: t_label = "Cold"
    elif temp < 18: t_label = "Cool"
    elif temp < 25: t_label = "Warm"
    else: t_label = "Hot"
    labels.append(t_label)

    # 2. Опади та стан неба
    if rain > 0.5: p_label = "Heavy Rain/Snow"
    elif rain > 0.1: p_label = "Rainy"
    elif cloud > 60: p_label = "Cloudy"
    else: p_label = "Clear"
    labels.append(p_label)

    # 3. Вітер (додаємо тільки значні показники)
    if wind > 20: labels.append("Stormy Wind")
    elif wind > 15: labels.append("Breezy")
    
    # 4. Вологість (екстремуми)
    if humid > 90 and rain < 0.1: labels.append("Foggy")
    elif humid < 40: labels.append("Dry")

    return " + ".join(labels)

def run_analysis():
    # Перевірка наявності вхідних даних
    if not os.path.exists(INPUT_FILE):
        print("Помилка: Немає файлу з даними. Спочатку запустіть process_ml.py")
        return

    print("[1] Початок розширеного аналізу")
    
    # 1. Завантаження та підготовка
    df = pd.read_csv(INPUT_FILE)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 2. Розрахунок метрик якості
    # Аналізуємо тільки період, на якому модель не навчалася
    test_df = df[df['timestamp'] >= SPLIT_DATE]
    
    print("Метрики якості прогнозу:")
    if not test_df.empty:
        # Основні метрики
        mae = mean_absolute_error(test_df['temperature'], test_df['predicted_temp'])
        rmse = np.sqrt(mean_squared_error(test_df['temperature'], test_df['predicted_temp']))
        
        # Додаткові метрики для глибшого аналізу
        r2 = r2_score(test_df['temperature'], test_df['predicted_temp'])
        max_err = max_error(test_df['temperature'], test_df['predicted_temp'])
        
        print(f"MAE (Середня абсолютна помилка):       {mae:.2f} °C")
        print(f"RMSE (Середньоквадратичне відхилення): {rmse:.2f} °C")
        print(f"R² (Коефіцієнт детермінації):          {r2:.4f}")
        print(f"Max Error (Максимальне відхилення):    {max_err:.2f} °C")
    else:
        print("Увага: Немає даних для валідації (перевірте SPLIT_DATE).")

    # 3. Неймінг кластерів
    print("[2] Генерація назв кластерів:")
    cluster_cols = ['temperature', 'humidity', 'wind_speed', 'cloudcover', 'precipitation']
    centers = df.groupby('cluster_id')[cluster_cols].mean()
    
    cluster_names = {}
    for cid, row in centers.iterrows():
        name = generate_smart_name(row)
        cluster_names[cid] = name
        # Виводимо в консоль для контролю
        print(f"ID {cid}: {name:<35}")

    df['cluster_name'] = df['cluster_id'].map(cluster_names)
    
    # Оцінка якості кластеризації
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_cols])
    
    # Використовуємо вибірку для прискорення розрахунку
    if len(df) > 10000:
        from sklearn.utils import resample
        X_s, y_s = resample(X_scaled, df['cluster_id'], n_samples=5000, random_state=42)
        sil_score = silhouette_score(X_s, y_s)
    else:
        sil_score = silhouette_score(X_scaled, df['cluster_id'])
    print(f"Silhouette Score: {sil_score:.3f}")

    # Збереження оновленого файлу
    df.to_csv(FINAL_FILE, index=False)
    print(f"[UPDATED] Файл даних оновлено: {FINAL_FILE}")

    # 4. Генерація візуалізацій
    if not os.path.exists(REPORT_DIR):
        os.makedirs(REPORT_DIR)

    print("[3] Побудова графіків")

    # ГРАФІК 1: Кластери (Scatter Plot)
    plt.figure(figsize=(14, 8))
    sns.scatterplot(
        data=df.tail(5000), # Останні 5000 точок для чіткості
        x='temperature', 
        y='humidity', 
        hue='cluster_name', 
        palette='tab10', 
        s=40, alpha=0.7
    )
    plt.title(f'Карта погодних режимів | Silhouette: {sil_score:.2f}')
    plt.xlabel('Температура (°C)')
    plt.ylabel('Вологість (%)')
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/1_clusters_scatter.png")
    print(f"[1/4] Кластери: {REPORT_DIR}/1_clusters_scatter.png")

    # ГРАФІК 2: Валідація (Факт vs Прогноз)
    plt.figure(figsize=(14, 6))
    # Беремо останні 60 днів, щоб було видно перехід
    subset = df.tail(24 * 60) 
    
    plt.plot(subset['timestamp'], subset['temperature'], label='Фактичні дані', color='#1f77b4', linewidth=2, alpha=0.6)
    
    # Малюємо прогноз тільки для тестового періоду
    fc = subset[subset['timestamp'] >= SPLIT_DATE]
    plt.plot(fc['timestamp'], fc['predicted_temp'], label='Прогноз моделі', color='red', linestyle='--', linewidth=2)
    
    # Лінія розділення
    plt.axvline(pd.to_datetime(SPLIT_DATE), color='black', linestyle=':', label='Старт прогнозу')
    
    plt.title(f'Валідація моделі: Історія та Прогноз | MAE: {mae:.2f}°C')
    plt.xlabel('Дата')
    plt.ylabel('Температура (°C)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{REPORT_DIR}/2_forecast_validation.png")
    print(f"[2/4] Валідація: {REPORT_DIR}/2_forecast_validation.png")

    # ГРАФІК 3: Лінія Тренду (Time Series Trend)
    plt.figure(figsize=(14, 6))
    
    # Агрегація по днях для зменшення шуму
    daily = df.set_index('timestamp').resample('D')['temperature'].mean()
    
    plt.plot(daily.index, daily.values, label='Середньодобова T', color='lightgray', alpha=0.8)
    plt.plot(daily.index, daily.rolling(window=30).mean(), label='Тренд (30 днів)', color='red', linewidth=2)
    
    plt.title('Загальний кліматичний тренд (2023-2025)')
    plt.xlabel('Дата')
    plt.ylabel('Температура (°C)')
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(f"{REPORT_DIR}/3_trend_line.png")
    print(f"[3/4] Тренд: {REPORT_DIR}/3_trend_line.png")

    # ГРАФІК 4: Теплова карта (Heatmap)
    plt.figure(figsize=(10, 6))
    
    # Створення зведеної таблиці
    pivot = df.pivot_table(values='temperature', index='month', columns='year', aggfunc='mean')
    
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="coolwarm", linewidths=.5)
    plt.title('Матриця середніх температур (Heatmap)')
    plt.ylabel('Місяць')
    plt.xlabel('Рік')
    plt.savefig(f"{REPORT_DIR}/4_heatmap.png")
    print(f"[4/4] Heatmap: {REPORT_DIR}/4_heatmap.png")

    print(f"[SUCCESS] Дані збережено в {REPORT_DIR}")

if __name__ == "__main__":
    run_analysis()