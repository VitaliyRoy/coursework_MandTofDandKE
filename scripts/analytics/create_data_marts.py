import dask.dataframe as dd
import os

# Конфігурація шляхів
INPUT_FILE = "data/gold/weather_analytics_ready.csv"
MART_DIR = "data/gold/data_marts"

def create_marts_dask():
    # Перевірка наявності вхідних даних
    if not os.path.exists(INPUT_FILE):
        print("Помилка: Немає вхідного файлу.")
        return

    print("[1] Генерація вітрин даних:")
    
    if not os.path.exists(MART_DIR):
        os.makedirs(MART_DIR)

    # 1. Завантаження даних через Dask
    ddf = dd.read_csv(INPUT_FILE)
    
    # Конвертація часу
    ddf['timestamp'] = dd.to_datetime(ddf['timestamp'])
    
    # Встановлюємо timestamp як індекс (для віконних функцій (rolling, diff)
    # Dask вимагає відсортованого індексу)
    ddf = ddf.set_index('timestamp', sorted=True)

    # ЗАПИТ 1: Топ-30 найспекотніших днів (nlargest)
    print("[1/5] Top 30 Hottest Days...")
    
    # Групуємо по даті (індекс) -> беремо макс -> шукаємо 30 найбільших
    daily_max = ddf['temperature'].resample('D').max()
    
    top_30 = daily_max.nlargest(30)
    
    # Матеріалізація результату
    mart_1 = top_30.compute().reset_index()
    mart_1.columns = ['date', 'max_temperature']
    
    mart_1.to_csv(f"{MART_DIR}/mart_top30_hottest.csv", index=False)

    # ЗАПИТ 2: Сезонна статистика (GroupBy & Aggregations)
    # Стандартна агрегація Big Data
    print("[2/5] Season Stats...")
    
    mart_2_lazy = ddf.groupby(['year', 'season']).agg({
        'temperature': 'mean',
        'humidity': 'mean',
        'precipitation': 'sum',
        'wind_speed': 'max'
    })
    
    # Compute перетворює результат у Pandas DataFrame
    mart_2 = mart_2_lazy.compute().reset_index()
    
    mart_2.to_csv(f"{MART_DIR}/mart_season_stats.csv", index=False)

    # ЗАПИТ 3: Віконні функції (Rolling & Diff) у Dask
    print("[3/5] Temperature Stability (Window Functions)...")
    
    # 1. Rolling Window (Ковзне середнє)
    # Dask рахує це, обмінюючись даними між партиціями
    rolling_avg = ddf['temperature'].rolling(window=24).mean()
    
    # 2. Diff (Lag)
    # Різниця з попереднім значенням
    temp_diff = ddf['temperature'].diff()
    
    # 3. Volatility (Std Dev)
    volatility = ddf['temperature'].rolling(window=24).std()
    
    # Збираємо новий DataFrame
    mart_3_lazy = dd.concat([
        ddf['temperature'],
        rolling_avg.rename('rolling_avg_24h'),
        temp_diff.rename('temp_change_1h'),
        volatility.rename('volatility_24h')
    ], axis=1)
    
    # Прибираємо NaN (перші 24 години)
    mart_3_lazy = mart_3_lazy.dropna()
    
    # Compute
    mart_3 = mart_3_lazy.compute().reset_index()
    
    mart_3.to_csv(f"{MART_DIR}/mart_temp_stability.csv", index=False)

    # ЗАПИТ 4: Профіль кластерів
    print("[4/5] Cluster Profiles...")
    
    mart_4_lazy = ddf.groupby('cluster_name').agg({
        'temperature': ['mean', 'min', 'max'],
        'humidity': 'mean',
        'wind_speed': 'mean',
        'precipitation': 'mean',
        'cluster_id': 'count' # count працює на будь-якій колонці
    })
    
    mart_4 = mart_4_lazy.compute().reset_index()
    
    # Виправляємо мульти-індекс колонок після агрегації
    mart_4.columns = ['cluster_name', 'avg_temp', 'min_temp', 'max_temp', 'avg_humid', 'avg_wind', 'avg_rain', 'hours_count']
    mart_4 = mart_4.sort_values('avg_temp')
    
    mart_4.to_csv(f"{MART_DIR}/mart_cluster_profiles.csv", index=False)

    # ЗАПИТ 5: Фільтрація та Агрегація (Wind Energy)
    print("[5/5] Wind Energy Potential...")
    
    # Фільтрація в Dask
    windy_ddf = ddf[ddf['wind_speed'] > 15]
    
    mart_5_lazy = windy_ddf.groupby(['year', 'month']).agg({
        'wind_speed': 'mean',
        'cluster_id': 'count' # count
    })
    
    mart_5 = mart_5_lazy.compute().reset_index()
    mart_5.columns = ['year', 'month', 'avg_wind_speed', 'generation_hours']
    
    mart_5.to_csv(f"{MART_DIR}/mart_wind_energy.csv", index=False)

    print(f"[SUCCESS] Всі 5 вітрин створено. Папка: {MART_DIR}")

if __name__ == "__main__":
    create_marts_dask()