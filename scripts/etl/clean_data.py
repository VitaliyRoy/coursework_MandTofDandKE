import pandas as pd
import dask.dataframe as dd
import os

# Конфігурація шляхів (Архітектура Data Lake)
INPUT_FILE = "data/bronze/weather_history.csv"
OUTPUT_TRAIN = "data/silver/train_dataset.csv"
OUTPUT_NEW = "data/silver/new_data_for_forecast.csv"

# Дата для розділення на "Історичні дані" та "Нові дані"
SPLIT_DATE = "2025-11-21"

def clean_and_transform():
    if not os.path.exists(INPUT_FILE):
        print(f"Помилка: Не знайдено файл {INPUT_FILE}")
        return

    print("[1] Початок трансформації")
    
    # 1. Завантаження даних через Dask
    # Використовуємо Dask для емуляції роботи з Big Data (створення графу обчислень)
    try:
        ddf = dd.read_csv(INPUT_FILE)
        print(f"[2] Dask DataFrame створено. Кількість партицій: {ddf.npartitions}")
    except Exception as e:
        print(f"Помилка Dask: {e}")
        return

    # 2. Матеріалізація даних
    # Конвертуємо дані в Pandas DataFrame для виконання точних операцій очищення
    df = ddf.compute() 
    print("[3] Дані завантажено та матеріалізовано в пам'ять")
    
    # 3. Базове очищення даних
    # Конвертація timestamp у формат datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Видалення повних дублікатів
    df = df.drop_duplicates()
    
    # Обробка пропущених значень (лінійна інтерполяція)
    if df.isnull().sum().sum() > 0:
        df = df.interpolate(method='linear')
    print("[4] Дані очищено")

    # 4. Feature Engineering
    # Декомпозиція дати
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['day'] = df['timestamp'].dt.day
    df['hour'] = df['timestamp'].dt.hour
    
    # Створення лагових змінних (значення температури у минулому)
    df['temp_lag_1'] = df['temperature'].shift(1)
    df['temp_lag_24'] = df['temperature'].shift(24)
    df = df.dropna()

    # Видалення рядків з NaN, що утворилися після зсуву
    def get_season(month):
        if month in [12, 1, 2]: return 'Winter'
        elif month in [3, 4, 5]: return 'Spring'
        elif month in [6, 7, 8]: return 'Summer'
        else: return 'Autumn'
    
    df['season'] = df['month'].apply(get_season)

    # 5. Фізичне розділення наборів даних
    print(f"[5] Розділення даних по даті: {SPLIT_DATE}")

    # Навчальний набір (історичні дані)
    train_df = df[df['timestamp'] < SPLIT_DATE]
    # Набір для прогнозування (нові дані для валідації)
    new_df = df[df['timestamp'] >= SPLIT_DATE]

    # Збереження результатів у шар Silver
    if not os.path.exists('data/silver'):
        os.makedirs('data/silver')

    train_df.to_csv(OUTPUT_TRAIN, index=False)
    new_df.to_csv(OUTPUT_NEW, index=False)
    
    print(f"[SUCCESS] Файли розділено та збережено")

if __name__ == "__main__":
    clean_and_transform()