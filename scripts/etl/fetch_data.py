import requests
import pandas as pd
import json

# Конфігурація
OUTPUT_FILE = "data/bronze/weather_history.csv"
# Координати Києва
LAT = 50.4501
LON = 30.5234
# Період
START_DATE = "2023-01-01"
END_DATE = "2025-12-04"

def fetch_data():
    url = "https://archive-api.open-meteo.com/v1/archive"
    
    # Запитуємо розширений набір параметрів для ML та кластеризації
    params = {
        "latitude": LAT,
        "longitude": LON,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
                   "weather_code", "cloudcover", "precipitation"],
        "timezone": "auto"
    }

    try:
        print(f"[1] Запит даних з {START_DATE} по {END_DATE}...")
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Отримання погодинних даних
        hourly = data['hourly']

        # Перегляд отриманих даних
        # Створюємо копію словника, де кожен список обрізаний до 3 елементів
        preview_data = {key: value[:3] for key, value in hourly.items()}
        
        print("[2] Перші 3 записи (Raw JSON format):")
        # indent=4 робить гарні відступи
        print(json.dumps(preview_data, indent=4)) 
        
        # Створення DataFrame
        df = pd.DataFrame({
            'timestamp': hourly['time'],
            'temperature': hourly['temperature_2m'],
            'humidity': hourly['relative_humidity_2m'],
            'wind_speed': hourly['wind_speed_10m'],
            'cloudcover': hourly['cloudcover'],
            'precipitation': hourly['precipitation'],
            'weather_code': hourly['weather_code']
        })
        
        # Збереження в шар Bronze
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"Розмір датасету: {df.shape}")
        print(f"[SUCCESS] Дані збережено в {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"[ERROR] Помилка отримання даних: {e}")

if __name__ == "__main__":
    fetch_data()