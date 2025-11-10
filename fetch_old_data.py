import requests
import pandas as pd
from datetime import datetime

# --- User settings ---
latitude = 12.9716
longitude = 77.5946
start_date = "2023-01-01"
end_date = "2024-01-01"

# Choose which variable to train Prophet on
target_variable = "temperature_2m"   # or "solar_radiation" if available

# --- API call ---
url = (
    "https://archive-api.open-meteo.com/v1/archive"
    f"?latitude={latitude}&longitude={longitude}"
    f"&start_date={start_date}&end_date={end_date}"
    f"&hourly={target_variable}"
)
print("Fetching data from:", url)
response = requests.get(url)
data = response.json()

# --- Parse response ---
timestamps = data["hourly"]["time"]
values = data["hourly"][target_variable]

# --- Create DataFrame ---
df = pd.DataFrame({
    "ds": pd.to_datetime(timestamps),  # Prophet expects datetime column 'ds'
    "y": values                        # Prophet expects target column 'y'
})

# --- Save to CSV ---
output_filename = f"historic_{target_variable}.csv"
df.to_csv(output_filename, index=False)
print(f"✅ Saved {len(df)} records to '{output_filename}'")
print(df.head())
