import requests
import pandas as pd
from datetime import date

##The irradiance_proxy column in historical data → stays blank (no past readings).
##Once your ESP32 starts working → you’ll fill it only for new dates going forward.
##Prophet can still be trained perfectly on past temperature, humidity, and GHI.
##Later, when live data arrives, we’ll merge/append that to make future predictions.

# ----------------------------
# USER CONFIGURATION
# ----------------------------
latitude = 18.52      # Pune
longitude = 73.85     # Pune
start_date = "2024-11-01"   # historical start
end_date = date.today().strftime("%Y-%m-%d")

# ----------------------------
# API CALL: Open-Meteo Archive
# ----------------------------
url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude={latitude}&longitude={longitude}"
    f"&start_date={start_date}&end_date={end_date}"
    f"&daily=temperature_2m_max,temperature_2m_min,"
    f"relative_humidity_2m_mean,shortwave_radiation_sum"
    f"&timezone=auto"
)

print("📡 Fetching data from Open-Meteo API...")
response = requests.get(url)
data = response.json()

if "daily" not in data:
    raise Exception("❌ Error fetching data! Check API URL or connection.")

# ----------------------------
# Convert to DataFrame
# ----------------------------
daily = data["daily"]
df = pd.DataFrame({
    "ds": daily["time"],
    "temp_max": daily["temperature_2m_max"],
    "temp_min": daily["temperature_2m_min"],
    "humidity": daily["relative_humidity_2m_mean"],
    "ghi_wh_m2": daily["shortwave_radiation_sum"]
})

# ----------------------------
# Feature Engineering
# ----------------------------
# Average temperature per day
df["temperature"] = (df["temp_max"] + df["temp_min"]) / 2

# Prophet expects: 'ds' (date) and 'y' (target)
df.rename(columns={"ghi_wh_m2": "y"}, inplace=True)

# Add placeholder column for future LDR sensor-derived proxy
df["irradiance_proxy"] = None   # <-- To be replaced later by sensor data

# Final format for Prophet
df = df[["ds", "y", "temperature", "humidity", "irradiance_proxy"]]

# ----------------------------
# Save to CSV
# ----------------------------
output_file = "ghi_with_regressors.csv"
df.to_csv(output_file, index=False)
print(f"✅ Data saved to {output_file}")
print(df.head(10))
