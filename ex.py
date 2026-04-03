import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("power.csv")

print("Columns:", df.columns)
print("Total rows:", len(df))

# -------------------------------
# HANDLE DATETIME
# -------------------------------
datetime_col = None

for col in df.columns:
    if 'date' in col.lower() or 'time' in col.lower():
        datetime_col = col
        break

if datetime_col:
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors='coerce')
    df.set_index(datetime_col, inplace=True)
else:
    df.index = pd.date_range(start='2023-01-01', periods=len(df), freq='D')

# -------------------------------
# HANDLE CONSUMPTION
# -------------------------------
consumption_col = None

for col in df.columns:
    if 'power' in col.lower() or 'consumption' in col.lower():
        consumption_col = col
        break

if consumption_col:
    df[consumption_col] = pd.to_numeric(df[consumption_col], errors='coerce')
    df.rename(columns={consumption_col: 'Consumption'}, inplace=True)
else:
    df['Consumption'] = df.select_dtypes(include=np.number).iloc[:, 0]

df = df.dropna()

print("\nCleaned Data Preview:")
print(df[['Consumption']].head())

# -------------------------------
# ⚠️ IMPORTANT FIX (NO FLAT GRAPH)
# -------------------------------
# Only resample if dataset is very large
if len(df) > 1000:
    df = df.resample('D').mean()

# -------------------------------
# VISUALIZATION
# -------------------------------
plt.figure()
plt.plot(df['Consumption'])
plt.title("Electricity Consumption Over Time")
plt.xlabel("Date")
plt.ylabel("Consumption")
plt.show()

# -------------------------------
# MOVING AVERAGE (FIXED WINDOW)
# -------------------------------
df['Moving_Avg'] = df['Consumption'].rolling(window=3).mean()

plt.figure()
plt.plot(df['Consumption'], label='Original')
plt.plot(df['Moving_Avg'], label='Moving Avg (3 days)')
plt.legend()
plt.title("Moving Average")
plt.show()

# -------------------------------
# TREND ANALYSIS
# -------------------------------
df['Trend'] = np.arange(len(df))

coeff = np.polyfit(df['Trend'], df['Consumption'], 1)
trend_line = np.poly1d(coeff)

df['Trend_Line'] = trend_line(df['Trend'])

plt.figure()
plt.plot(df['Consumption'], label='Actual')
plt.plot(df['Trend_Line'], '--', label='Trend')
plt.legend()
plt.title("Trend Analysis")
plt.show()

# -------------------------------
# FORECASTING
# -------------------------------
future_days = 10

future_index = np.arange(len(df), len(df) + future_days)
future_values = trend_line(future_index)

print("\n🔮 Predicted Next 10 Days:")
print(future_values)

# -------------------------------
# FORECAST PLOT
# -------------------------------
plt.figure()
plt.plot(df['Consumption'], label='Actual')
plt.plot(range(len(df), len(df)+future_days), future_values, '--', label='Forecast')
plt.legend()
plt.title("Electricity Forecast")
plt.show()