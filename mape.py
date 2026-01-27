import matplotlib.pyplot as plt

# ===============================
# MAPE values for each model
# ===============================
models = ["Random Forest", "Prophet", "ARIMA"]
mape_values = [8.29, 15.01, 19.19]

# ===============================
# Plot
# ===============================
plt.figure(figsize=(7, 5))
bars = plt.bar(models, mape_values)

plt.xlabel("Model")
plt.ylabel("Mean Absolute Percentage Error (MAPE)")
plt.title("MAPE Comparison of Forecasting Models")

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()
