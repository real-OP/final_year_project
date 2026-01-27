import matplotlib.pyplot as plt

# ===============================
# MAE values for each model
# ===============================
models = ["Prophet", "Random Forest", "ARIMA"]
mae_values = [2.44, 1.34, 3.03]

# ===============================
# Plot
# ===============================
plt.figure(figsize=(7, 5))
bars = plt.bar(models, mae_values)

plt.xlabel("Model")
plt.ylabel("Mean Absolute Error (MAE)")
plt.title("MAE Comparison of Forecasting Models")

# Add value labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()
