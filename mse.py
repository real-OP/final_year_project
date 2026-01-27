import matplotlib.pyplot as plt

# ===============================
# MSE values for each model
# ===============================
models = ["Random Forest", "Prophet", "ARIMA"]
mse_values = [3.59, 7.94, 13.17]

# ===============================
# Plot
# ===============================
plt.figure(figsize=(7, 5))
bars = plt.bar(models, mse_values)

plt.xlabel("Model")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("MSE Comparison of Forecasting Models")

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
