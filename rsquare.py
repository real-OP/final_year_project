import matplotlib.pyplot as plt

# ===============================
# R² values for each model
# ===============================
models = ["ARIMA", "Random Forest", "Prophet"]
r2_values = [-2.302, 0.100, -0.991]

# ===============================
# Plot
# ===============================
plt.figure(figsize=(7, 5))
bars = plt.bar(models, r2_values)

plt.axhline(0)  # Reference line for zero R²

plt.xlabel("Model")
plt.ylabel("R² Score")
plt.title("R² Comparison of Forecasting Models")

# Add value labels
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.3f}",
        ha="center",
        va="bottom" if height >= 0 else "top"
    )

plt.tight_layout()
plt.show()
