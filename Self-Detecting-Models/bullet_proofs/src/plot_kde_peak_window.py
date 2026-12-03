import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde

# Load the CSV files
benign_df = pd.read_csv("perf_counters_benign.csv")
adv_df = pd.read_csv("perf_counters_untargeted_fgsm_0.5.csv")

# Ensure the relevant column exists
assert "cache-misses" in benign_df.columns, "Missing 'cache-misses' in benign file"
assert "cache-misses" in adv_df.columns, "Missing 'cache-misses' in adversarial file"

# Estimate KDEs to find the peak
benign_kde = gaussian_kde(benign_df["cache-misses"])
adv_kde = gaussian_kde(adv_df["cache-misses"])

x_vals = np.linspace(
    min(benign_df["cache-misses"].min(), adv_df["cache-misses"].min()),
    max(benign_df["cache-misses"].max(), adv_df["cache-misses"].max()),
    1000
)

benign_peak = x_vals[np.argmax(benign_kde(x_vals))]
adv_peak = x_vals[np.argmax(adv_kde(x_vals))]

# ±0.75 standard deviation
benign_std = np.std(benign_df["cache-misses"])
adv_std = np.std(adv_df["cache-misses"])



benign_window = 0.4 * benign_std
adv_window = 0.4 * adv_std

# Filter data around the peak
benign_filtered = benign_df[
    (benign_df["cache-misses"] >= benign_peak - benign_window) & 
    (benign_df["cache-misses"] <= benign_peak + benign_window)
]["cache-misses"]

adv_filtered = adv_df[
    (adv_df["cache-misses"] >= adv_peak - adv_window) & 
    (adv_df["cache-misses"] <= adv_peak + adv_window)
]["cache-misses"]

# Print the range for benign and adversarial
print(f"Benign data range: {benign_filtered.min()} to {benign_filtered.max()}")
print(f"Adversarial data range: {adv_filtered.min()} to {adv_filtered.max()}")

# Plot KDE around the peaks
plt.figure(figsize=(14, 6))
sns.kdeplot(benign_filtered, label="Benign", color="blue")
sns.kdeplot(adv_filtered, label="Adversarial", color="orange")

plt.axvline(benign_peak, color="blue", linestyle="--", label=f"Benign Peak")
plt.axvline(adv_peak, color="orange", linestyle="--", label=f"Adversarial Peak")

plt.title("KDE of Cache Misses")
plt.xlabel("Cache Misses")
plt.ylabel("Density")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
