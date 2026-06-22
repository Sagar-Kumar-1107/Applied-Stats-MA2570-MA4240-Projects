import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

dataset = pd.read_csv('mobile_battery.csv')
battery_power = dataset['battery_power']

m1 = np.mean(battery_power)
mu_mom = m1

m2 = np.mean(battery_power**2)


variance_mom = m2 - (m1**2)
sigma_mom = np.sqrt(variance_mom)

print("Sample size:", len(battery_power))
print(f"First Sample Moment (M1): {m1:.2f}")
print(f"Second Sample Moment (M2): {m2:.2f}")
print(f"MOM Estimate for Mean (mu): {mu_mom:.2f}")
print(f"MOM Estimate for Std Dev (sigma): {sigma_mom:.2f}")


plt.figure(figsize=(10, 6))
plt.hist(battery_power, bins=30, density=True, alpha=0.6, color='seagreen', edgecolor='black', label='Battery Data')


x = np.linspace(battery_power.min(), battery_power.max(), 100)
plt.plot(x, norm.pdf(x, mu_mom, sigma_mom), 'r-', lw=2, label=rf'MOM Fit ($\mu={mu_mom:.2f}, \sigma={sigma_mom:.2f}$)')

plt.title("Method of Moments (MOM) Point Estimation")
plt.xlabel("Battery Power")
plt.ylabel("Density")
plt.legend()
plt.show()