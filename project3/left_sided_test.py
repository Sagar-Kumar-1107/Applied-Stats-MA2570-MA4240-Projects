import pandas as pd
from scipy.stats import ttest_1samp


data = pd.read_csv("mobile_battery.csv")
sample = data.sample(n=200, random_state=42)
battery = sample["battery_power"]


mu0 = 1200

t_stat, p_value_two = ttest_1samp(battery, mu0)

p_value_left = p_value_two / 2


if t_stat > 0:
    p_value_left = 1 - p_value_left

print("Sample size:", len(battery))
print("Mean battery power:", battery.mean())
print("t-statistic:", t_stat)
print("Left-tailed p-value:", p_value_left)

alpha = 0.05

if p_value_left < alpha:
    print("Reject H0: Mean battery power is significantly less")
else:
    print("Fail to reject H0: Mean battery power is not significantly less")