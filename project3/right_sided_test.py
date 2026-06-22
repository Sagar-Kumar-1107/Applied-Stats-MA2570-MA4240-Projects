import pandas as pd
from scipy.stats import ttest_1samp

data = pd.read_csv("Bank_Churn.csv")

sample = data.sample(n=200, random_state=42)

balance = sample["Balance"]

mu0 = 75000

t_stat, p_value_two = ttest_1samp(balance, mu0)

p_value_right = p_value_two / 2

if t_stat < 0:
    p_value_right = 1 - p_value_right

print("Sample size:", len(balance))
print("Mean balance:", balance.mean())
print("t-statistic:", t_stat)
print("Right-tailed p-value:", p_value_right)

alpha = 0.05

if p_value_right < alpha:
    print("Reject H0: Mean balance is significantly greater")
else:
    print("Fail to reject H0: Mean balance is not significantly greater")