import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


dataset = pd.read_csv("Bank_Churn.csv")

credit_score = dataset["CreditScore"]


n = len(credit_score)
mean = np.mean(credit_score)
std = np.std(credit_score, ddof=1)  # ddof is degree of freedom we have to reduced for 
# calculate standard deviation which is one here

confidence = 0.95


standard_error = std / np.sqrt(n)

t_critical = t.ppf((1 + confidence) / 2, df=n - 1)

margin_error = t_critical * standard_error

lower_bound = mean - margin_error
upper_bound = mean + margin_error

print("Sample size:", n)
print("Sample mean:", round(mean, 2))
print("Sample standard deviation:", round(std, 2))
print("Standard error:", round(standard_error, 2))
print("t critical value:", round(t_critical, 4))

print("\n95% Confidence Interval for Mean Credit Score:")
print("Lower bound:", round(lower_bound, 2))
print("Upper bound:", round(upper_bound, 2))

plt.hist(credit_score, bins=30, edgecolor="black")

plt.title("Distribution of Credit Scores")
plt.xlabel("Credit Score")
plt.ylabel("Frequency")

plt.show()