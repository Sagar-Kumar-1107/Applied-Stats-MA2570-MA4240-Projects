import pandas as pd
from scipy.stats import ttest_1samp

data = pd.read_csv("job_salary_prediction_dataset.csv")
sample = data.sample(n=200, random_state=42)
salary = sample["salary"]

mu0 = 150000

t_stat, p_value = ttest_1samp(salary, mu0)

print("Sample size:", len(salary))
print("Mean salary:", salary.mean())
print("t-statistic:", t_stat)
print("p-value:", p_value)

alpha = 0.05

if p_value < alpha:
    print("Reject H0: Mean salary is significantly different")
else:
    print("Fail to reject H0: Mean salary is not significantly different")