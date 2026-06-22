import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

dataset = pd.read_csv('Bank_Churn.csv')

credit_score = dataset['CreditScore']

population_mean = np.mean(credit_score)
population_std = np.std(credit_score)
print("Population size ", len(credit_score))
print("Population mean : ",population_mean)
print("Population Standard Deviation" , population_std)

num_samples = 500
sample_size = 50

sample_means = []

for i in range(num_samples):
    sample = credit_score.sample(
        n=sample_size,
        replace=True  
    )
    mean = sample.mean()
    sample_means.append(mean)

sample_means = np.array(sample_means)

print("Number of samples:", num_samples)
print("Sample size:", sample_size)
print("Mean of sample means:", sample_means.mean())
print("Standard deviation of sample means:", sample_means.std())
print("\n")

sample = np.random.choice(credit_score,size=sample_size)
m1 = np.mean(sample)
mu_mom = m1
m2 = np.mean(sample**2)
variance_mom = m2 - (m1**2)
sigma_mom = np.sqrt(variance_mom)

print("Sample size:", len(sample))
print(f"First Sample Moment (M1): {m1:.2f}")
print(f"Second Sample Moment (M2): {m2:.2f}")
print(f"MOM Estimate for Mean (mu): {mu_mom:.2f}")
print(f"MOM Estimate for Std Dev (sigma): {sigma_mom:.2f}")
print("\n")

n = len(sample)
mean = np.mean(sample)
std = np.std(sample, ddof=1)  # ddof is degree of freedom we have to reduced for 
# calculate standard deviation which is one here
confidence = 0.95
standard_error = std / np.sqrt(n)
t_critical = t.ppf((1 + confidence) / 2, df=n - 1)
margin_error = t_critical * standard_error
lower_bound = mean - margin_error
upper_bound = mean + margin_error

print("Sample size:", n)
print("95% Confidence Interval for Mean Credit Score:")
print("Lower bound:", round(lower_bound, 2))
print("Upper bound:", round(upper_bound, 2))

# sampling distribution of sample mean 
plt.hist(sample_means, bins=20, edgecolor='black')
plt.title("Sampling Distribution of Sample Means")
plt.xlabel("Sample Mean")
plt.ylabel("Frequency")
plt.show()