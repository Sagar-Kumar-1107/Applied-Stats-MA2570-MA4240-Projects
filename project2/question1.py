import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

dataset = pd.read_csv('job_salary_prediction_dataset.csv')

salary = dataset['salary']
num_samples = 300
sample_size = 50



sample_means = []


for i in range(num_samples):
    sample = salary.sample(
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



plt.hist(sample_means, bins=20, edgecolor='black')

plt.title("Histogram of Sample Means")
plt.xlabel("Sample Mean")
plt.ylabel("Frequency")

plt.show()