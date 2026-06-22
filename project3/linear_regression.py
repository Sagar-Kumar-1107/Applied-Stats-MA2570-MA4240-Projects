import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("advertising.csv")

X = data["TV"]
Y = data["Sales"]

slope, intercept = np.polyfit(X, Y, 1)

Y_pred = slope * X + intercept

SS_total = ((Y - Y.mean())**2).sum()
SS_residual = ((Y - Y_pred)**2).sum()

R_squared = 1 - (SS_residual / SS_total)

print("Intercept:", intercept)
print("Slope:", slope)
print("R-squared:", R_squared)

plt.scatter(X, Y)
plt.plot(X, Y_pred)
plt.xlabel("TV Advertising")
plt.ylabel("Sales")
plt.title("Linear Regression: TV vs Sales")
plt.show()