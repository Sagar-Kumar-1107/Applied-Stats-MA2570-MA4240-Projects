import pandas as pd
from scipy.stats import chi2_contingency

data = pd.read_csv("Student_Performance.csv")

data["pass"] = data["final_grade"].apply(
    lambda x: "Pass" if x in ["a", "b", "c", "d"] else "Fail"
)

table = pd.crosstab(data["internet_access"], data["pass"])

chi2, p, dof, expected = chi2_contingency(table)

expected_table = pd.DataFrame(
    expected,
    index=table.index,
    columns=table.columns
)

print("\nObserved Frequencies:")
print(table)

print("\nExpected Frequencies:")
print(expected_table)

print("\nChi-square statistic:", chi2)
print("p-value:", p)
print("Degrees of freedom:", dof)