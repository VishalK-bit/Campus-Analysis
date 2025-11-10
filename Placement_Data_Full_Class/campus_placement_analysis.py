# ===============================================
# CAMPUS PLACEMENT ANALYSIS PROJECT
# Dataset: https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement
# ===============================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind

# -----------------------------------------------
# 1️⃣ Load Dataset
# -----------------------------------------------
data = pd.read_csv("Placement_Data_Full_Class.csv")

print("✅ Dataset Loaded Successfully\n")
print(data.head())
print("\nDataset Info:\n")
print(data.info())
print("\nMissing Values:\n", data.isnull().sum())

# -----------------------------------------------
# 2️⃣ Basic Overview
# -----------------------------------------------
print("\nPlacement Count:\n", data['status'].value_counts())
sns.countplot(x='status', data=data)
plt.title("Placement Status Count")
plt.show()

# -----------------------------------------------
# 3️⃣ Encode Categorical Columns (for analysis)
# -----------------------------------------------
data['status_bin'] = data['status'].map({'Placed': 1, 'Not Placed': 0})

# -----------------------------------------------
# 4️⃣ Q1: Which factor influenced a candidate in getting placed?
# -----------------------------------------------

# Categorical factors: gender, workex, specialization
categorical_factors = ['gender', 'workex', 'specialisation']

for col in categorical_factors:
    print(f"\nChi-square Test for {col} vs Placement Status:")
    contingency_table = pd.crosstab(data[col], data['status'])
    chi2, p, dof, expected = chi2_contingency(contingency_table)
    print(f"Chi2 = {chi2:.3f}, p-value = {p:.4f}")
    if p < 0.05:
        print(f"➡️ {col} significantly affects placement.")
    else:
        print(f"⚪ {col} does not significantly affect placement.")

# -----------------------------------------------
# 5️⃣ Q2: Does percentage matter for one to get placed?
# -----------------------------------------------

numeric_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']

for col in numeric_cols:
    placed = data[data['status'] == 'Placed'][col]
    not_placed = data[data['status'] == 'Not Placed'][col]
    t_stat, p_val = ttest_ind(placed, not_placed, nan_policy='omit')
    print(f"\nT-test for {col} between placed and not placed:")
    print(f"t = {t_stat:.3f}, p = {p_val:.4f}")
    if p_val < 0.05:
        print(f"➡️ {col} percentage significantly impacts placement.")
    else:
        print(f"⚪ {col} percentage does not significantly impact placement.")

    sns.boxplot(x='status', y=col, data=data)
    plt.title(f"{col} vs Placement Status")
    plt.show()

# -----------------------------------------------
# 6️⃣ Q3: Which degree specialization is much demanded by corporate?
# -----------------------------------------------
spec_placement = data.groupby('specialisation')['status_bin'].mean().sort_values(ascending=False)
print("\nPlacement Rate by Specialization:\n", spec_placement)

sns.barplot(x=spec_placement.index, y=spec_placement.values)
plt.title("Placement Rate by MBA Specialization")
plt.ylabel("Placement Rate")
plt.show()

# -----------------------------------------------
# 7️⃣ Correlation Heatmap for Numeric Columns
# -----------------------------------------------
numeric_data = data[['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p', 'status_bin']]
plt.figure(figsize=(8, 5))
sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# -----------------------------------------------
# 8️⃣ Summary & Insights
# -----------------------------------------------
print("\n📊 Summary Insights:")

print("""
1️⃣ Factors like Work Experience and MBA Specialization are often significant in placement.
2️⃣ Higher percentages in SSC, HSC, and Degree generally improve placement chances (if t-test shows significance).
3️⃣ MBA Specialization with higher placement rate = more in corporate demand.
4️⃣ You can mention the significant factors (p < 0.05) in your presentation.
""")

print("\n✅ Analysis Complete! Ready for Presentation 🎯")
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

df = pd.read_csv("Placement_Data_Full_Class.csv")
df.head()
df.info()
df.isna().sum()
df.describe(include="all")

#Standardize target 0/1
df['placed'] = (df['status'].str.lower() == 'placed').astype(int)

#handle missing values: salary is NaN for not placed-leave it
