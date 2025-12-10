# 1. Importing Libraries

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from statsmodels.tools.tools import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor

df = pd.read_csv('Energy_Consumption_dataset.csv')
print(df)

# 2. Finding Misssing Values

print(df.isna().sum())
print(df.info())

# 3. Finding Duplicates 

print(df.duplicated().sum())

# 4. Feature engineering

print(df['Day of Week'].unique())

week_day = df[df['Day of Week']=='Weekday']

week_end = df[df['Day of Week']=='Weekend']

l_e = LabelEncoder()
df['Day of Week'] = l_e.fit_transform(df['Day of Week'])

print(df['Building Type'].unique())

encoded_df = pd.get_dummies(df['Building Type'],prefix='Building Type',dtype=int)

new_df = pd.concat([df,encoded_df],axis=1)
new_df.drop('Building Type',axis=1,inplace=True)

print(new_df)

# 5. Outlier detection using boxplot

plt.figure(figsize=(8,3))
plt.boxplot(new_df['Square Footage'],orientation='horizontal')
plt.title('Square Footage')
plt.show()

plt.figure(figsize=(8,3))
plt.boxplot(new_df['Number of Occupants'],orientation='horizontal')
plt.title('Number of Occupants')
plt.show()

plt.figure(figsize=(8,3))
plt.boxplot(new_df['Appliances Used'],orientation='horizontal')
plt.title('Appliances Used')
plt.show()

plt.figure(figsize=(8,3))
plt.boxplot(new_df['Average Temperature'],orientation='horizontal')
plt.title('Average Temperature')
plt.show()

plt.figure(figsize=(8,3))
plt.boxplot(new_df['Energy Consumption'],orientation='horizontal')
plt.title('Energy Consumption')
plt.show()

# 6. Visualizing Energy Consumption on Weekdays vs Weekends

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=week_day,x='Square Footage', y='Energy Consumption', hue='Building Type',ax=ax[0])
ax[0].set_title('Energy Consumption by Square Footage on Weekdays')
sns.scatterplot(data=week_end,x='Square Footage', y='Energy Consumption', hue='Building Type',ax=ax[1])
ax[1].set_title('Energy Consumption by Square Footage on Weekends')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=week_day,x='Number of Occupants', y='Energy Consumption', hue='Building Type',ax=ax[0])
ax[0].set_title('Energy Consumption by Number of Occupants on Weekdays')
sns.scatterplot(data=week_end,x='Number of Occupants', y='Energy Consumption', hue='Building Type',ax=ax[1])
ax[1].set_title('Energy Consumption by Number of Occupants on Weekends')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=week_day,x='Appliances Used', y='Energy Consumption', hue='Building Type',ax=ax[0])
ax[0].set_title('Energy Consumption by Appliances Used on Weekdays')
sns.scatterplot(data=week_end,x='Appliances Used', y='Energy Consumption', hue='Building Type',ax=ax[1])
ax[1].set_title('Energy Consumption by Appliances Used on Weekends')
plt.tight_layout()
plt.show()

X = new_df.drop(['Energy Consumption'], axis=1)
y = new_df['Energy Consumption']

# 7. Train Test Split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)

# 8. Visualizing Relationship between each feature

plt.figure(figsize=(8,6))
sns.heatmap(pd.concat([X_train,y_train],axis=1).corr(),annot=True,cmap='Reds',fmt='.3f',linewidths=1)
plt.title('Correlation Matrix')
plt.show()

# 9. Standardization

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train = pd.DataFrame(X_train, columns=X.columns)
X_test = pd.DataFrame(X_test, columns=X.columns)

# 10. VIF - Variance Inflation Factor

X_train_constant = add_constant(X_train)

VIF = pd.DataFrame()
VIF["Feature"] = X_train_constant.columns
VIF["VIF"] = [variance_inflation_factor(X_train_constant.values, i) for i in range(X_train_constant.shape[1])]
print(VIF)

"""

*  This is a crucial statistical check for Multicollinearity.
*  If VIF = 1 , No Multicollinearity
*  If VIF < 5 , Acceptable
*  If VIF 5 - 10 , High multicollinearity ( warning )
*  If VIF > 10 , Serious multicollinearity ( Remove Feature )

"""

X_train = X_train.drop(['Building Type_Commercial'],axis=1)
X_test = X_test.drop(['Building Type_Commercial'],axis=1)

X_train_constant = add_constant(X_train)

VIF = pd.DataFrame()
VIF["Feature"] = X_train_constant.columns
VIF["VIF"] = [variance_inflation_factor(X_train_constant.values, i) for i in range(X_train_constant.shape[1])]
print(VIF)

# 11. Model Training

model = LinearRegression()
model.fit(X_train, y_train)
 
train_pred = model.predict(X_train)
print(r2_score(y_train, train_pred))

y_pred = model.predict(X_test)
print(r2_score(y_test,y_pred))

# 12. Model Evaluation

print(mean_squared_error(y_test,y_pred))

print(mean_absolute_error(y_test,y_pred))

# 13. Residual Plot
"""
*  Residual --> The difference between Actual and Predicted values
"""

residuals = y_test - y_pred

plt.figure(figsize=(8,4))
plt.scatter(y_test, residuals)
plt.axhline(0, color='red')
plt.title('Residual Plot')
plt.xlabel('Actual Values')
plt.ylabel('Residuals')
plt.show()

sns.histplot(residuals, kde=True, color='blue')
plt.title('Distribution of Residuals')
plt.xlabel('Residual Value')
plt.ylabel('Frequency')

# 14.Model Coefficient

coef_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nFeature Coefficients:")
print(coef_df)

"""

*  A positive coefficient means that as that feature increases Energy Consumption increases.
*  A negative coefficient means Energy Consumption decreases.

"""
