import pandas as pd
import numpy as np
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("data/Churn_Modelling.csv")
# print(df.head(5))
# df.info()
# print(df.duplicated().sum())      

# print(df['Exited'].value_counts(normalize=True))

# print(df.groupby('Geography')['Exited'].mean())
# print(df.groupby('Gender')['Exited'].mean())

# print(df.groupby('IsActiveMember')['Exited'].mean())
# print(df.groupby('Exited')[['Age', 'Balance', 'CreditScore']].mean())

# sns.countplot(hue='Exited', x='Geography', data=df)
# plt.savefig('images/geography_churn.png')
# # plt.show()

sns.boxplot(x='Exited', y='Age', data=df)
plt.savefig('images/age_boxplot.png')
# plt.show()

df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)
df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)
# df.head()
# df.info()
df['Geography_Germany'] = df['Geography_Germany'].astype(int)
df['Geography_Spain'] = df['Geography_Spain'].astype(int)
df['Gender_Male'] = df['Gender_Male'].astype(int)
from sklearn.model_selection import train_test_split

X = df.drop('Exited', axis=1)
y = df['Exited']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(random_state=42)
log_model.fit(X_train_scaled, y_train)
log_pred = log_model.predict(X_test_scaled)

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)   # scaling ki zaroorat nahi tree models ko
rf_pred = rf_model.predict(X_test)

from xgboost import XGBClassifier

xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

# for name, pred, model, X_te in [('Logistic Regression', log_pred, log_model, X_test_scaled),
#                                   ('Random Forest', rf_pred, rf_model, X_test),
#                                   ('XGBoost', xgb_pred, xgb_model, X_test)]:
#     print(f"--- {name} ---")
#     print("Accuracy:", accuracy_score(y_test, pred))
#     print("F1 Score:", f1_score(y_test, pred))
#     print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_te)[:,1]))
#     print(confusion_matrix(y_test, pred))
#     print()

import pandas as pd

importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(importance)