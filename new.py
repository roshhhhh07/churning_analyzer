import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

model = LogisticRegression(max_iter=1000)

df = pd.read_csv('dataset.csv')

df.shape

print(df.head())


print('\n---- dataset info ----')
df.info()


print('\n---- missing values----')

print(df.isnull().sum())


df.drop_duplicates(inplace=True)


#### age fix -------------------
df.loc[(df['Age']< 10) | (df['Age'] > 90),'Age' ] = None





df["Age"] = df["Age"].fillna(df["Age"].median())
df["Orders"] = df["Orders"].fillna(df["Orders"].median())
df["AvgSpend"] = df["AvgSpend"].fillna(df["AvgSpend"].median())
df.loc[(df["AvgSpend"] < 100) | (df["AvgSpend"] > 10000), "AvgSpend"] = df["AvgSpend"].median()
df["Churn"] = df["Churn"].fillna(df["Churn"].mode()[0])


#### missing churn -------------------
df['Churn'].fillna(df['Churn'].mode()[0], inplace = True)







print("\n--- CHURN COUNTS ---")
print(df["Churn"].value_counts())

print("\n--- AVG ORDERS BY CHURN ---")
print(df.groupby("Churn")["Orders"].mean())

print("\n--- AVG SPEND BY CHURN ---")
print(df.groupby("Churn")["AvgSpend"].mean())

print("\n--- AVG DAYS SINCE LAST PURCHASE BY CHURN ---")
print(df.groupby("Churn")["DaysSinceLastPurchase"].mean())



df = df.drop("CustomerID", axis=1)


le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])
df["Churn"] = le.fit_transform(df["Churn"])

X = df.drop("Churn", axis=1)   
y = df["Churn"]          

X_train, X_test, y_train, y_test = train_test_split(
     X, y, test_size=0.3, random_state=42
)


model.fit(X_train, y_train)
predictions = model.predict(X_test)


print("Predictions:", predictions)
print("Actual:", list(y_test))
print("Model Accuracy:", accuracy_score(y_test, predictions))


# ---- REAL WORLD NEW DATA ----

new_df = pd.read_csv("new_dataset.csv")

id="fix001"
features = new_df[["Age","Gender","Orders","AvgSpend","DaysSinceLastPurchase"]]

new_df["Churn_Probability"] = model.predict_proba(features)[:,1]
new_df["Predicted_Churn"] = model.predict(features)



print("\n--- NEW CUSTOMER PREDICTIONS ---")
print(new_df)

def risk_level(p):
    if p > 0.7:
        return "High"
    elif p > 0.4:
        return "Medium"
    else:
        return "Low"

new_df["Risk_Level"] = new_df["Churn_Probability"].apply(risk_level)

new_df.to_csv("final_predictions.csv", index=False)


