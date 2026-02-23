# Aircraft Delay Prediction System
# Works in VS Code (Python only)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
# Put your cleaned CSV file in the SAME folder as this file
df = pd.read_csv("flights_cleaned.csv")   # CHANGE NAME IF NEEDED

print("\nDataset Loaded Successfully")
print(df.head())

# -----------------------------
# 2. Create Target Column
# -----------------------------
# 1 = Delayed, 0 = Not Delayed
df["DelayStatus"] = df["ArrDelayMinutes"].apply(
    lambda x: 1 if x > 15 else 0
)

# -----------------------------
# 3. Feature Engineering (Date)
# -----------------------------
df["FlightDate"] = pd.to_datetime(df["FlightDate"])
df["Month"] = df["FlightDate"].dt.month
df["Day"] = df["FlightDate"].dt.day

# -----------------------------
# 4. Encode Categorical Data
# -----------------------------
le = LabelEncoder()

df["Marketing_Airline_Network"] = le.fit_transform(df["Marketing_Airline_Network"])
df["Origin"] = le.fit_transform(df["Origin"])
df["Dest"] = le.fit_transform(df["Dest"])

# -----------------------------
# 5. Select Features & Target
# -----------------------------
X = df[
    [
        "Marketing_Airline_Network",
        "Origin",
        "Dest",
        "Distance",
        "DepDelayMinutes",
        "Month",
        "Day",
    ]
]

y = df["DelayStatus"]

# -----------------------------
# 6. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 7. Logistic Regression Model
# -----------------------------
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

print("\nLogistic Regression Accuracy:",
      accuracy_score(y_test, lr_pred))

# -----------------------------
# 8. Random Forest Model
# -----------------------------
# -----------------------------
# 8. Random Forest Model
# -----------------------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("\nRandom Forest Accuracy:",
      accuracy_score(y_test, rf_pred))

# -----------------------------
# 9. Sample Prediction
# -----------------------------
sample_flight = X_test.iloc[0].values.reshape(1, -1)
prediction = rf.predict(sample_flight)

print("\nSample Flight Prediction Result:")
print("Predicted Delay Status:", prediction[0])

if prediction[0] == 1:
    print("⚠️ Flight is likely to be DELAYED")
else:
    print("✅ Flight is likely to be ON TIME")

print("\nProgram executed successfully.")
