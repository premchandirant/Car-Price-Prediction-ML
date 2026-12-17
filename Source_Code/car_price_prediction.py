
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("../Dataset/car data.csv")

# Remove duplicates
df.drop_duplicates(inplace=True)

# Feature engineering
from datetime import datetime
df["Car_Age"] = datetime.now().year - df["Year"]

# Prepare features and target
ml_df = df.drop(columns=["Car_Name", "Year"])
X = ml_df.drop("Selling_Price", axis=1)
y = ml_df["Selling_Price"]

# Encode categorical variables
X = pd.get_dummies(
    X,
    columns=["Fuel_Type", "Selling_type", "Transmission"],
    drop_first=True,
    dtype=int
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_predictions = linear_model.predict(X_test)

# Train Random Forest
rf_model = RandomForestRegressor(
    n_estimators=100, random_state=42
)
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# Evaluate models
for name, predictions in [
    ("Linear Regression", linear_predictions),
    ("Random Forest", rf_predictions)
]:
    print("\\n", name)
    print("MAE:", mean_absolute_error(y_test, predictions))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("R2 Score:", r2_score(y_test, predictions))

# Save best model
joblib.dump(linear_model, "car_price_prediction_model.pkl")
print("\\nBest model saved successfully!")
