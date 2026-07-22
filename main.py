# ==========================================
# House Price Prediction with Linear Regression
# ==========================================

# This project uses a simple machine-learning model to estimate house prices
# from a real estate dataset. The script loads the data, prepares it,
# trains a regression model, and shows how well it performs.

# Step 1: Import the libraries we need
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Step 2: Load the house price dataset
project_dir = Path(__file__).resolve().parent
dataset_path = project_dir / "dataset" / "kc_house_data.csv.csv"
house_data = pd.read_csv(dataset_path)

print("========== FIRST 5 ROWS ==========")
print(house_data.head())

# Step 3: Prepare the data for training
# Remove columns that are not useful for prediction
clean_data = house_data.drop(["id", "date"], axis=1)

# Separate the input features from the target value
features = clean_data.drop("price", axis=1)
target = clean_data["price"]

# Step 4: Split the data into training and testing sets
features_train, features_test, target_train, target_test = train_test_split(
    features,
    target,
    test_size=0.20,
    random_state=42,
)

print("\nTraining data shape:", features_train.shape)
print("Testing data shape:", features_test.shape)

# Step 5: Create and train the regression model
model = LinearRegression()
model.fit(features_train, target_train)

print("\nThe model has been trained successfully.")

# Step 6: Use the model to make predictions
predictions = model.predict(features_test)

print("\nFirst 10 predictions:")
print(predictions[:10])

# Step 7: Show one example prediction for a sample house
sample_features = features_test.iloc[0]
sample_prediction = model.predict(sample_features.to_frame().T)[0]
print("\nExample prediction for one test house:")
print(f"Estimated price: ${sample_prediction:,.2f}")

# Step 8: Measure how well the model performed
mse = mean_squared_error(target_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(target_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print(f"R² Score : {r2:.4f}")
print(f"MSE      : {mse:,.2f}")
print(f"RMSE     : {rmse:,.2f}")

# Step 9: Compare actual and predicted prices
comparison_table = pd.DataFrame({
    "Actual Price": target_test.values,
    "Predicted Price": predictions,
})

print("\n========== ACTUAL VS PREDICTED ==========")
print(comparison_table.head(10))

# Step 10: Create a simple visual comparison
plt.figure(figsize=(8, 6))
plt.scatter(target_test, predictions, alpha=0.5, color="steelblue")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()