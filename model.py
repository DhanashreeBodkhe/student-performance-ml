import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import pickle

# Load dataset
data = pd.read_csv("student_data.csv")

print("Columns:", data.columns)

# Select features and target
X = data[['G1', 'G2', 'studytime', 'failures', 'absences']]
y = data['G3']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
print("MSE:", mse)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved successfully!")