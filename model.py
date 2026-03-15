import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("dataset.csv")

# Features
X = data[['hours_studied', 'attendance', 'previous_score']]

# Target
y = data['final_score']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Accuracy (error)
mse = mean_squared_error(y_test, predictions)

print("Model Mean Squared Error:", mse)

# Example prediction
example = [[5, 80, 70]]
predicted_score = model.predict(example)

print("Predicted Score:", predicted_score[0])

# Graph
plt.scatter(y_test, predictions)
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Student Performance Prediction")
plt.show()