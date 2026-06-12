# Import Libraries

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load Dataset

data = pd.read_csv("student_scores.csv")
import os

print("Current Folder:", os.getcwd())
print("Files:", os.listdir())

print("Dataset:")
print(data.head())

# Features and Target

X = data[['Hours']]
y = data['Marks']

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model

model = LinearRegression()

# Train Model

model.fit(X_train, y_train)

# Prediction on Test Data

y_pred = model.predict(X_test)

# Evaluation

print("\nModel Evaluation")
print("----------------")
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

# User Prediction

hours = float(input("\nEnter Study Hours: "))

predicted_marks = model.predict([[hours]])

print(f"Predicted Marks: {predicted_marks[0]:.2f}")

# Visualization

plt.scatter(X, y, color='blue', label='Actual Data')

plt.plot(
    X,
    model.predict(X),
    color='red',
    linewidth=2,
    label='Regression Line'
)

plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.legend()
plt.savefig("output.png")
plt.show()
