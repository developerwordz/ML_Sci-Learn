import numpy as np
from sklearn.linear_model import LinearRegression

# Input features -> Study Hour - Attendance - Prev Marks
X = np.array([
    [2, 60, 50],
    [3, 70, 60],
    [4, 80, 70],
    [5, 90, 80],
    [6, 95, 90]
])

# Target
y = np.array([55, 65, 75, 85, 95])

# Create model
model = LinearRegression()

# Train
model.fit(X, y)

# Predict
prediction = model.predict([[4, 85, 75]])

print("Predicted marks:", prediction[0])

# Coefficients
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)