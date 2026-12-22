# import numpy as np
# from sklearn.linear_model import LinearRegression

# # Input data
# X = np.array([[1], [2], [3], [4], [5]])

# # Output data
# y = np.array([35, 45, 55, 65, 75])

# # Create model
# model = LinearRegression()

# # Train model
# model.fit(X, y)

# # Predict marks for 6 study hours
# prediction = model.predict([[6]])

# print("Predicted marks:", prediction[0])

import numpy as np
from sklearn.linear_model import LinearRegression
X = np.array([[2],[4],[6],[8],[10]])
y=np.array([30, 40, 50, 60, 70])
model = LinearRegression()
model.fit(X,y)
predicton = model.predict([[12]])
print("Predicted:" , predicton[0])