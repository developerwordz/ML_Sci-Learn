import numpy as np
from sklearn.linear_model import LinearRegression
X = np.array([[1], [2], [3], [4], [5],
              [6], [7], [8], [9], [10]])

y = np.array([35, 40, 45, 50, 55,
              60, 65, 70, 75, 80])
model = LinearRegression()
model.fit(X,y)
print(model.predict([[20]]))