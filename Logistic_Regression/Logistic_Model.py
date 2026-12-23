from sklearn.linear_model import LogisticRegression
import numpy as np
X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]
])

# Output: 0 = Fail, 1 = Pass
y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
model = LogisticRegression().fit(X,y)
print("Prediction: " , model.predict([[5.55]]))
print("Probability: " , model.predict_proba([[5.55]]))
