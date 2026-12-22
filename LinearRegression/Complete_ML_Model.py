import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error , r2_score

X = np.array([[1], [2], [3], [4], [5],
              [6], [7], [8], [9], [10]])

y = np.array([35, 40, 45, 50, 55,
              60, 65, 70, 75, 80])
X_train,X_test,y_train,y_test =  train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)
model=LinearRegression()
model.fit(X_train,y_train)
print("Prediction of ",X_test," : " , model.predict(X_test))
print("MAE : " , mean_absolute_error(y_test,model.predict(X_test)))
print("R^2 Score : " , r2_score(y_test,model.predict(X_test)))