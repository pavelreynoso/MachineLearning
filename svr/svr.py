import pandas as pd
from sklearn.datasets import fetch_california_housing
california_housing = fetch_california_housing(as_frame=True)

# Vistazo a los datos
california_housing.frame.head()
california_housing.data.head()

# Histogramas
import matplotlib.pyplot as plt

california_housing.frame.hist(figsize=(12, 10), bins=30, color="orange", edgecolor="black")
#plt.subplots_adjust(hspace=0.7, wspace=0.4)
#plt.show()

# atipicos = ["AveRooms", "AveBedrms", "AveOccup", "Population"]
# california_housing.frame[atipicos].describe()


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(california_housing.data, california_housing.target, test_size=0.3, random_state=4)

from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np

regr = make_pipeline(StandardScaler(), SVR(C=100, epsilon=0.5))
regr.fit(X_train, y_train)

# Evaluación
from sklearn.metrics import mean_squared_error as mse
y_pred = regr.predict(X_test)

mse(y_test, y_pred)

from sklearn.metrics import mean_squared_error, r2_score

print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))
#print("R²:", r2_score(y_test, y_pred))
# Importancia de atributos
# from matplotlib import pyplot as plt
# plt.rcParams.update({'figure.figsize': (6.0, 4.0)})
# plt.rcParams.update({'font.size': 12})

# plt.barh(california_housing.feature_names, regr.feature_names_in_)
# plt.xlabel("Importancia de atributos SVR")
# plt.show()
