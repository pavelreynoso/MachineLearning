import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Cargar dataset de California
data = fetch_california_housing()
X = data.data
y = data.target

# Para simplificar, usamos solo una variable (Ingreso medio)
X = X[:, [0]]  # 0 = MedInc (ingreso medio por bloque)

# 2. Dividir en train y test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Crear pipeline de regresión polinómica
degree = 3  # grado del polinomio
poly_model = make_pipeline(
    PolynomialFeatures(degree),
    StandardScaler(),
    LinearRegression()
)

# 4. Entrenar modelo
poly_model.fit(X_train, y_train)

# 5. Predicciones
y_pred = poly_model.predict(X_test)

# 6. Evaluación
print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))

# # 7. Visualización
# X_plot = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)
# y_plot = poly_model.predict(X_plot)

# plt.scatter(X_test, y_test, color="blue", alpha=0.3, label="Datos reales")
# plt.plot(X_plot, y_plot, color="red", linewidth=2, label=f"Regresión Polinómica (grado {degree})")
# plt.xlabel("Ingreso medio (MedInc)")
# plt.ylabel("Precio medio de la vivienda (en $100k)")
# plt.legend()
# plt.title("Predicción de precios de casas en California con Regresión Polinómica")
# plt.show()

# 📊 Gráfico 1: curva polinómica
X_plot = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)
y_plot = poly_model.predict(X_plot)

plt.scatter(X_test, y_test, alpha=0.3, label="Datos reales")
plt.plot(X_plot, y_plot, color="red", linewidth=2, label="Modelo polinómico")
plt.xlabel("Ingreso medio (MedInc)")
plt.ylabel("Precio medio de la vivienda ($100k)")
plt.title(f"Regresión Polinómica (grado {degree})")
plt.legend()
plt.show()
