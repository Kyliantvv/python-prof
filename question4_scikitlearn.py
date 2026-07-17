"""
Question 4 - Regression lineaire avec Scikit-Learn (4 points)

Objectif : predire le montant d'achat d'un client a partir de son age.
- chargement de clients.csv
- construction de X (age) et y (montant_achat)
- split train/test (80/20)
- entrainement d'une regression lineaire
- evaluation (R^2, MSE)
- graphique donnees reelles + droite de regression
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 1. Chargement des donnees
df = pd.read_csv("clients.csv")

# 2. Variable explicative X (age) et variable cible y (montant_achat)
X = df[["age"]]
y = df["montant_achat"]

# 3. Split train (80%) / test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Entrainement de la regression lineaire
modele = LinearRegression()
modele.fit(X_train, y_train)

# 5. Evaluation du modele
y_pred = modele.predict(X_test)
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("=" * 50)
print("REGRESSION LINEAIRE : montant_achat ~ age")
print("=" * 50)
print(f"Coefficient (pente)      : {modele.coef_[0]:.3f}")
print(f"Ordonnee a l'origine     : {modele.intercept_:.3f}")
print(f"Coefficient R^2 (test)   : {r2:.3f}")
print(f"Erreur quadratique (MSE) : {mse:.3f}")

# 6. Graphique : donnees reelles + droite de regression
plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="darkorange", alpha=0.6, label="Donnees reelles")

# Droite de regression sur l'ensemble de la plage d'ages
X_range = pd.DataFrame({"age": sorted(df["age"].unique())})
y_range_pred = modele.predict(X_range)
plt.plot(X_range, y_range_pred, color="navy", linewidth=2, label="Droite de regression")

plt.title("Regression lineaire : montant d'achat en fonction de l'age")
plt.xlabel("Age")
plt.ylabel("Montant d'achat (€)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("q4_regression_lineaire.png")
plt.show()
