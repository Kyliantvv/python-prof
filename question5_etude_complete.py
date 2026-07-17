"""
Question 5 - Etude complete d'un jeu de donnees (4 points)

A partir de ventes.csv (date, temperature, budget_publicitaire, ventes) :
- chargement avec Pandas
- analyse exploratoire (dimensions, valeurs manquantes, statistiques)
- matrice de correlation + affichage graphique
- regression lineaire multiple : ventes ~ temperature + budget_publicitaire
- evaluation (R^2), coefficients
- resume et interpretation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# 1. Chargement des donnees
df = pd.read_csv("ventes.csv")

print("=" * 60)
print("ANALYSE EXPLORATOIRE - ventes.csv")
print("=" * 60)

# 2. Analyse exploratoire
print(f"\nDimensions du jeu de donnees : {df.shape[0]} lignes, {df.shape[1]} colonnes")

print("\n--- Valeurs manquantes par colonne ---")
print(df.isnull().sum())

print("\n--- Statistiques descriptives ---")
print(df.describe())

# On traite les valeurs manquantes (temperature) par la mediane
# afin de pouvoir calculer correlations et regression sans erreur
df["temperature"] = df["temperature"].fillna(df["temperature"].median())

# 3. Matrice de correlation entre variables numeriques
variables_numeriques = df[["temperature", "budget_publicitaire", "ventes"]]
matrice_correlation = variables_numeriques.corr()

print("\n--- Matrice de correlation ---")
print(matrice_correlation.round(3))

# 4. Affichage graphique de la matrice de correlation
plt.figure(figsize=(6, 5))
plt.imshow(matrice_correlation, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Coefficient de correlation")
plt.xticks(range(len(matrice_correlation.columns)), matrice_correlation.columns, rotation=45)
plt.yticks(range(len(matrice_correlation.columns)), matrice_correlation.columns)
plt.title("Matrice de correlation")

# Annotation des valeurs sur la matrice
for i in range(len(matrice_correlation.columns)):
    for j in range(len(matrice_correlation.columns)):
        plt.text(j, i, f"{matrice_correlation.iloc[i, j]:.2f}",
                 ha="center", va="center", color="black")

plt.tight_layout()
plt.savefig("q5_matrice_correlation.png")
plt.show()

# 5. Regression lineaire multiple : ventes ~ temperature + budget_publicitaire
X = df[["temperature", "budget_publicitaire"]]
y = df["ventes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modele = LinearRegression()
modele.fit(X_train, y_train)

# 6. Evaluation du modele
y_pred = modele.predict(X_test)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 60)
print("REGRESSION LINEAIRE MULTIPLE : ventes ~ temperature + budget")
print("=" * 60)
print(f"Score R^2 (jeu de test) : {r2:.3f}")

# 7. Coefficients associes aux variables explicatives
print("\n--- Coefficients du modele ---")
for nom_variable, coef in zip(X.columns, modele.coef_):
    print(f"  {nom_variable:22s} : {coef:.4f}")
print(f"  {'Intercept':22s} : {modele.intercept_:.4f}")

# 8. Resume et interpretation
print("\n" + "=" * 60)
print("RESUME ET INTERPRETATION")
print("=" * 60)
print(f"""
Le modele explique environ {r2 * 100:.1f} % de la variance des ventes
sur le jeu de test (R^2 = {r2:.3f}).

Coefficients :
- Temperature         : chaque degre supplementaire est associe a une
  variation moyenne des ventes de {modele.coef_[0]:.2f} (toutes choses egales
  par ailleurs).
- Budget publicitaire : chaque euro supplementaire investi est associe
  a une variation moyenne des ventes de {modele.coef_[1]:.4f}.

Le signe et l'amplitude de ces coefficients indiquent l'influence
respective de la temperature et du budget publicitaire sur les ventes.
Un R^2 proche de 1 traduirait une tres bonne capacite predictive du
modele ; un R^2 plus faible suggererait que d'autres facteurs, non
presents dans le jeu de donnees, influencent egalement les ventes.
""")
