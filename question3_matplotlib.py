"""
Question 3 - Visualisation des donnees avec Matplotlib (4 points)

A partir de clients.csv, production de :
1. Un histogramme de la distribution des ages
2. Un nuage de points age / montant d'achat
3. Un graphique en barres du montant moyen par ville
"""

import pandas as pd
import matplotlib.pyplot as plt

# Chargement des donnees
df = pd.read_csv("clients.csv")

# 1. Histogramme de la distribution des ages
plt.figure(figsize=(8, 5))
plt.hist(df["age"], bins=10, color="steelblue", edgecolor="black")
plt.title("Distribution des ages des clients")
plt.xlabel("Age")
plt.ylabel("Nombre de clients")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("q3_histogramme_ages.png")
plt.show()

# 2. Nuage de points : age (x) vs montant d'achat (y)
plt.figure(figsize=(8, 5))
plt.scatter(df["age"], df["montant_achat"], color="darkorange", alpha=0.7)
plt.title("Montant d'achat en fonction de l'age")
plt.xlabel("Age")
plt.ylabel("Montant d'achat (€)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("q3_nuage_points.png")
plt.show()

# 3. Graphique en barres : montant moyen des achats par ville
montant_moyen_par_ville = df.groupby("ville")["montant_achat"].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
plt.bar(montant_moyen_par_ville.index, montant_moyen_par_ville.values, color="seagreen")
plt.title("Montant moyen des achats par ville")
plt.xlabel("Ville")
plt.ylabel("Montant moyen d'achat (€)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("q3_barres_villes.png")
plt.show()

print("Les 3 graphiques ont ete generes et sauvegardes (.png).")
