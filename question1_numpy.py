"""
Question 1 - Analyse numerique avec NumPy (4 points)

Analyse des ventes journalieres (en milliers d'euros) d'un produit :
- creation d'un tableau NumPy
- moyenne, mediane, ecart-type
- ventes superieures a la moyenne
- normalisation (z-score)
- affichage lisible des resultats
"""

import numpy as np

# 1. Creation du tableau NumPy a partir de la liste de ventes
ventes = [12, 15, 14, 10, 18, 20, 17, 16, 13, 19, 22, 21, 18, 17, 23]
ventes_array = np.array(ventes)

# 2. Statistiques descriptives : moyenne, mediane, ecart-type
moyenne = np.mean(ventes_array)
mediane = np.median(ventes_array)
ecart_type = np.std(ventes_array)

# 3. Ventes superieures a la moyenne
ventes_sup_moyenne = ventes_array[ventes_array > moyenne]

# 4. Normalisation (z-score) : (A - A_barre) / sigma_A
ventes_normalisees = (ventes_array - moyenne) / ecart_type

# 5. Affichage lisible des resultats
print("=" * 50)
print("ANALYSE DES VENTES JOURNALIERES")
print("=" * 50)

print(f"\nDonnees brutes ({len(ventes_array)} jours) :")
print(ventes_array)

print("\n--- Statistiques descriptives ---")
print(f"Moyenne     : {moyenne:.2f} k€")
print(f"Mediane     : {mediane:.2f} k€")
print(f"Ecart-type  : {ecart_type:.2f} k€")

print("\n--- Ventes superieures a la moyenne ---")
print(f"Nombre de jours concernes : {len(ventes_sup_moyenne)}")
print(f"Valeurs                   : {ventes_sup_moyenne}")

print("\n--- Donnees normalisees (z-score) ---")
np.set_printoptions(precision=3, suppress=True)
print(ventes_normalisees)

print("\n" + "=" * 50)
