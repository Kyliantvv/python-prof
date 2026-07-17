"""
Question 2 - Manipulation de donnees avec Pandas (4 points)

A partir de clients.csv (id_client, age, ville, montant_achat) :
- chargement du fichier
- nombre de clients, 5 premieres lignes, statistiques descriptives
- montant moyen des achats par ville
- extraction des clients > 500 euros -> clients_premium.csv
"""

import pandas as pd

# 1. Chargement du fichier CSV
df = pd.read_csv("clients.csv")

# 2. Affichages generaux
print("=" * 50)
print("APERCU DU JEU DE DONNEES CLIENTS")
print("=" * 50)

print(f"\nNombre total de clients : {len(df)}")

print("\n--- 5 premieres lignes ---")
print(df.head())

print("\n--- Statistiques descriptives (variables numeriques) ---")
print(df.describe())

# 3. Montant moyen des achats par ville
montant_moyen_par_ville = df.groupby("ville")["montant_achat"].mean().round(2)
print("\n--- Montant moyen des achats par ville ---")
print(montant_moyen_par_ville)

# 4. Clients dont le montant d'achat est superieur a 500 euros
clients_premium = df[df["montant_achat"] > 500]
print(f"\n--- Clients premium (montant_achat > 500 €) ---")
print(f"Nombre de clients premium : {len(clients_premium)}")
print(clients_premium)

# 5. Sauvegarde de l'extraction
clients_premium.to_csv("clients_premium.csv", index=False)
print("\nFichier 'clients_premium.csv' genere avec succes.")
