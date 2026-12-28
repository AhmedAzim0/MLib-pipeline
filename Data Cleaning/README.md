# Step 3 — Data Cleaning

## Description

Cette étape consiste à nettoyer et valider le dataset `cardio_train.csv` à l'aide de PySpark, avant de transmettre les données aux étapes suivantes du pipeline MLlib.

## Opérations effectuées

1. Suppression des doublons en ignorant la colonne `id`.
2. Validation de la pression artérielle systolique (`ap_hi`) : entre 60 et 250.
3. Validation de la pression artérielle diastolique (`ap_lo`) : entre 30 et 180.
4. Vérification de la cohérence entre les deux mesures : `ap_lo < ap_hi`.
5. Validation de la taille : entre 120 et 220 cm.
6. Validation du poids : entre 35 et 200 kg.
7. Vérification des valeurs des variables catégorielles.
8. Détection des valeurs manquantes.
9. Conversion de l'âge de jours en années.
10. Génération d'un rapport de qualité des données.

## Résultats du nettoyage

| Indicateur | Résultat |
|---|---:|
| Nombre initial de lignes | 70 000 |
| Doublons supprimés | 24 |
| Lignes après déduplication | 69 976 |
| Lignes invalides supprimées | 1 391 |
| Nombre final de lignes | 68 585 |
| Total des lignes supprimées | 1 415 |
| Taux de conservation | 97,98 % |

*Remarque : les catégories d'anomalies peuvent se chevaucher. Le nombre de lignes invalides supprimées représente l'union des enregistrements concernés.*

## Fichiers

- `clean_data.py` : fonctions de nettoyage et d'exportation des données.
- `Cleaned Data/` : dossier de destination du dataset nettoyé généré localement.

## Utilisation

La fonction `clean_data(df)` reçoit un DataFrame PySpark et retourne un DataFrame nettoyé.

La fonction `save_cleaned_data(df)` exporte le résultat dans un fichier CSV nommé `cardio_cleaned.csv`.

Le dataset original n'est pas modifié.

## Sortie

Le fichier généré est :

`Data Cleaning/Cleaned Data/cardio_cleaned.csv`