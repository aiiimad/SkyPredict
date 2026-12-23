# Scénarios de démonstration

Les boutons « Affaires », « Économie » et « Cas incertain » chargent respectivement les profils 1, 2 et 5. Saisir manuellement les profils 3 et 4 à partir du tableau. Cliquer sur « Continuer », puis « Prédire la satisfaction ». Nous avons repris cinq profils réels de l’entraînement. Ils illustrent des comportements du modèle et ne mesurent pas sa performance. Les deux premiers sont choisis selon leur classe et leur moyenne brute, le troisième selon le retard, le quatrième selon la fidélité et les notes, le dernier selon la proximité de 0,5 parmi 500 profils.

## 1. Affaires, excellentes prestations

**Satisfait** · probabilité estimée de satisfaction 100,00 % après arrondi (99,9973 %).

## 2. Économie, prestations faibles

**Neutre ou insatisfait** · probabilité estimée de satisfaction 4,36 %.

## 3. Retard de 307 minutes à l’arrivée

**Neutre ou insatisfait** · probabilité estimée de satisfaction 0,08 %.

## 4. Cliente fidèle, appréciations partagées

**Neutre ou insatisfait** · probabilité estimée de satisfaction 0,02 %.

## 5. Décision incertaine

**Neutre ou insatisfait** · probabilité estimée de satisfaction 49,84 %.

## Simulation

Charger le cinquième profil et lancer la prédiction. Cliquer sur « Modifier les informations », puis « Continuer ». Porter les quatorze notes à 5 en conservant les retards et relancer la prédiction. Le score passe de 49,84 % à 99,99 %, soit environ +50,15 points. Cette situation extrême permet de vérifier la sensibilité du modèle. Pour une illustration plus ciblée, rétablir les valeurs et changer uniquement le Wi-Fi. Comparer les deux probabilités. Les réponses peuvent être corrélées et la situation simulée peu fréquente.

## Profils complets

Les numéros de colonnes reprennent les scénarios ci-dessus. Les valeurs techniques sont disponibles dans results/metrics/exemples.csv.

|                                                | 1                    | 2                    | 3                    | 4                    | 5                    |
|:-----------------------------------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| Sexe                                           | Femme                | Homme                | Homme                | Femme                | Homme                |
| Type de client                                 | Client fidèle        | Client fidèle        | Client fidèle        | Client fidèle        | Client fidèle        |
| Motif du voyage                                | Voyage professionnel | Voyage professionnel | Voyage professionnel | Voyage professionnel | Voyage professionnel |
| Classe de voyage                               | Classe affaires      | Classe économique    | Classe économique    | Classe affaires      | Classe économique    |
| Âge                                            | 45                   | 50                   | 10                   | 25                   | 43                   |
| Distance du vol                                | 3732                 | 308                  | 868                  | 562                  | 321                  |
| Retard au départ (minutes)                     | 17                   | 18                   | 315                  | 11                   | 0                    |
| Retard à l'arrivée (minutes)                   | 0.0                  | 12.0                 | 307.0                | 9.0                  | 0.0                  |
| Qualité du Wi-Fi à bord                        | 5                    | 2                    | 2                    | 2                    | 3                    |
| Adéquation des horaires de départ et d'arrivée | 5                    | 1                    | 4                    | 5                    | 2                    |
| Facilité de réservation en ligne               | 5                    | 1                    | 4                    | 5                    | 2                    |
| Emplacement de la porte d'embarquement         | 5                    | 1                    | 4                    | 5                    | 2                    |
| Restauration et boissons                       | 5                    | 2                    | 2                    | 2                    | 3                    |
| Embarquement en ligne                          | 5                    | 2                    | 3                    | 2                    | 3                    |
| Confort du siège                               | 5                    | 2                    | 2                    | 2                    | 3                    |
| Divertissement à bord                          | 5                    | 2                    | 3                    | 2                    | 3                    |
| Service à bord                                 | 5                    | 3                    | 1                    | 2                    | 2                    |
| Espace pour les jambes                         | 5                    | 2                    | 4                    | 5                    | 2                    |
| Gestion des bagages                            | 5                    | 2                    | 3                    | 3                    | 1                    |
| Service d'enregistrement                       | 3                    | 2                    | 2                    | 1                    | 2                    |
| Service pendant le vol                         | 5                    | 3                    | 2                    | 4                    | 3                    |
| Propreté                                       | 4                    | 2                    | 2                    | 2                    | 3                    |