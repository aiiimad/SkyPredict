# SkyPredict — Prédiction de la satisfaction des passagers aériens à l'aide des techniques d'apprentissage automatique

Aimad · Othmane · Amine · Yassine · Obaid

## 1. Résumé

Nous comparons six classifieurs sur des réponses après vol. LightGBM optimisé atteint un F1 macro de 0,96420 sur 25 976 réponses réservées. Le Wi-Fi et le motif du voyage jouent un rôle majeur dans les prédictions.

## 2. Introduction générale

Un même retard peut accompagner des appréciations très différentes. Les questionnaires détaillent plusieurs dimensions du voyage. Nous étudions la possibilité de reconstruire l’appréciation globale à partir de ces réponses.

## 3. Contexte et problématique

Lorsque la question globale manque mais que les réponses détaillées sont disponibles, quelle fiabilité pouvons-nous attendre d’une classification binaire ? Le regroupement des avis neutres et négatifs empêche de distinguer ces deux états.

## 4. Objectifs du projet

Nous quantifions les associations par classe, retard et service, comparons plusieurs méthodes, expliquons deux décisions et proposons une interface Flask de prédiction individuelle.

## 5. Présentation du jeu de données

Les 129 880 lignes sont réparties à la source entre entraînement et test. Les 22 variables explicatives comprennent quatre catégories, l’âge, la distance, deux retards et quatorze notes. Le premier carnet fournit le dictionnaire complet. La population enquêtée peut différer de celle de futurs vols.

## 6. Analyse exploratoire des données

Sur 103 904 réponses, 45 025 sont positives (43,33 %). Les 58 879 autres fixent la référence à 56,67 %. Nous comptons 310 retards à l’arrivée manquants (0,30 %) et aucun identifiant répété.

- En affaires, 69,43 % des passagers sont satisfaits, contre 18,61 % en économie et 24,61 % en économie supérieure.
- Le motif professionnel est associé à 58,26 % de satisfaction, le motif personnel à 10,17 %.
- Les clients fidèles atteignent 47,73 %, les autres 23,67 %.
- Une arrivée sans retard correspond à 47,28 %, un retard d’au moins une heure à 35,62 %.
- Pour l’embarquement en ligne, les notes 3, 4 et 5 correspondent à 13,57 %, 62,30 % et 87,18 %.
- Les 2 428 zéros d’embarquement correspondent à 55,64 %, contre 13,78 % pour la note 1.
- Les deux retards sont fortement corrélés (0,965). Nous éviterons d’interpréter leurs contributions isolément.
- Le V de Cramér du sexe (0,012) est très inférieur à celui de la classe (0,505). Ces associations ne démontrent aucune causalité.

![Taux de satisfaction selon les groupes](results/figures/eda/rates0.png)

Les distributions asymétriques motivent les tests de Mann–Whitney. L’effet de rang du retard à l’arrivée est de −0,106. Pour les catégories, le khi-deux détecte notamment une association avec le sexe (p ≈ 0,000083), d’amplitude très faible. Les analyses sont exploratoires, sans correction pour comparaisons multiples.

## 7. Nettoyage et prétraitement

Nous harmonisons la casse et les séparateurs et écartons l’indice et l’identifiant. Aucun profil identique ne nécessite de suppression. Les valeurs hors limites sont assimilées à des absences. Les extrêmes plausibles sont conservés. Dans chaque pli, le pipeline estime la médiane des mesures et le mode des catégories. Le codage en indicateurs évite d’inventer un ordre entre modalités. Les catégories inconnues sont ignorées par l’encodeur et signalées à la saisie. La régression utilise un centrage et une réduction des mesures.

La [fiche Kaggle](https://www.kaggle.com/teejmahal20/airline-passenger-satisfaction/activity) définit le zéro du Wi-Fi comme « non applicable ». Pour les autres services, nous ne connaissons pas sa signification exacte. Nous gardons les zéros bruts et testons des résumés limités aux notes de 1 à 5 pour éviter de confondre une éventuelle absence de réponse avec une mauvaise note.

## 8. Ingénierie des variables

Le carnet 03 détaille quatre moyennes, deux décomptes, la dispersion, le retard maximal, la récupération, le seuil de 60 minutes et deux transformations logarithmiques. Les groupes d’âge et de distance servent à décrire les profils. À réglages identiques, l’ajout des douze variables abaisse le F1 macro de validation de 0,96472 à 0,96365. Nous retenons les entrées originales. Le premier étage du pipeline final est donc une transformation identité.

## 9. Présentation des algorithmes

Nous utilisons le modèle majoritaire pour quantifier l’apport des variables. La régression logistique estime p = 1/(1 + exp(−(b + wᵀx))). La pénalisation règle l’amplitude des coefficients. Ce modèle rapide suppose une relation additive sur le log-rapport des chances.

L’arbre choisit une coupure réduisant l’impureté de Gini, G = 1 − Σ pᵢ². La profondeur maximale de 14 limite la mémorisation. La forêt moyenne les probabilités de 60 arbres ajustés sur des échantillons avec remise et des sous-ensembles aléatoires de variables. Elle réduit la variance au prix d’une lecture moins directe.

Le gradient boosting construit Fₘ = Fₘ₋₁ + η hₘ. Chaque arbre corrige les erreurs selon le gradient de la perte. XGBoost exploite aussi sa courbure et pénalise la complexité. LightGBM discrétise les mesures et développe prioritairement la feuille offrant le meilleur gain. Tous deux capturent les interactions, mais trop de feuilles ou d’itérations favorisent le surapprentissage.

## 10. Entraînement des modèles

Nous isolons 20 781 observations par tirage stratifié et ajustons les modèles sur 83 123 observations. La graine est 42. Les trois plis sont construits sur la partie d’ajustement. La moyenne et l’écart-type des cinq métriques figurent dans results/metrics/comparison.csv. Les durées dépendent de la machine.

## 11. Optimisation des hyperparamètres

Le mode rapide tire deux configurations par finaliste avec RandomizedSearchCV, contre huit en mode complet. Il explore la profondeur, les itérations, le taux d’apprentissage, l’échantillonnage des colonnes, la pénalité L2 et, pour LightGBM, les feuilles. La meilleure configuration LightGBM emploie 250 arbres, 31 feuilles, une profondeur maximale de 9, un taux de 0,13, une fraction de colonnes de 0,8 et une pénalité de 1. Le gain de F1 macro en validation est d’environ 0,07 point de pourcentage.

## 12. Méthodologie d’évaluation

La classe positive désigne les satisfaits. VP et VN sont les vrais positifs et négatifs. Un faux positif (FP) attribue à tort la satisfaction. Un faux négatif (FN) manque un satisfait.

- Exactitude = (VP + VN)/N, proportion totale de réponses correctes.
- Précision = VP/(VP + FP), fiabilité des annonces positives. Nous utilisons zéro si aucune réponse positive n’est prédite.
- Rappel = VP/(VP + FN), proportion des satisfaits reconnus.
- F1 = 2VP/(2VP + FP + FN). Nous calculons le F1 macro par moyenne simple des deux F1 et le F1 pondéré en proportion des effectifs.
- La courbe ROC relie rappel et FP/(FP + VN) selon le seuil. L’AUC estime P(score positif > score négatif) avec un demi-point pour une égalité. L’étalonnage compare probabilité annoncée et fréquence observée.

Le score de sélection est la moyenne à poids égaux du F1 macro de validation et de sa moyenne sur trois plis. Les plis réutilisés pour la recherche peuvent donner une estimation optimiste. Le seuil est fixé à 0,5. Un premier passage avait réservé 25 % par défaut. Après correction à 20 %, nous avons répété la comparaison sans consulter le test pour classer les candidats. La même configuration est ressortie. Le modèle réajusté sur les 103 904 lignes et son unique évaluation finale ont donc été conservés. La vérification du découpage corrigé est postérieure à cette évaluation.

## 13. Résultats expérimentaux

Les 14 291 vrais négatifs, 10 772 vrais positifs, 282 faux positifs et 631 faux négatifs donnent 96,49 % d’exactitude. La précision positive atteint 97,45 %, le rappel 94,47 %, le F1 positif 95,93 %, le F1 macro 96,42 %, le F1 pondéré 96,48 % et l’AUC 0,99554. La différence de F1 macro avec la validation est d’environ −0,05 point. La variation d’échantillon et le réajustement peuvent y contribuer.

![Matrice de confusion finale](results/figures/evaluation/test.png)

## 14. Comparaison des performances

Les chiffres suivants concernent la validation. Les durées indiquent un ajustement, hors recherche et validation croisée.

| Modèle | Exactitude | F1 macro | F1 macro moyen sur 3 plis | AUC | Ajustement (s) |
|---|---:|---:|---:|---:|---:|
| Référence | 0,56667 | 0,36170 | 0,36170 | 0,50000 | 0,31 |
| Régression logistique | 0,87652 | 0,87379 | 0,87199 | 0,92809 | 0,49 |
| Arbre de décision | 0,95510 | 0,95417 | 0,94809 | 0,97879 | 0,95 |
| Forêt aléatoire | 0,96237 | 0,96159 | 0,96001 | 0,99378 | 2,77 |
| XGBoost | 0,96352 | 0,96277 | 0,96102 | 0,99525 | 1,05 |
| LightGBM | 0,96478 | 0,96402 | 0,96224 | 0,99524 | 0,91 |
| LightGBM optimisé | 0,96545 | 0,96472 | 0,96244 | 0,99560 | 1,36 |
| XGBoost optimisé | 0,96550 | 0,96476 | 0,96240 | 0,99552 | 1,99 |
| LightGBM optimisé avec résumés | 0,96439 | 0,96365 | 0,96211 | 0,99532 | 1,91 |

La référence sous-apprend. La forêt atteint 99,998 % d’exactitude en entraînement et perd environ 3,76 points en validation. Les deux finalistes sont très proches. LightGBM obtient 0,963581 contre 0,963579 pour XGBoost selon le critère retenu. Les écarts-types entre plis (0,00240 et 0,00188) dépassent cette différence. XGBoost prédit plus vite et LightGBM s’ajuste plus vite. Les deux permettent TreeSHAP. Nous ne concluons pas à une supériorité générale.

![Courbes ROC](results/figures/evaluation/roc.png)
![Apprentissage](results/figures/evaluation/apprentissage.png)

### Expériences complémentaires de fiabilité

Après l’évaluation finale, nous avons comparé trois variantes au modèle retenu, sur la validation uniquement. Elles n’ont pas servi à modifier le modèle livré.

| Variante | F1 macro | F1 macro sans Wi-Fi à 0 | F1 macro moyen sur 3 plis | AUC |
|---|---:|---:|---:|---:|
| Modèle retenu | 0,96472 | 0,96313 | 0,96244 | 0,99560 |
| Sans l’effet du Wi-Fi à 0 | 0,94786 | 0,96303 | 0,94494 | 0,98904 |
| Monotone selon les notes, sans l’effet du Wi-Fi à 0 | 0,93083 | 0,94712 | 0,92777 | 0,98283 |
| Avant vol, six informations | 0,79563 | 0,80073 | 0,79519 | 0,86420 |

- **Wi-Fi à 0.** Dans l’entraînement, 99,74 % des 3 103 passagers concernés sont satisfaits. Écarter ce signal ne change pas de façon détectable les prédictions des autres passagers : l’intervalle à 95 % de l’écart de F1 macro va de −0,0010 à 0,0008. Nous conservons donc le signal et l’application avertit l’utilisateur lorsque le Wi-Fi vaut 0.
- **Monotonie.** Sur 2 000 passagers de validation, gagner un point pour l’embarquement en ligne fait parfois baisser la probabilité de plus de 5 points chez 17,8 % d’entre eux. Imposer la monotonie supprime ces baisses mais coûte entre 0,0137 et 0,0185 de F1 macro hors Wi-Fi à 0.
- **Avant vol.** Avec le sexe, la fidélité, le motif, la classe, l’âge et la distance, le modèle dépasse la règle « classe affaires et voyage professionnel » (F1 macro de 0,76787). Il n’identifie toutefois aucun satisfait parmi les voyages personnels.

### Interactions et modèles rapides

Nous avons ajouté cinq interactions calculées ligne par ligne : le profil (motif, fidélité et classe), le Wi-Fi croisé avec l’embarquement en ligne, le Wi-Fi croisé avec le motif, la plus faible de ces deux notes numériques et le retard ajouté pendant le vol. Quatre répétitions de cinq plis sur les données d’ajustement donnent 20 comparaisons appariées avec le modèle retenu.

| Modèle | F1 macro moyen | Gain moyen | Plis gagnés | F1 macro de validation |
|---|---:|---:|---:|---:|
| LightGBM retenu | 0,96291 | | | 0,96472 |
| LightGBM et interactions | 0,96368 | +0,00078 | 17 sur 20 | 0,96463 |
| HistGradientBoosting et interactions | 0,96430 | +0,00140 | 20 sur 20 | 0,96516 |
| Moyenne des deux, avec interactions | 0,96447 | +0,00156 | 20 sur 20 | 0,96545 |

La moyenne des deux modèles apporte un gain régulier mais faible, d’environ 0,16 point. Sur la validation, l’intervalle à 95 % de l’écart contient zéro (−0,0002 à 0,0020). CatBoost, en trois plis, obtient 0,96154 sans interactions et 0,96169 avec elles, avec un ajustement plus long. Nous gardons LightGBM seul dans l’application : il s’ajuste et prédit plus vite, et ses contributions TreeSHAP expliquent chaque résultat.

## 15. Interprétabilité du modèle

Sur 3 000 réponses de validation, trois permutations par variable réduisent en moyenne le F1 macro de 0,171 pour le motif, 0,146 pour le Wi-Fi et 0,080 pour la fidélité. Parmi les services suivent l’embarquement en ligne et les bagages. TreeSHAP natif décompose les scores de 500 profils. Nous vérifions numériquement que la sigmoïde de la somme des contributions et de la référence restitue la probabilité. Une contribution dépend des autres caractéristiques.

![Contributions](results/figures/explainability/nuage.png)
![Passager classé satisfait](results/figures/explainability/cascade1.png)

## 16. Déploiement de l’application

Flask charge le pipeline joblib et utilise les métadonnées pour vérifier les saisies. Le formulaire HTML envoie les 22 entrées en JSON avec Fetch. La page affiche les deux probabilités, un indicateur SVG et les cinq variables dont la contribution TreeSHAP est la plus forte. Un avertissement apparaît lorsque le Wi-Fi vaut 0. Les analyses restent dans les carnets. Le profil incertain donne 49,84 % puis 99,99 % lorsque toutes les notes sont portées à 5. Ce profil d’entraînement illustre une simulation, sans valeur de preuve indépendante.

## 17. Limites et perspectives

L’exactitude atteint 96,39 % chez les femmes et 96,59 % chez les hommes, 95,76 % entre 19 et 30 ans et 97,18 % entre 46 et 60 ans. Elle descend à 94,08 % chez les clients non fidèles. Les 467 faux négatifs en économie méritent un examen des taux d’erreur conditionnels. Ces constats ne prouvent ni équité ni discrimination. Nous proposons une validation externe et temporelle, un contrôle de l’étalonnage par groupe et une étude sans attributs sensibles.

L’exactitude masque des écarts de rappel. Sur la validation, le modèle retenu reconnaît les satisfaits dans les proportions suivantes, avec un intervalle de Wilson à 95 %.

| Groupe | Satisfaits | Rappel | Intervalle à 95 % |
|---|---:|---:|---:|
| Voyage professionnel | 8 398 | 97,3 % | 96,9 à 97,6 % |
| Voyage personnel | 607 | 61,0 % | 57,0 à 64,8 % |
| Classe affaires | 6 919 | 98,8 % | 98,5 à 99,0 % |
| Classe économique | 1 700 | 80,1 % | 78,2 à 81,9 % |
| 18 ans ou moins | 302 | 80,8 % | 76,0 à 84,8 % |
| Client non fidèle | 895 | 88,2 % | 85,9 à 90,1 % |

Le principal défaut concerne les voyages personnels, où environ 39 % des satisfaits sont manqués. Un seuil propre à ce groupe, choisi par validation croisée sur l’ajustement (0,70), porte le F1 macro global de 0,9647 à 0,9653 mais abaisse ce rappel à 59,8 %. Un seuil plus bas augmenterait le rappel, au prix de faux positifs supplémentaires et d’un F1 macro plus faible. Nous gardons le seuil unique de 0,5.

## 18. Conclusion générale

Les réponses détaillées permettent de reproduire avec précision une appréciation globale dans cette enquête. Les interactions captées par les arbres sont utiles. La modification des notes permet d’explorer des hypothèses à vérifier ensuite par une étude adaptée.

## 19. Bibliographie et références

- TJ Klein, [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction), données et dictionnaire.
- Breiman, 2001, Random Forests, Machine Learning 45, 5–32.
- Chen et Guestrin, 2016, XGBoost, KDD.
- Ke et coll., 2017, LightGBM, NeurIPS.
- Lundberg et Lee, 2017, A Unified Approach to Interpreting Model Predictions, NeurIPS.
- [Scikit-learn, validation croisée](https://scikit-learn.org/stable/modules/cross_validation.html).
