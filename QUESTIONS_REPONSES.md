# SkyPredict · Questions de soutenance

## 1. Pourquoi cette enquête ?

Elle combine des variables numériques, des catégories et des notes ordinales avec une réponse observable. Elle permet de comparer plusieurs méthodes et de discuter les limites des questionnaires.

## 2. Pourquoi une classification ?

Nous prédisons deux catégories. La probabilité est continue, mais la décision finale prend la valeur 0 ou 1.

## 3. Pourquoi enlever l’identifiant ?

Chaque identifiant est unique dans l’entraînement. Une coupure sur ce numéro pourrait exploiter l’ordre de collecte sans décrire le service.

## 4. Pourquoi préserver le test ?

Il sert à mesurer la généralisation après le choix des réglages. Le réutiliser pour choisir un modèle rendrait la mesure optimiste.

## 5. Quelle chronologie avez-vous suivie ?

Un essai initial a utilisé 25 % de validation par défaut. Après l’évaluation finale, nous avons corrigé la séparation à 20 % et relancé le classement sans utiliser les scores de test comme critère. La configuration est restée identique. Nous avons conservé le seul résultat final disponible.

## 6. Qu’est-ce qu’une fuite de données ?

C’est l’utilisation au moment de l’apprentissage d’une information qui devrait être réservée. Ajuster la médiane sur toutes les lignes avant validation croisée en serait un exemple.

## 7. Pourquoi stratifier ?

Nous conservons environ 43,33 % de satisfaits dans les deux partitions internes pour rendre les scores comparables.

## 8. Pourquoi des indicateurs binaires ?

Ils représentent une catégorie sans inventer une distance entre les modalités. L’encodeur ignore les modalités inconnues et le formulaire restreint la saisie.

## 9. Pourquoi standardiser ?

La pénalisation de la régression dépend de l’échelle des coefficients. Les arbres comparent des seuils qui conservent leur ordre après standardisation.

## 10. Pourquoi utiliser la médiane ?

Elle est peu sensible aux retards extrêmes. Nous l’apprenons dans chaque pli. Cette imputation peut toutefois masquer une absence informative.

## 11. Que signifie une note nulle ?

La source précise « non applicable » pour le Wi-Fi. Pour les autres services, le sens reste incertain. Les valeurs brutes sont conservées.

## 12. Pourquoi conserver les valeurs extrêmes ?

Un retard inhabituel peut être réel. Les bornes interquartiles signalent les cas à examiner sans prouver une erreur.

## 13. Qu’est-ce que l’ingénierie des variables ?

Elle transforme les données disponibles en indicateurs pertinents. Le retard récupéré se calcule en soustrayant le retard à l’arrivée de celui au départ.

## 14. Que montre l’ablation ?

Avec le même LightGBM, les douze variables supplémentaires font passer le F1 macro de validation de 0,96472 à 0,96365. Leur intérêt prédictif n’est pas démontré.

## 15. Comment fonctionne la régression logistique ?

Une sigmoïde convertit une combinaison linéaire des entrées en probabilité. Les interactions complexes nécessitent des termes explicites.

## 16. Que mesure Gini ?

L’impureté d’un nœud vaut un moins la somme des proportions de classe au carré. Elle est nulle dans une feuille pure.

## 17. Comment fonctionne une forêt aléatoire ?

Elle ajuste plusieurs arbres sur des tirages avec remise et limite les variables candidates à chaque coupure. Elle moyenne ensuite leurs probabilités.

## 18. Quelle différence entre bagging et boosting ?

Le bagging agrège des modèles entraînés séparément. Le boosting ajoute séquentiellement des modèles en fonction des erreurs restantes.

## 19. Comment fonctionne XGBoost ?

Il utilise les dérivées de premier et second ordre de la perte pour évaluer les coupures, avec régularisation des poids et de la complexité.

## 20. Que distingue LightGBM ?

Il regroupe les valeurs en histogrammes et développe la feuille offrant le gain maximal. Le nombre de feuilles et la profondeur limitent la complexité.

## 21. Comment détecter le surapprentissage ?

On compare apprentissage et validation. La forêt atteint presque 100 % en entraînement contre 96,24 % en validation. Le succès sur les données vues surestime donc la généralisation.

## 22. À quoi servent les trois plis ?

Chaque tiers sert successivement à évaluer un modèle ajusté sur les deux autres. La dispersion donne une indication de stabilité, sans constituer un intervalle de confiance.

## 23. Pourquoi l’exactitude seule est-elle insuffisante ?

La référence atteint 56,67 % en ignorant tous les satisfaits. Le rappel positif révèle immédiatement ce défaut.

## 24. Comment distinguer précision et rappel ?

La précision concerne les prédictions positives correctes parmi les annonces positives. Le rappel concerne les satisfaits retrouvés parmi les véritables satisfaits.

## 25. Comment calcule-t-on le F1 ?

C’est la moyenne harmonique de la précision et du rappel, soit 2PR/(P+R). Une valeur faible de l’un pénalise fortement le résultat.

## 26. Pourquoi le F1 macro ?

Il accorde le même poids aux deux classes. Le F1 pondéré utilise leurs effectifs et le F1 positif se limite aux satisfaits.

## 27. Que signifie une AUC de 0,99554 ?

Un satisfait tiré au hasard reçoit presque toujours un score supérieur à celui d’un passager de l’autre classe. Cela ne garantit pas un bon étalonnage.

## 28. Comment lire la matrice de confusion ?

Les lignes indiquent les réponses réelles et les colonnes les prédictions. Les 282 faux positifs et 631 faux négatifs se trouvent hors diagonale.

## 29. Pourquoi le seuil de 0,5 ?

C’est la règle prédéfinie pour cette expérience. Si manquer une insatisfaction coûte cher, on pourrait étudier un seuil plus élevé sur une validation future.

## 30. Que signifie optimiser les hyperparamètres ?

Nous comparons par validation croisée des réglages externes à l’ajustement, comme la profondeur et le taux d’apprentissage. Le mode rapide teste deux combinaisons par finaliste.

## 31. Pourquoi retenir LightGBM ?

La moyenne des F1 macro de validation et de validation croisée vaut 0,963581 contre 0,963579 pour XGBoost. Ce quasi-ex æquo impose de rester prudent.

## 32. Pourquoi ne pas conclure à une différence significative ?

L’écart entre les finalistes est bien inférieur à la dispersion entre plis. De plus, les mêmes plis servent à la recherche. Une validation externe serait préférable.

## 33. Que fait TreeSHAP ?

Il répartit l’écart à un score de référence entre les variables d’un modèle d’arbres. Nous vérifions que la sigmoïde de la somme restitue la probabilité.

## 34. Pourquoi les classements d’importance diffèrent-ils ?

La fréquence de coupure, la perte après permutation et la contribution moyenne absolue mesurent des choses différentes. Les variables corrélées compliquent leur interprétation.

## 35. Comment rechargez-vous le modèle ?

Joblib sérialise le pipeline complet. L’application le charge en mémoire et les tests comparent les probabilités après rechargement. Il faut utiliser un fichier de confiance.

## 36. Comment Flask communique-t-il avec le modèle ?

Le navigateur transmet les 22 champs à POST /predict. Flask valide les valeurs, appelle le pipeline déjà chargé et renvoie la classe et les probabilités au format JSON.

## 37. Peut-on utiliser SkyPredict avant le vol ?

Le retard à l’arrivée et les notes de service ne sont alors pas disponibles. Il faudrait entraîner et évaluer un autre pipeline avec les seules informations connues au départ.

## 38. Changer une note démontre-t-il une causalité ?

Le modèle recalcule une probabilité conditionnelle après modification des entrées. Une intervention réelle pourrait aussi changer d’autres notes. Une étude expérimentale serait nécessaire.

## 39. Comment examiner les biais ?

Nous comparons le rappel, les faux positifs et l’étalonnage selon le sexe, l’âge, la classe, la fidélité et le motif, avec des intervalles de Wilson à 95 %. Le rappel des satisfaits est de 97,3 % en voyage professionnel et de 61,0 % en voyage personnel. Ces écarts décrivent les erreurs du modèle sans prouver une discrimination.

## 40. Quelle serait la prochaine étape ?

Tester sur une autre compagnie et une période récente, vérifier l’étalonnage, puis définir les coûts des deux types d’erreurs avec les utilisateurs.

## 41. Quel est le principal point faible du modèle ?

Les voyages personnels. Seuls 10 % environ de ces passagers sont satisfaits et le modèle en manque 39 %. L’exactitude globale de 96,5 % masque ce défaut. Le seuil spécifique qui maximise le F1 macro n’améliore pas ce rappel. Un seuil plus bas en retrouverait davantage, au prix de faux positifs supplémentaires.

## 42. Pourquoi un Wi-Fi à 0 donne-t-il presque toujours « satisfait » ?

Dans l’entraînement, 99,74 % de ces passagers sont satisfaits. Le modèle apprend cette régularité, dont nous ignorons l’origine. La retirer ne change pas de façon détectable les autres prédictions. Nous la conservons et l’application affiche un avertissement.

## 43. Une meilleure note peut-elle faire baisser la probabilité ?

Oui, pour certains passagers, car le modèle n’impose aucun sens aux notes. Une version monotone supprime ces baisses mais perd entre 0,0137 et 0,0185 de F1 macro hors Wi-Fi à 0. Nous avons privilégié la performance.

## 44. Avez-vous essayé de prédire avant le vol ?

Oui, avec six informations connues au départ. Le F1 macro de validation atteint 0,796, contre 0,768 pour une règle simple. Le modèle ne reconnaît aucun satisfait en voyage personnel. Nous ne l’avons pas intégré à l’application.

## 45. Avez-vous cherché un modèle plus performant ?

Oui. Nous avons testé cinq interactions, HistGradientBoosting, CatBoost et une moyenne de LightGBM et HistGradientBoosting. Cette moyenne gagne sur 20 plis sur 20, mais de 0,16 point seulement. LightGBM seul reste plus rapide et plus simple à expliquer. Les scores proches de toutes ces méthodes suggèrent que nous approchons de la limite de ces données.
