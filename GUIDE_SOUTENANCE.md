# SkyPredict · Soutenance de dix minutes

## Répartition proposée

Chaque personne dispose de deux minutes, transitions comprises. Aimad présente les diapositives 1 à 3, Othmane les 4 et 5, Amine les 6 et 7, Yassine les 8 et 9, Obaid les 10 à 12. Cette proposition concerne uniquement la prise de parole.

Avant la séance, lancer Flask avec `python app.py`, ouvrir les carnets 05 et 06 et garder les [scénarios](SCENARIOS_DEMONSTRATION.md) accessibles. Les chemins des visuels partent de `results/figures/`. Les paragraphes en citation forment le script continu. Répéter au chronomètre en incluant les manipulations.

## 1. Page de garde · 0:00–0:35

Afficher « Prédiction de la satisfaction des passagers aériens à l'aide des techniques d'apprentissage automatique ». Retenir **2 classes**.

Visuel recommandé — Accueil de SkyPredict

> Bonjour. Nous allons vous présenter SkyPredict. Imaginez qu’un passager évalue le confort, le Wi-Fi et les services de son vol, mais laisse vide la question de satisfaction générale. Pouvons-nous estimer sa réponse et expliquer cette estimation ? Nous avons étudié cette question avec une enquête aérienne. Notre équipe réunit Aimad, Othmane, Amine, Yassine et Obaid.

## 2. Contexte et problématique · 0:35–1:20

Afficher « Distinguer estimation, explication et simulation ». Retenir **0 et 1**.

Visuel recommandé — Formulaire de prédiction

> Nous avons choisi une classification supervisée. Dans les données historiques, nous connaissons la réponse globale. Nous attribuons la valeur un aux clients satisfaits et zéro aux autres. Le regroupement des clients neutres et insatisfaits est une contrainte de la source. Nous ne pouvons donc pas repérer séparément une forte insatisfaction. Autre précision importante, le passager connaît déjà son retard à l’arrivée et a évalué les services. Notre estimation intervient après le vol. Une prévision avant le départ demanderait un autre modèle.

## 3. Présentation du jeu de données · 1:20–2:00

Afficher « Source Kaggle, entrées et partitions ». Retenir **103 904 et 25 976**.

Visuel recommandé — eda/target.png

> Le jeu comprend près de cent trente mille observations. Nous avons conservé les deux fichiers fournis. Le premier sert à explorer, entraîner et comparer les approches. Le deuxième sert à l’évaluation finale. Parmi les vingt-deux entrées, quatorze décrivent la qualité des services. Nous avons aussi l’âge, le sexe, le type de client, le motif, la classe, la distance et les deux retards. Othmane va montrer ce que les réponses révèlent.

## 4. Analyse exploratoire · 2:00–3:00

Afficher « Comparer les proportions par groupe ». Retenir **69,43 % et 18,61 %**.

Visuel recommandé — eda/rates0.png

> Regardons les barres turquoise. Dans chaque groupe, nous calculons la part des passagers satisfaits. En classe affaires, cette proportion est proche de sept sur dix. En économie, elle est inférieure à deux sur dix. Le motif du voyage compte aussi. Nous observons environ 58 % de satisfaction pour un voyage professionnel et 10 % pour un voyage personnel. Ces caractéristiques peuvent aller ensemble. Nous ne pouvons donc pas attribuer tout l’écart au siège ou au tarif. Enfin, la satisfaction passe de 47 % quand l’avion arrive sans retard à environ 36 % à partir d’une heure de retard. Il s’agit encore d’une association.

## 5. Prétraitement des données · 3:00–4:00

Afficher « Identifiants, médiane et codage ». Retenir **310 valeurs manquantes**.

Visuel recommandé — eda/missing.png

> Nous avons retiré l’indice et l’identifiant, qui ne décrivent pas l’expérience. Il manque 310 retards à l’arrivée. Nous utilisons la médiane parce que quelques retards très longs peuvent tirer la moyenne vers le haut. Pour les catégories, nous créons une colonne par modalité. Cela évite d’imposer un ordre artificiel entre les types de voyage. La régression logistique reçoit aussi des mesures standardisées. Nous intégrons ces opérations dans un pipeline. Ainsi, dans chaque pli, le modèle estime la médiane et les autres paramètres uniquement à partir des lignes disponibles pour l’apprentissage. Amine va maintenant expliquer notre expérience sur les notes.

## 6. Ingénierie des variables · 4:00–5:00

Afficher « Résumés des notes, récupération du retard et ablation ». Retenir **0,96472 puis 0,96365**.

Visuel recommandé — Carnet 03, tableau final

> Nous avons construit douze variables supplémentaires. Par exemple, si le départ a quarante minutes de retard et l’arrivée quinze, le vol a récupéré vingt-cinq minutes. Nous avons aussi résumé le confort et les services numériques. Pour le Wi-Fi, la documentation indique que zéro signifie non applicable. Nous gardons tous les zéros dans les entrées et testons des moyennes calculées sur les notes de un à cinq. Nous comparons ensuite deux versions du même modèle sur les mêmes passagers. Le F1 macro baisse légèrement avec les résumés. Nous gardons donc les données originales. Cette expérience nous évite de compliquer inutilement le déploiement.

## 7. Algorithmes utilisés · 5:00–6:00

Afficher « Référence, modèle linéaire, arbre et ensembles ». Retenir **6 modèles, référence à 56,67 %**.

Visuel recommandé — evaluation/accuracy.png

> Notre première méthode répond toujours par la classe la plus fréquente. Elle réussit dans environ 57 % des cas sans reconnaître un seul satisfait. La régression logistique combine les variables avec des poids puis transforme la somme en probabilité. Un arbre apprend des règles successives, par exemple en séparant certaines notes. Une forêt moyenne plusieurs arbres différents pour réduire la sensibilité à l’échantillon. Enfin, XGBoost et LightGBM ajoutent les arbres successivement. Chacun contribue à corriger les erreurs qui restent. Ces méthodes sont adaptées aux interactions entre le motif du voyage et les notes. Yassine va expliquer comment nous les avons départagées.

## 8. Entraînement et optimisation · 6:00–6:55

Afficher « Découpage stratifié, trois plis et recherche ». Retenir **83 123 et 20 781**.

Visuel recommandé — evaluation/cv.png

> Nous réservons vingt pour cent du premier fichier pour la validation. La stratification conserve les proportions des deux réponses. Sur les quatre-vingts pour cent restants, nous utilisons trois plis. Chaque partie sert une fois à l’évaluation interne. La recherche rapide teste deux configurations pour chacun des deux finalistes. Nous donnons autant de poids au F1 macro de validation qu’à sa moyenne sur les plis. Les résultats sont extrêmement proches. LightGBM arrive juste devant et s’ajuste plus rapidement. XGBoost prédit plus vite. L’écart entre les scores reste inférieur à leur variation entre plis.

## 9. Évaluation et comparaison des modèles · 6:55–8:00

Afficher « Matrice finale et coût des deux erreurs ». Retenir **96,49 % et 96,42 %**.

Visuel recommandé — evaluation/test.png

> Le F1 combine précision et rappel. Nous le calculons pour chaque classe, puis nous prenons la moyenne afin que les deux classes aient le même poids. Une fois la configuration fixée, nous réentraînons sur tout le premier fichier. Sur le test, nous obtenons environ 96,5 % d’exactitude et 96,4 % de F1 macro. Regardons les erreurs. Dans 282 cas, le modèle annonce une satisfaction alors que le passager a répondu neutre ou insatisfait. Une compagnie pourrait manquer un client à écouter. À l’inverse, 631 passagers satisfaits sont classés dans l’autre groupe. Le coût de ces erreurs dépend de l’usage. Obaid va maintenant expliquer une décision individuelle.

## 10. Interprétabilité du meilleur modèle · 8:00–8:40

Afficher « Importance globale et contributions locales ». Retenir **500 profils**.

Visuel recommandé — explainability/cascade1.png

> Quand nous mélangeons le Wi-Fi entre les passagers, le score diminue fortement. Cette variable est donc utile au modèle. Pour un passager particulier, TreeSHAP part d’une valeur de référence et répartit l’écart entre les variables. Ici, les barres turquoise augmentent le score et les barres orange le diminuent. Les contributions s’additionnent avant la transformation en probabilité. Ce graphique explique le calcul du modèle.

## 11. Démonstration de l’application · 8:40–9:30

Afficher « Profil incertain puis simulation ». Retenir **49,84 %**.

Visuel recommandé — Formulaire Flask en direct

> Je choisis « Cas incertain », puis « Continuer » et « Prédire la satisfaction ». La probabilité estimée est légèrement inférieure à cinquante pour cent. Le modèle affiche donc neutre ou insatisfait. Observez à quel point cette décision est proche du seuil. Je choisis « Modifier les informations », puis « Continuer ». Je modifie uniquement la note du Wi-Fi et je relance la prédiction. Je compare la nouvelle probabilité au résultat précédent. Les autres données sont identiques. Nous pouvons rétablir le profil initial. Cette expérience indique comment notre modèle réagit à une autre réponse. Elle ne dit pas ce qui arriverait si la compagnie changeait réellement son service.

## 12. Conclusion et perspectives · 9:30–10:00

Afficher « Validité externe, équité et prochaine étude ». Retenir **61 % de rappel en voyage personnel**.

Visuel recommandé — Tableau des rappels, section 17 du rapport

> Pour conclure, les réponses détaillées permettent de retrouver assez précisément l’avis global dans cette enquête. Mais la moyenne cache un point faible. Sur la validation, le modèle reconnaît 97 % des satisfaits en voyage professionnel, contre 61 % en voyage personnel. Nous aimerions vérifier cet écart sur une autre compagnie et des vols récents. Merci de votre attention. Nous sommes prêts à répondre à vos questions.

## Si le professeur demande la chronologie

Le premier découpage interne réservait 25 % par défaut. Nous l’avons corrigé à 20 % et relancé les comparaisons avec le même critère. Le gagnant et les paramètres sont restés identiques. L’évaluation finale avait déjà été calculée une fois et nous avons conservé ses résultats. Les mesures du premier essai sont archivées dans results/reports/pilote.

En cas de problème de projection, utiliser les figures intégrées aux carnets et la table des cinq profils. Ne pas relancer un entraînement pendant la séance.
