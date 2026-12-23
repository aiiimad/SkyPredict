# SkyPredict

**Anticipez la satisfaction de vos passagers**

SkyPredict estime après le vol si un passager est satisfait ou neutre ou insatisfait. Le formulaire recueille huit caractéristiques du passager et du vol et quatorze notes. Les trois profils d’exemple appellent le même modèle que la saisie manuelle. Aucune donnée de formulaire n’est enregistrée.

## Installation et lancement

```bash
git clone https://github.com/aiiimad/SkyPredict.git
cd SkyPredict
```

Sous Windows PowerShell avec CPython 3.14 standard 64 bits, utiliser les commandes suivantes.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Sous Linux ou macOS, prévoir OpenMP (libgomp sous Linux, libomp via Homebrew sous macOS).

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Ouvrir [SkyPredict](http://127.0.0.1:5000). Arrêter le serveur local avec Ctrl+C. Le modèle est fourni. Aucun téléchargement de données ni entraînement n’est requis pour l’application. Sur la machine de soutenance déjà configurée, lancer directement `.\.venv\Scripts\python.exe app.py`.

## Architecture et technologies

- `app.py` expose la page GET /, le contrôle GET /health et la prédiction JSON POST /predict dans Flask. Le serveur local écoute sur 127.0.0.1, sans débogage.
- `templates/index.html` et `static/` regroupent HTML, CSS, JavaScript natif, Fetch et les SVG locaux.
- `models/best_model.joblib`, `model_metadata.json` et `results/metrics/exemples.csv` permettent l’inférence hors connexion. Charger uniquement des fichiers joblib de confiance.
- `src/` contient le prétraitement, les traductions, l’apprentissage, l’évaluation, l’explication et les prédictions. Le pipeline scikit-learn utilise pandas, NumPy et LightGBM. Les expériences utilisent aussi XGBoost, SciPy, Matplotlib et Seaborn.
- `notebooks/` contient six carnets Jupyter exécutés, de l’exploration à l’exportation. `results/` conserve graphiques, rapports et métriques.

## Tests

```bash
python -m pytest tests/test_flask.py
python -m pip install playwright==1.66.1
python tests/demarrage.py
```

La seconde vérification nécessite Microsoft Edge ou Google Chrome et le port 5000 libre. Elle démarre le serveur, contrôle trois largeurs d’écran et arrête le serveur. Pour la suite complète, installer aussi les deux CSV décrits ci-dessous et lancer `python -m pytest`.

## Données et entraînement facultatif

Télécharger [Airline Passenger Satisfaction de TJ Klein](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) puis placer les fichiers originaux dans `data/raw/train.csv` et `data/raw/test.csv`. Respecter les conditions indiquées par la source. Les fichiers individuels de validation et d’erreurs ainsi que les modèles intermédiaires restent locaux.

```bash
python run_pipeline.py --fast
python carnets.py
```

Le mode rapide teste deux configurations par finaliste. Le mode `--full` en teste huit. Ces opérations remplacent les artefacts locaux. Elles sont nécessaires pour reconstruire les résultats intermédiaires depuis un clone. Les carnets livrés se lisent directement sans réexécution. Les commentaires décrivent l’expérience rapide et devront être révisés pour une autre expérience.

### Expériences de fiabilité

```bash
python -m src.fiabilite
```

Cette commande nécessite les CSV originaux. Elle compare cinq modèles sur la validation, sans lire le test ni remplacer le modèle livré : le modèle actuel, une version avec cinq interactions, une version sans l’artefact du Wi-Fi à zéro, une version monotone selon les notes et un modèle « avant vol » limité à six informations connues au départ. Elle mesure aussi le rappel, les faux positifs et l’étalonnage par groupe. Les résultats vont dans `results/metrics/fiabilite*.csv`.

```bash
python -m src.rapide
python -m src.rapide gain
```

La première commande compare LightGBM, HistGradientBoosting et CatBoost (facultatif, `pip install catboost`), avec et sans interactions. La seconde mesure le gain sur 20 plis et sur la validation. Les résultats vont dans `results/metrics/rapide*.csv`.

## Résultats

Sur 103 904 observations d’entraînement initial, nous réservons 20 781 lignes à la validation. Le critère est la moyenne du F1 macro de validation et du F1 macro moyen sur trois plis. Le rapport précise la correction du premier découpage et la chronologie de l’évaluation.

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

Le modèle LightGBM optimisé, réajusté sur les 103 904 lignes, atteint sur 25 976 passagers de test **96,49 % d’exactitude**, **96,42 % de F1 macro** et **0,99554 d’AUC**. Le profil incertain donne 49,84 % de probabilité estimée de satisfaction. Modifier une note décrit une réaction du modèle. Une étude complémentaire serait nécessaire pour établir un effet causal.

## Répartition des responsabilités

| Membre | Responsabilités |
|---|---|
| Othmane | Analyse exploratoire des données et analyse statistique |
| Amine | Prétraitement, ingénierie des variables et entraînement des modèles classiques |
| Aimad | Entraînement des modèles avancés et exportation du modèle |
| Yassine | Optimisation des hyperparamètres, évaluation et interprétabilité |
| Obaid | Développement de l’interface Flask et intégration du modèle |

## Collaboration Git

Après clonage, remplacer Aimad par le nom exact de sa branche parmi Aimad, Othmane, Amine, Yassine et Obaid.

```bash
git fetch origin
git switch Aimad
git pull --ff-only
git status
```

Ajouter uniquement les fichiers utiles avec `git add`, vérifier `git diff --cached`, puis créer un commit en français et lancer `git push`. Ouvrir une demande de fusion vers main sur GitHub. En cas de divergence, examiner les changements avec l’équipe avant de fusionner. Ne jamais publier les secrets, les CSV bruts ou l’environnement virtuel.

[Rapport](RAPPORT_PROJET.md) · [Guide de soutenance](GUIDE_SOUTENANCE.md) · [Scénarios](SCENARIOS_DEMONSTRATION.md) · [Questions](QUESTIONS_REPONSES.md)
