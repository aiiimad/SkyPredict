from .core import *

LIB = dict(zip(COLS, """Sexe|Type de client|Motif du voyage|Classe de voyage|Âge|Distance du vol|Retard au départ (minutes)|Retard à l'arrivée (minutes)|Qualité du Wi-Fi à bord|Adéquation des horaires de départ et d'arrivée|Facilité de réservation en ligne|Emplacement de la porte d'embarquement|Restauration et boissons|Embarquement en ligne|Confort du siège|Divertissement à bord|Service à bord|Espace pour les jambes|Gestion des bagages|Service d'enregistrement|Service pendant le vol|Propreté""".split('|')))
VALEURS = dict(zip('Male|Female|Loyal Customer|disloyal Customer|Business travel|Personal Travel|Business|Eco|Eco Plus|satisfied|neutral or dissatisfied'.split('|'),
    'Homme|Femme|Client fidèle|Client non fidèle|Voyage professionnel|Voyage personnel|Classe affaires|Classe économique|Classe économique supérieure|Satisfait|Neutre ou insatisfait'.split('|')))
CLASSES = [VALEURS[k] for k in TARGET]
LIB.update(VALEURS)
LIB.update(unnamed_0='Indice source',id='Identifiant',satisfaction='Satisfaction du passager',target='Satisfaction',model='Modèle',train='Exactitude entraînement',accuracy='Exactitude',precision='Précision',recall='Rappel',macro='F1 macro',weighted='F1 pondéré',auc='Aire sous la courbe ROC',gap='Écart',fit_s='Entraînement (s)',infer_s='Prédiction (s)',rank_score='Critère de sélection',dummy='Modèle de référence',logistic_regression='Régression logistique',decision_tree='Arbre de décision',random_forest='Forêt aléatoire',lightgbm='LightGBM',xgboost='XGBoost',feature='Variable',effect='Effet',statistic='Statistique',label='Classe',neutral_or_dissatisfied='P(neutre ou insatisfait)',service='Note moyenne',comfort='Confort moyen',staff='Personnel',digital='Services numériques',low='Notes faibles',excellent='Notes excellentes',spread='Dispersion',peak='Retard maximal',recovery='Minutes récupérées',severe='Retard important',precision_macro='Précision macro',recall_macro='Rappel macro',f1_macro='F1 macro',roc_auc='AUC',count='Effectif',unique='Modalités',top='Mode',freq='Fréquence',mean='Moyenne',std='Écart-type',support='Effectif',truth='Classe réelle',prediction='Classe prédite',probability='Probabilité',importance='Importance',group='Groupe',errors='Erreurs')
LIB.update({'macro avg':'Moyenne macro','weighted avg':'Moyenne pondérée','f1-score':'Score F1','0':CLASSES[0],'1':CLASSES[1]})
for c in CAT:
    for v in VALEURS:
        LIB[c+'_'+v] = LIB[c]+' · '+VALEURS[v]


def fr(k):
    if isinstance(k,str):
        for suffix,label in [('_extra',' + variables'),('_tuned',' optimisé'),('_mean',' · moyenne CV'),('_sd',' · écart-type CV')]:
            if k.endswith(suffix):
                return fr(k[:-len(suffix)])+label
        if k.startswith('log_'):
            return 'Log '+fr(k[4:])
    return LIB.get(k,k)


def afficher(d):
    d = d.copy()
    for c in d.select_dtypes(include=['object','string','category']):
        d[c] = d[c].map(fr)
    if 'satisfied' in d and 'label' in d:
        d = d.rename(columns={'satisfied':'P(satisfait)'})
    return d.rename(columns=fr,index=fr).rename_axis(index=fr(d.index.name),columns=fr(d.columns.name))


def pct(x):
    return f'{100*x:.2f} %'.replace('.',',')

