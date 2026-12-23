import nbformat as nb
from nbclient import NotebookClient
from src.predict import *

init = """# Nous retrouvons les modules depuis la racine ou le dossier des carnets.
import sys, warnings
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parent if Path.cwd().name=='notebooks' else Path.cwd()))
from src.predict import *
from IPython.display import Image, display
pd.set_option('display.show_dimensions',False)
pd.set_option('display.max_columns',40)
print('Environnement prêt · SkyPredict')
warnings.filterwarnings('ignore',message='X does not have valid feature names')
def figures(dossier,*noms):
    for nom in noms:
        display(Image(filename=str(F/dossier/(nom+'.png')),width=860))
def voir(d):
    display(afficher(d))
"""
def carnet(n,titre,intro,sections,fin):
    cells = [nb.v4.new_markdown_cell('# '+n[:2]+' — '+titre+'\n\n'+intro),nb.v4.new_code_cell(init)]
    for i,(nom,texte,code,lecture) in enumerate(sections,1):
        cells.extend([nb.v4.new_markdown_cell(f'## {i}. {nom}\n\n{texte}'),nb.v4.new_code_cell('# '+nom+'\n'+code),
                      nb.v4.new_markdown_cell('**Interprétation**\n\n'+lecture)])
    cells.append(nb.v4.new_markdown_cell('## Conclusion\n\n'+fin))
    doc = nb.v4.new_notebook(cells=cells)
    path = ROOT/'notebooks'/(n+'.ipynb')
    nb.write(doc,path)
    print(n,flush=True)
    NotebookClient(doc,timeout=180,kernel_name='python3').execute()
    nb.write(doc,path)

zero = """La [fiche Kaggle](https://www.kaggle.com/teejmahal20/airline-passenger-satisfaction/activity) définit le zéro du Wi-Fi comme « non applicable ». Pour les autres services, nous ne connaissons pas sa signification exacte. Nous gardons les zéros bruts et testons des résumés limités aux notes de 1 à 5 pour éviter de confondre une éventuelle absence de réponse avec une mauvaise note."""
constats = """Sur 103 904 réponses, 45 025 sont positives (43,33 %). Les 58 879 autres fixent la référence à 56,67 %. Nous comptons 310 retards à l’arrivée manquants (0,30 %) et aucun identifiant répété.

- En affaires, 69,43 % des passagers sont satisfaits, contre 18,61 % en économie et 24,61 % en économie supérieure.
- Le motif professionnel est associé à 58,26 % de satisfaction, le motif personnel à 10,17 %.
- Les clients fidèles atteignent 47,73 %, les autres 23,67 %.
- Une arrivée sans retard correspond à 47,28 %, un retard d’au moins une heure à 35,62 %.
- Pour l’embarquement en ligne, les notes 3, 4 et 5 correspondent à 13,57 %, 62,30 % et 87,18 %.
- Les 2 428 zéros d’embarquement correspondent à 55,64 %, contre 13,78 % pour la note 1.
- Les deux retards sont fortement corrélés (0,965). Nous éviterons d’interpréter leurs contributions isolément.
- Le V de Cramér du sexe (0,012) est très inférieur à celui de la classe (0,505). Ces associations ne démontrent aucune causalité."""
carnet('01_Analyse_Exploratoire','Analyse exploratoire des données',
f"""Nous étudions l’[enquête de satisfaction]({SOURCE}) pour caractériser les réponses après vol. Nous réservons le test. La cible vaut 1 pour un passager satisfait et 0 pour une réponse neutre ou insatisfaite. Nous cherchons à repérer les services à examiner et les risques de biais.""",[
('Dictionnaire et structure','Nous identifions le rôle, le type et la diversité de chaque champ avant tout calcul.',
"""d = raw()
x,y = load()
roles = ['Indice à exclure','Identifiant à exclure']+['Catégorie','Catégorie','Années','Catégorie','Catégorie','Distance en unités source']+['Note de service de 0 à 5']*14+['Minutes']*2+['Cible binaire']
print(d.shape, round(d.memory_usage(deep=True).sum()/2**20,2),'Mio')
voir(pd.DataFrame({'Rôle':roles,'Type':d.dtypes.astype(str),'Modalités':d.nunique()}))
for a in (d.head(),d.tail(),d.sample(4,random_state=42),d.describe().T,d[CAT+['satisfaction']].describe().T): voir(a)""",
'Nous distinguons 22 entrées, deux colonnes techniques et une cible. Les notes sont ordinales. Une différence d’un point peut avoir un sens différent selon le service.'),
('Qualité des réponses','Nous recherchons les doublons, modalités inattendues, retards négatifs et notes hors échelle.',
"""voir(pd.DataFrame({'Absences':d.isna().sum(),'%':100*d.isna().mean(),'Zéros':d.eq(0).sum()}))
print('Doublons complets, identifiants répétés, profils répétés',d.duplicated().sum(),d.id.duplicated().sum(),x.duplicated().sum())
for c in CAT: print(fr(c),list(map(fr,d[c].unique())), 'inconnues', (~d[c].isin(VALEURS)).sum())
print('Notes invalides',(~d[RATING].isin(range(6))).sum().sum(),'Valeurs négatives',(d[NUM]<0).sum().sum())
figures('eda','missing')""",zero),
('Distribution de la cible','Nous mesurons le déséquilibre et le niveau minimal à dépasser.',
"""voir(d.satisfaction.value_counts().rename('Effectif').to_frame().assign(Pourcentage=lambda a:100*a.Effectif/len(d)))
figures('eda','target')""",'La classe majoritaire représente 56,67 %. Nous stratifierons la séparation et donnerons le même poids aux deux classes dans le F1 macro.'),
('Distributions et extrêmes','Nous utilisons des histogrammes et des boîtes à moustaches. Les bornes de Tukey se trouvent à 1,5 intervalle interquartile des quartiles.',
"""q = x[NUM].quantile([.25,.75])
m = 1.5*(q.iloc[1]-q.iloc[0])
voir(x[NUM].describe(percentiles=[.25,.5,.75,.95,.99]).T.assign(Extrêmes=((x[NUM]<q.iloc[0]-m)|(x[NUM]>q.iloc[1]+m)).sum()))
figures('eda','counts0','counts1','counts2','tails')""",'Les retards se concentrent près de zéro et présentent une longue queue à droite. Une perturbation importante reste plausible. Nous conservons ces observations.'),
('Taux par groupe','Nous divisons chaque effectif satisfait par la taille de son groupe. Les intervalles sont ouverts à gauche et fermés à droite.',
"""from src.eda import groups
g = groups(x)
for c in COLS:
    print(fr(c))
    voir(y.groupby(g[c],observed=True).agg(['size','mean']).rename(columns={'size':'Effectif','mean':'Part satisfaite'}))
figures('eda','rates0','rates1','rates2')""",'Le saut entre 3 et 4 pour l’embarquement suggère une relation non linéaire. Nous comparerons une approche linéaire et des arbres. Les catégories rares, parfois réduites à une réponse, sont fragiles.'),
('Relations multiples','Nous utilisons Pearson pour les mesures continues et Spearman pour les rangs des notes. Nous croisons classe, âge, motif et fidélité pour repérer les différences de composition.',
"""figures('eda','linear','ordinal','purpose','ages','loyalty','pairs')""",'Les retards évoluent ensemble. Dans les graphiques croisés, une cellule vide indique une combinaison absente. La comparaison par motif nuance la lecture des écarts bruts entre classes.'),
('Tests statistiques','Nous appliquons le khi-deux aux catégories et le test de Mann–Whitney aux mesures continues, souvent asymétriques. La taille d’effet est le V de Cramér puis la corrélation bisérielle de rang 2U/(n₁n₀) − 1, orientée vers les satisfaits.',
"""voir(table('association'))""",'Pour le sexe, p < 0,001 mais V ≈ 0,012. Le grand effectif facilite la détection de petits écarts. Les p affichés à zéro proviennent de limites numériques. Ces tests exploratoires supposent des observations indépendantes.')],constats+'\n\nNous passons au prétraitement.')


algos = """Nous utilisons le modèle majoritaire pour quantifier l’apport des variables. La régression logistique estime p = 1/(1 + exp(−(b + wᵀx))). La pénalisation règle l’amplitude des coefficients. Ce modèle rapide suppose une relation additive sur le log-rapport des chances.

L’arbre choisit une coupure réduisant l’impureté de Gini, G = 1 − Σ pᵢ². La profondeur maximale de 14 limite la mémorisation. La forêt moyenne les probabilités de 60 arbres ajustés sur des échantillons avec remise et des sous-ensembles aléatoires de variables. Elle réduit la variance au prix d’une lecture moins directe.

Le gradient boosting construit Fₘ = Fₘ₋₁ + η hₘ. Chaque arbre corrige les erreurs selon le gradient de la perte. XGBoost exploite aussi sa courbure et pénalise la complexité. LightGBM discrétise les mesures et développe prioritairement la feuille offrant le meilleur gain. Tous deux capturent les interactions, mais trop de feuilles ou d’itérations favorisent le surapprentissage."""
metriques = """La classe positive désigne les satisfaits. VP et VN sont les vrais positifs et négatifs. Un faux positif (FP) attribue à tort la satisfaction. Un faux négatif (FN) manque un satisfait.

- Exactitude = (VP + VN)/N, proportion totale de réponses correctes.
- Précision = VP/(VP + FP), fiabilité des annonces positives. Nous utilisons zéro si aucune réponse positive n’est prédite.
- Rappel = VP/(VP + FN), proportion des satisfaits reconnus.
- F1 = 2VP/(2VP + FP + FN). Nous calculons le F1 macro par moyenne simple des deux F1 et le F1 pondéré en proportion des effectifs.
- La courbe ROC relie rappel et FP/(FP + VN) selon le seuil. L’AUC estime P(score positif > score négatif) avec un demi-point pour une égalité. L’étalonnage compare probabilité annoncée et fréquence observée."""
carnet('02_Pretraitement_Donnees','Nettoyage et prétraitement des données','Nous préparons des entrées fiables et isolons les données servant à mesurer la généralisation.',[
('Séparation stratifiée','Nous normalisons la casse et les séparateurs des noms, puis sélectionnons explicitement les 22 entrées. Nous réservons 20 % de l’entraînement initial avec la graine 42.',
"""x,v,y,w = split()
assert set(x.index).isdisjoint(v.index)
print('Ajustement',len(x),pct(y.mean()),'Validation',len(v),pct(w.mean()))
print('Valeurs absentes avant transformation',x.isna().sum().sum())
figures('eda','missing')""",'Les 83 123 et 20 781 observations conservent environ 43,33 % de réponses positives. Aucun doublon de profil n’impose de suppression. Nous écartons l’indice et l’identifiant, sans justification prédictive.'),
('Transformation dans chaque pli','Nous traitons les notes hors domaine et mesures impossibles comme absentes. La médiane résiste aux longs retards. Nous utilisons le mode pour les catégories manquantes puis un indicateur par modalité avec neutralisation des modalités inconnues. Nous centrons et réduisons les nombres uniquement pour la régression pénalisée.',
"""from sklearn.linear_model import LogisticRegression
prep = pipeline(LogisticRegression(),scale=True)[:-1]
a = prep.fit_transform(x,y)
b = prep.transform(v)
print('Dimensions avant et après',x.shape,a.shape,'Absences restantes',np.isnan(b).sum())
voir(x.head(3).T)
voir(pd.DataFrame(a[:3],columns=prep[1].get_feature_names_out()).T)""",'Les seuils des arbres conservent leur ordre sans standardisation. Nous estimons tous les paramètres sur le pli d’ajustement pour éviter la fuite de données. '+zero)],'Nous disposons d’un prétraitement reproductible. Nous allons tester la valeur de résumés supplémentaires.')
carnet('03_Ingenierie_Variables','Ingénierie des variables','Nous testons si la synthèse des notes et des retards apporte une information plus facile à apprendre.',[
('Construction','Nous utilisons les 14 notes pour la moyenne, l’écart-type, les notes faibles (1 ou 2) et excellentes (5). Le confort regroupe siège, divertissement, jambes et propreté. Le numérique regroupe Wi-Fi, réservation et embarquement. Le personnel regroupe service à bord, bagages, enregistrement et service pendant le vol. Nous calculons le maximum des retards, les minutes récupérées (départ moins arrivée), un indicateur à partir de 60 minutes et les deux logarithmes log(1 + retard).',
"""x,v,y,w = split()
voir(engineer(x.head()).iloc[:,22:].T)
figures('eda','loyalty')""",'Nous évitons le doublon entre récupération et différence signée. Les tranches d’âge et de distance servent aux graphiques. Les arbres apprennent déjà leurs propres seuils.'),
('Expérience contrôlée','Nous comparons le même LightGBM optimisé sur les mêmes lignes, en modifiant uniquement le transformateur de variables.',
"""d = table('comparison').iloc[[6,8]]
voir(d[['model','macro','f1_macro_mean','fit_s']])
figures('evaluation','scores')""",'Le F1 macro de validation passe de 0,96472 à 0,96365. Le temps augmente. Nous conservons les variables originales pour le déploiement.')],'Les douze résumés restent reproductibles dans le pipeline expérimental. Nous examinons ensuite la sélection du classifieur.')
carnet('04_Entrainement_Modeles','Entraînement et optimisation des modèles','Nous comparons six approches sur les mêmes plis stratifiés, en réutilisant les ajustements de src/train.py.',[
('Apprentissage supervisé',algos,
"""d = table('comparison')
voir(d.head(6))
figures('evaluation','cv','time')""",'Le modèle majoritaire ignore les satisfaits. La régression atteint environ 87,65 % d’exactitude. Le gain des arbres suggère des interactions. Les deux méthodes de boosting arrivent en tête du critère combiné.'),
('Recherche aléatoire','En mode rapide nous tirons deux configurations par finaliste, huit en mode complet. Chaque essai utilise trois plis et maximise le F1 macro moyen. Les chronomètres mesurent un ajustement et une prédiction du lot de validation.',
"""for k,p in json.loads((M/'search.json').read_text()).items():
    print(fr(k),p)
voir(d.iloc[4:8][['model','macro','f1_macro_mean','f1_macro_sd','rank_score','fit_s','infer_s']])""",'Les deux modèles progressent. Le score de sélection est la moyenne à poids égaux des deux F1 macro de validation simple et croisée. LightGBM obtient 0,963581 contre 0,963579 pour XGBoost. Cette différence est négligeable au regard de la dispersion entre plis.')],'Nous figeons LightGBM optimisé. Son ajustement est plus court et sa prédiction par lot plus lente. Les deux modèles permettent TreeSHAP. Nous passons au bilan des erreurs.')
carnet('05_Evaluation_Modeles','Évaluation et comparaison des modèles','Nous séparons les diagnostics de validation du bilan définitif sur le test original.',[
('Mesures et validation',metriques,
"""voir(table('comparison'))
figures('evaluation','accuracy','scores','roc','pr','matrices','proportions')""",'Les lignes des matrices correspondent aux classes réelles. Le modèle de référence atteint 56,67 % d’exactitude avec un rappel positif nul. Les courbes des deux finalistes sont proches.'),
('Généralisation','Nous augmentons progressivement le nombre de lignes d’ajustement sans toucher à la validation.',
"""voir(table('apprentissage'))
figures('evaluation','gap','apprentissage','calibration')""",'Le F1 de validation augmente de 0,944 à 0,965. L’écart avec l’entraînement diminue. La forêt mémorise davantage et le modèle constant sous-apprend. Une forte AUC ne garantit pas des probabilités parfaitement étalonnées.'),
('Test final et équité','Après réajustement sur les 103 904 lignes, nous lisons les prédictions enregistrées au seuil 0,5. Nous examinons les erreurs par groupe sans réoptimiser le modèle.',
"""voir(table('test'))
voir(table('classification').set_index('label').drop(index='accuracy'))
figures('evaluation','test','test_roc')
voir(table('groupes'))
t = table('errors')
for k in (0,1):
    a = t[(t.truth==k)&(t.prediction!=k)]
    print('Faux positifs' if k==0 else 'Faux négatifs',len(a))
    voir(a.head(3))""",'Les 282 faux positifs peuvent masquer une insatisfaction. Les 631 faux négatifs peuvent déclencher une intervention superflue. L’exactitude est de 94,98 % en économie et 97,88 % en affaires. Les non-fidèles atteignent 94,08 %. Les répartitions des classes peuvent différer entre groupes.')],'Le F1 macro de test (0,96420) est proche de la validation (0,96472). L’échantillonnage et le réajustement peuvent expliquer cet écart. Nous étudions maintenant les contributions individuelles.')
carnet('06_Interpretabilite_Exportation','Interprétabilité et exportation des modèles','Nous distinguons importance globale, explication individuelle et vérification du modèle sérialisé.',[
('Importance globale','Nous comparons les fréquences de coupure, la baisse de F1 sur 3 000 observations de validation après trois permutations, et les amplitudes TreeSHAP sur 500 profils d’entraînement.',
"""voir(table('permutation').head(15))
figures('explainability','native','permutation','shap','nuage')""",'Le motif du voyage et le Wi-Fi dominent les permutations. TreeSHAP distingue les indicateurs issus du codage catégoriel. Des variables liées peuvent se partager le crédit.'),
('Deux décisions','Nous partons de la référence et additionnons les contributions au log-rapport des chances. La sigmoïde restitue la probabilité.',
"""figures('explainability','cascade0','cascade1')
m = model()
z = load()[0].sample(500,random_state=42)
s,b,_ = contributions(m,z)
p = m.predict_proba(z)[:,1]
np.testing.assert_allclose(1/(1+np.exp(-b-s.sum(axis=1))),p,atol=1e-5)
for k in [0,1]:
    i = np.flatnonzero((p>=.5)==k)[0]
    print(CLASSES[k],pct(p[i]))
    voir(s.iloc[[i]].T.rename(columns={i:'Contribution'}).sort_values('Contribution'))""",'La cascade orange réduit le score et le turquoise l’augmente. La première décision aboutit sous 50 %, la seconde au-dessus. Nous expliquons une décision statistique sans en déduire la cause.'),
('Rechargement','Nous utilisons les entrées brutes de cinq passagers et comparons les sorties à celles enregistrées.',
"""e = table('exemples')
r = predict(e[COLS],m)
np.testing.assert_allclose(r.satisfied,e.satisfied)
voir(r[['label','satisfied','neutral_or_dissatisfied']])
print('Variation simulée en points',round(100*(table('simulation').satisfied.iloc[0]-r.satisfied.iloc[-1]),2))""",'Le dernier profil est proche du seuil. Porter toutes les notes à 5 illustre une forte sensibilité dans un scénario hypothétique.')],'Nous livrons le pipeline complet dans models/best_model.joblib. L’application le recharge sans apprentissage et calcule les scénarios à la demande.')

