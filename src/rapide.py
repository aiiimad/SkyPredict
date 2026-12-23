"""Compare des modèles rapides, avec et sans interactions.

`python -m src.rapide` compare les modèles, `python -m src.rapide gain` mesure le gain sur 20 plis.
Le test n'est jamais lu. CatBoost est facultatif : pip install catboost
"""
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from .fiabilite import *


def modeles():
    lgbm = variantes()['actuel'][0][-1]
    m = dict(lightgbm=lgbm,hist_gradient_boosting=HistGradientBoostingClassifier(max_iter=400,learning_rate=.07,
        max_leaf_nodes=48,l2_regularization=1,early_stopping=False,random_state=42))
    try:
        from catboost import CatBoostClassifier
        m['catboost'] = CatBoostClassifier(iterations=600,learning_rate=.12,depth=8,verbose=0,thread_count=3,
            allow_writing_files=False,random_seed=42)
    except ImportError:
        print('CatBoost absent, comparaison sans lui',flush=True)
    return m


def comparer(x,y):
    lignes = []
    for nom,modele in modeles().items():
        for ajout in [False,interactions]:
            pipe,f1,auc,duree = pipeline(modele,ajout),[],[],[]
            for i,j in CV.split(x,y):
                m = clone(pipe)
                debut = time.perf_counter()
                m.fit(x.iloc[i],y.iloc[i])
                duree.append(time.perf_counter()-debut)
                p = m.predict_proba(x.iloc[j])[:,1]
                f1.append(f1_score(y.iloc[j],p>=.5,average='macro'))
                auc.append(roc_auc_score(y.iloc[j],p))
            une,unitaire = x.iloc[[0]],[]
            for _ in range(50):
                debut = time.perf_counter()
                m.predict_proba(une)
                unitaire.append(time.perf_counter()-debut)
            lignes.append(dict(modele=nom,interactions=bool(ajout),f1_cv=np.mean(f1),f1_cv_sd=np.std(f1),auc_cv=np.mean(auc),
                               ajustement_s=np.mean(duree),prediction_ms=1000*np.median(unitaire)))
            print(lignes[-1],flush=True)
    return pd.DataFrame(lignes)


def duo():
    """Moyenne des probabilités de LightGBM et de HistGradientBoosting."""
    m = modeles()
    return VotingClassifier([(k,m[k]) for k in ['lightgbm','hist_gradient_boosting']],voting='soft')


def candidats():
    m = modeles()
    return dict(actuel=pipeline(m['lightgbm']),lightgbm_interactions=pipeline(m['lightgbm'],interactions),
                hist_interactions=pipeline(m['hist_gradient_boosting'],interactions),duo_interactions=pipeline(duo(),interactions))


def scores_plis(x,y,graine):
    with threadpool_limits(3):
        return [{k:f1_score(y.iloc[j],clone(m).fit(x.iloc[i],y.iloc[i]).predict_proba(x.iloc[j])[:,1]>=.5,average='macro')
                 for k,m in candidats().items()}
                for i,j in StratifiedKFold(5,shuffle=True,random_state=graine).split(x,y)]


def gain_repete(x,y,v,w,graines=4):
    """Écart de F1 macro avec le modèle actuel sur 5 plis répétés, puis sur la validation."""
    plis = joblib.Parallel(n_jobs=graines)(joblib.delayed(scores_plis)(x,y,s) for s in range(1,graines+1))
    d,lignes = pd.DataFrame(sum(plis,[])),[]
    p = {k:m.fit(x,y).predict_proba(v)[:,1] for k,m in candidats().items()}
    for k in d:
        e = d[k]-d.actuel
        # Correction de Nadeau-Bengio : les plis répétés partagent des lignes d'ajustement.
        t = e.mean()/np.sqrt((1/len(e)+1/4)*e.var(ddof=1)) if e.any() else 0
        bas,haut = ecart_f1(w,p[k],p['actuel'])
        lignes.append(dict(modele=k,f1_cv=d[k].mean(),gain_moyen=e.mean(),plis_gagnes=int((e>0).sum()),plis=len(e),t_corrige=t,
                           f1_validation=metrics(w,p[k])['macro'],ecart_min=bas,ecart_max=haut))
    return pd.DataFrame(lignes)


if __name__=='__main__':
    import sys
    x,v,y,w = split()
    with threadpool_limits(3):
        if 'gain' in sys.argv[1:]:
            save('rapide_gain',gain_repete(x,y,v,w))
            print(table('rapide_gain').round(5).to_string(index=False))
        else:
            save('rapide',comparer(x,y))
