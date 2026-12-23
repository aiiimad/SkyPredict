"""Expériences de fiabilité : Wi-Fi à zéro, interactions, monotonie, modèle avant vol et erreurs par groupe.

Tout se joue entre l'ajustement et la validation. Le test final n'est jamais lu ici,
et models/best_model.joblib n'est jamais remplacé.
"""
from sklearn.base import clone
from .eda import groups
from .train import *

WIFI = 'inflight_wifi_service'
AVANT_VOL = CAT+['age','flight_distance']
PART_MASQUEE = .05
Z95 = 1.959964


def zeros_absents(x):
    """Un zéro n'est pas une note basse : il devient une valeur absente."""
    z = x.copy()
    notes = [c for c in RATING if c in z]
    z[notes] = z[notes].astype(float).replace(0,np.nan)
    return z


def sans_artefact(x,y):
    """Écarte les Wi-Fi à zéro puis masque des Wi-Fi au hasard.

    Coder ces zéros comme absents ne suffit pas : presque tous sont satisfaits, donc le
    modèle réapprendrait « absent = satisfait ». Le masquage aléatoire rend l'absence neutre.
    """
    garde = x[WIFI].ne(0)
    x,y = zeros_absents(x[garde]),y[garde]
    x.loc[np.random.default_rng(42).random(len(x))<PART_MASQUEE,WIFI] = np.nan
    return x,y


def construire(colonnes=COLS,monotone=False,**reglages):
    """LightGBM avec absences natives, sans imputation."""
    nombres = [c for c in colonnes if c not in CAT]
    modalites = [2,2,2,3]
    prep = ColumnTransformer([
        ('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT),
        ('nombres','passthrough',nombres)],verbose_feature_names_out=False)
    if monotone:
        reglages.update(monotone_constraints=[0]*sum(modalites)+[int(c in RATING) for c in nombres],
                        monotone_constraints_method='intermediate')
    return make_pipeline(prep,LGBMClassifier(**(dict(n_jobs=3,random_state=42,verbosity=-1)|reglages)))


def variantes():
    """Nom vers (pipeline, colonnes, écarter l'artefact Wi-Fi)."""
    choix = json.loads((M/'search.json').read_text()).get('lightgbm',{})
    r = {k.split('__')[-1]:v for k,v in choix.items()}
    lgbm = LGBMClassifier(n_jobs=3,random_state=42,verbosity=-1,**r)
    return dict(actuel=(pipeline(lgbm),COLS,False),
                interactions=(pipeline(lgbm,interactions),COLS,False),
                sans_artefact=(construire(**r),COLS,True),
                monotone=(construire(monotone=True,**r),COLS,True),
                avant_vol=(construire(AVANT_VOL,n_estimators=150,learning_rate=.05,num_leaves=15),AVANT_VOL,False))


def ajuster(variante,x,y):
    pipe,colonnes,nettoyer = variante
    if nettoyer:
        x,y = sans_artefact(x,y)
    return clone(pipe).fit(x[colonnes],y)


def proba(pipe,variante,x):
    _,colonnes,nettoyer = variante
    return pipe.predict_proba((zeros_absents(x) if nettoyer else x)[colonnes])[:,1]


def wilson(k,n):
    """Intervalle de Wilson à 95 % pour une proportion."""
    if not n:
        return np.nan,np.nan
    p,d = k/n,1+Z95**2/n
    centre,demi = (p+Z95**2/(2*n))/d,Z95*np.sqrt(p*(1-p)/n+Z95**2/(4*n*n))/d
    return centre-demi,centre+demi


def etalonnage(y,p,n=10):
    """Écart moyen entre probabilité annoncée et fréquence observée (ECE)."""
    y,p = np.asarray(y),np.asarray(p)
    case = np.minimum((p*n).astype(int),n-1)
    return sum((case==i).mean()*abs(p[case==i].mean()-y[case==i].mean()) for i in range(n) if (case==i).any())


def par_groupe(x,y,p):
    """Rappel des satisfaits et taux de faux positifs par groupe, avec intervalles."""
    d = groups(x).assign(y=np.asarray(y),p=np.asarray(p))
    lignes = []
    for c in ['gender','age','class','customer_type','type_of_travel']:
        for k,a in d.groupby(c,observed=True):
            pos,neg = a[a.y==1],a[a.y==0]
            vp,fp = int((pos.p>=.5).sum()),int((neg.p>=.5).sum())
            lignes.append(dict(variable=fr(c),groupe=str(fr(k)),effectif=len(a),satisfaits=len(pos),
                rappel=vp/len(pos) if len(pos) else np.nan,**dict(zip(['rappel_min','rappel_max'],wilson(vp,len(pos)))),
                faux_positifs=fp/len(neg) if len(neg) else np.nan,**dict(zip(['fp_min','fp_max'],wilson(fp,len(neg)))),
                etalonnage=etalonnage(a.y,a.p)))
    return pd.DataFrame(lignes)


def baisses(pipe,variante,x,seuil=.05):
    """Part des passagers dont P(satisfait) chute de plus de `seuil` quand une note gagne un point."""
    lignes = []
    for c in RATING:
        p = np.array([proba(pipe,variante,x.assign(**{c:v})) for v in range(1,6)])
        lignes.append(dict(variable=fr(c),part=(np.diff(p,axis=0)<-seuil).any(axis=0).mean()))
    return pd.DataFrame(lignes)


def ecart_f1(y,p,ref,n=200):
    """Intervalle à 95 % de la différence de F1 macro, par rééchantillonnage apparié."""
    y,a,b = np.asarray(y),np.asarray(p)>=.5,np.asarray(ref)>=.5
    rng,e = np.random.default_rng(42),[]
    for _ in range(n):
        i = rng.integers(0,len(y),len(y))
        e.append(f1_score(y[i],a[i],average='macro')-f1_score(y[i],b[i],average='macro'))
    return np.quantile(e,[.025,.975])


def lancer():
    x,v,y,w = split()
    reel = v[WIFI].ne(0).to_numpy()
    echantillon = v[reel].sample(min(2000,reel.sum()),random_state=42)
    lignes,chutes,probs = [],[],{}
    for nom,variante in variantes().items():
        print(nom,flush=True)
        # Validation croisée : le nettoyage ne touche que les lignes d'ajustement de chaque pli.
        cv = []
        for i,j in CV.split(x,y):
            m = ajuster(variante,x.iloc[i],y.iloc[i])
            cv.append(f1_score(y.iloc[j],proba(m,variante,x.iloc[j])>=.5,average='macro'))
        pipe = ajuster(variante,x,y)
        p = probs[nom] = proba(pipe,variante,v)
        bas,haut = ecart_f1(w[reel],p[reel],probs['actuel'][reel])
        s,r = metrics(w,p),metrics(w[reel],p[reel])
        lignes.append(dict(modele=nom,f1_cv=np.mean(cv),f1_cv_sd=np.std(cv),f1=s['macro'],auc=s['auc'],
            f1_wifi_note=r['macro'],auc_wifi_note=r['auc'],ecart_min=bas,ecart_max=haut,etalonnage=etalonnage(w,p),
            effet_wifi_zero=(proba(pipe,variante,echantillon.assign(**{WIFI:0}))-proba(pipe,variante,echantillon)).mean()))
        save('fiabilite_groupes_'+nom,par_groupe(v,w,p))
        if nom!='avant_vol':
            chutes.append(baisses(pipe,variante,echantillon).assign(modele=nom))
        joblib.dump(pipe,M/('fiabilite_'+nom+'.joblib'))
    save('fiabilite',pd.DataFrame(lignes))
    save('fiabilite_monotonie',pd.concat(chutes))
    print(pd.DataFrame(lignes).round(4).to_string(index=False),flush=True)
    print(par_groupe(v,w,probs['actuel']).round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(3):
        lancer()
