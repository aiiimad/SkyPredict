import joblib
from .traductions import *


def metadata():
    return json.loads((M/'model_metadata.json').read_text())


def model():
    return joblib.load(M/'best_model.joblib')


def predict(data,pipe=None):
    d = pd.DataFrame([data] if isinstance(data,dict) else data)
    if d.empty or set(d)!=set(COLS) or d.columns.has_duplicates:
        raise ValueError(f'Utilisez le modèle CSV avec au moins une ligne. Colonnes manquantes {list(map(fr,set(COLS)-set(d)))}, inattendues {list(set(d)-set(COLS))}.')
    d = d[COLS].copy()
    meta = metadata()
    for c in CAT:
        if not d[c].dropna().isin(meta['categories'][c]).all():
            raise ValueError(f"Valeur incorrecte pour {fr(c)}. Choisissez parmi {list(map(fr,meta['categories'][c]))}")
        d[c] = d[c].astype(object).where(d[c].notna(),np.nan)
    for c in NUM+RATING:
        z = pd.to_numeric(d[c],errors='coerce')
        lo = meta['minimum'].get(c,int(c in NUM[:2]))
        hi = 5 if c in RATING else 120 if c=='age' else 1000000
        if (d[c].notna() & ~(z.between(lo,hi)&z.mod(1).eq(0))).any():
            raise ValueError(f'{fr(c)} nécessite un entier entre {lo} et {hi}.')
        d[c] = z
    p = (model() if pipe is None else pipe).predict_proba(d)[:,1]
    return d.assign(satisfied=p,neutral_or_dissatisfied=1-p,label=np.where(p>=.5,CLASSES[1],CLASSES[0]))


def contributions(pipe,x):
    a = pipe[:-1].transform(x)
    clf = pipe[-1]
    if hasattr(clf,'booster_'):
        values = clf.booster_.predict(a,pred_contrib=True,num_threads=3)
    else:
        from xgboost import DMatrix
        values = clf.get_booster().predict(DMatrix(a),pred_contribs=True)
    return pd.DataFrame(values[:,:-1],columns=pipe[1].get_feature_names_out()),values[:,-1],a


def facteurs(pipe,x,n=5):
    """Variables qui pèsent le plus sur une prédiction, une ligne par question du formulaire."""
    s = contributions(pipe,x)[0].iloc[0]
    # L'effet d'une interaction est partagé à parts égales entre ses questions d'origine.
    for k,sources in INTERACTIONS.items():
        if k in s:
            s = pd.concat([s.drop(k),pd.Series(s[k]/len(sources),index=sources)])
    s = s.groupby(lambda k: next((c for c in CAT if k.startswith(c+'_')),k)).sum()
    return [dict(variable=fr(c),valeur=str(fr(x[c].iloc[0])) if c in CAT else f'{x[c].iloc[0]:g}',effet=float(s[c]))
            for c in s.abs().nlargest(n).index]
