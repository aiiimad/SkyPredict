from src.fiabilite import *


def donnees(n=3000):
    """Passagers synthétiques reproduisant l'artefact : Wi-Fi à zéro, donc satisfait."""
    r = np.random.default_rng(0)
    choix = metadonnees['categories']
    x = pd.DataFrame({c:r.choice(choix[c],n) for c in CAT})
    for c in NUM:
        x[c] = r.integers(1,80,n)
    for c in RATING:
        x[c] = r.integers(1,6,n)
    x.loc[r.random(n)<.05,WIFI] = 0
    score = x[WIFI]+x.online_boarding-6+2*(x.type_of_travel=='Business travel')+r.normal(0,1,n)
    return x[COLS],((score>0)|x[WIFI].eq(0)).astype(int)


metadonnees = json.loads((M/'model_metadata.json').read_text())


def test_nettoyage():
    x,y = donnees()
    z,t = sans_artefact(x,y)
    assert len(z)==len(t)==x[WIFI].ne(0).sum() and z.index.equals(t.index)
    assert 0<z[WIFI].isna().mean()<.1 and not z[RATING].eq(0).any().any()
    assert x[WIFI].eq(0).any()


def test_artefact_et_monotonie():
    x,y = donnees()
    v = variantes()
    effet = {}
    for nom in ['actuel','sans_artefact']:
        m = ajuster(v[nom],x,y)
        effet[nom] = (proba(m,v[nom],x.assign(**{WIFI:0}))-proba(m,v[nom],x)).mean()
    assert effet['sans_artefact']<effet['actuel']/2
    m = ajuster(v['monotone'],x,y)
    assert baisses(m,v['monotone'],x.head(400),1e-9).part.eq(0).all()


def test_avant_vol():
    x,y = donnees()
    v = variantes()['avant_vol']
    m = ajuster(v,x,y)
    assert not set(v[1]).intersection(RATING+[DEP,ARR])
    np.testing.assert_array_equal(proba(m,v,x),proba(m,v,x.assign(**{c:1 for c in RATING})))


def test_mesures():
    bas,haut = wilson(8,10)
    assert round(bas,3)==.490 and round(haut,3)==.943
    assert etalonnage([0,1],[0,1])==0
    x,y = donnees()
    g = par_groupe(x,y,y)
    assert g.rappel.eq(1).all() and g.faux_positifs.dropna().eq(0).all()
    assert g[g.variable==fr('gender')].effectif.sum()==len(x)


def test_interactions():
    from src.predict import facteurs
    x,y = donnees()
    z = interactions(x)
    assert list(z.columns)==COLS+list(INTERACTIONS) and list(x.columns)==COLS
    pd.testing.assert_frame_equal(interactions(x.iloc[[5]]),z.iloc[[5]])
    assert z.profil.between(0,11).all()
    m = ajuster(variantes()['interactions'],x,y)
    f = facteurs(m,x.head(1),22)
    assert len(f)==22 and len({k['variable'] for k in f})==22
    from src.predict import contributions
    s,_,_ = contributions(m,x.head(1))
    assert np.isclose(sum(k['effet'] for k in f),s.iloc[0].sum())
    absent = x.head(3).astype({ARR:float})
    absent[ARR] = np.nan
    assert np.isfinite(m.predict_proba(absent)).all()
