import joblib
import pytest
from src.predict import *



def test_donnees():
    x,v,y,w = split()
    assert list(x)==COLS and len(COLS)==22 and set(y)=={0,1}
    assert (len(x),len(v))==(83123,20781)
    assert set(x.index).isdisjoint(v.index) and len(x)+len(v)==103904
    assert not set(['id','satisfaction','unnamed_0']).intersection(x)
    assert TARGET['satisfied']==1
    assert all(set(x[c]).issubset(VALEURS) for c in CAT)
    assert engineer(x.head()).shape[1]==34
    assert np.isfinite(model()[:-1].transform(x.head())).all()


def test_export(tmp_path):
    x = table('exemples')[COLS]
    pipe = model()
    joblib.dump(pipe,tmp_path/'copie')
    p = predict(x,joblib.load(tmp_path/'copie'))
    assert p.shape==(5,25) and p.satisfied.between(0,1).all()
    np.testing.assert_allclose(p.satisfied,table('exemples').satisfied)
    assert len(predict(x.iloc[0].to_dict(),pipe))==1
    x.loc[0,[ARR,'gender']] = np.nan
    assert predict(x,pipe).satisfied.notna().all()
    with pytest.raises(ValueError):
        predict(x.drop(columns=['age']))
    with pytest.raises(ValueError):
        predict(x.assign(age=-5))
    with pytest.raises(ValueError):
        predict(x.assign(gender='inconnu'))


def test_lot_et_explications():
    from io import StringIO
    e = table('exemples')[COLS]
    p = model()
    x = pd.read_csv(StringIO(e.to_csv(index=False)))
    r = predict(x,p)
    s,b,_ = contributions(p,x)
    np.testing.assert_allclose(1/(1+np.exp(-b-s.sum(axis=1))),r.satisfied,atol=1e-5)
    assert (r.satisfied+r.neutral_or_dissatisfied).eq(1).all()
    with pytest.raises(ValueError):
        predict(x.assign(cleanliness=6),p)
    with pytest.raises(ValueError):
        predict(x.iloc[0:0],p)


def test_carnets():
    import json
    fichiers = list((ROOT/'notebooks').glob('*.ipynb'))
    assert len(fichiers)==6
    for f in fichiers:
        codes = [c for c in json.loads(f.read_text(encoding='utf8'))['cells'] if c['cell_type']=='code']
        assert all(c['execution_count'] for c in codes)
        assert all(c['outputs'] for c in codes[1:])
        assert all(o['output_type']!='error' for c in codes for o in c['outputs'])
