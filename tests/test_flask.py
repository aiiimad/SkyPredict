from app import app, pipeline, profils
from src.core import COLS
import pandas as pd
import pytest


@pytest.fixture()
def client():
    return app.test_client()


def test_accueil(client):
    page = client.get('/')
    assert page.status_code == 200
    assert all(f'name="{c}"' in page.text for c in COLS)
    assert client.get('/health').json['etat']=='opérationnel'
    assert not app.debug


@pytest.mark.parametrize('profil',profils)
def test_prediction(client,profil):
    r = client.post('/predict',json=profil)
    assert r.status_code==200
    x = pd.DataFrame([profil])[COLS]
    valeurs = dict(zip(pipeline.classes_,pipeline.predict_proba(x)[0]))
    assert r.json['classe']==pipeline.predict(x)[0]
    assert r.json['satisfaction']==pytest.approx(valeurs[1])
    assert r.json['neutralite_ou_insatisfaction']==pytest.approx(valeurs[0])


@pytest.mark.parametrize('modification',[{'age':None},{'age':True},{'age':1.5},{'age':121},
    {'flight_distance':0},{'gender':'Homme'},{'class':[]},{'id':10},{'baggage_handling':0},
    {'cleanliness':6},{'departure_delay_in_minutes':-1}])
def test_erreurs(client,modification):
    r = client.post('/predict',json=profils[0]|modification)
    assert r.status_code==400 and r.json['erreur']


def test_facteurs(client):
    r = client.post('/predict',json=profils[2]).json
    effets = [abs(f['effet']) for f in r['facteurs']]
    assert len(effets)==5 and effets==sorted(effets,reverse=True)
    assert len({f['variable'] for f in r['facteurs']})==5
    assert r['alerte'] is None
    zero = client.post('/predict',json=profils[2]|{'inflight_wifi_service':0}).json
    assert 'Wi-Fi' in zero['alerte'] and zero['facteurs'][0]['variable'].endswith('Wi-Fi à bord')


def test_contenu(client):
    for d in [{},[],{'age':25}]:
        assert client.post('/predict',json=d).status_code==400
    assert client.post('/predict',data='invalide').status_code==400
    r = client.post('/predict',data='['*16000,content_type='application/json')
    assert r.status_code==400 and r.json['erreur']
    assert client.post('/predict',json=profils[2]|{'inflight_wifi_service':0}).status_code==200
