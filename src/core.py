from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
M = ROOT/'models'
R = ROOT/'results/metrics'
F = ROOT/'results/figures'
CAT = ['gender','customer_type','type_of_travel','class']
RATING = 'inflight_wifi_service departure_arrival_time_convenient ease_of_online_booking gate_location food_and_drink online_boarding seat_comfort inflight_entertainment on_board_service leg_room_service baggage_handling checkin_service inflight_service cleanliness'.split()
DEP, ARR = 'departure_delay_in_minutes','arrival_delay_in_minutes'
NUM = ['age','flight_distance',DEP,ARR]
COLS = CAT+NUM+RATING
TARGET = {'neutral or dissatisfied':0,'satisfied':1}
SOURCE = 'https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction'


def raw(name='train'):
    d = pd.read_csv(ROOT/f'data/raw/{name}.csv')
    d.columns = d.columns.str.lower().str.replace(r'\W+', '_', regex=True)
    return d


def load(name='train'):
    d = raw(name)
    x = d[COLS].copy()
    for c in NUM+RATING:
        x[c] = x[c].where(x[c].between(int(c in ['age','flight_distance']),5 if c in RATING else 120 if c=='age' else np.inf))
    return x, d.satisfaction.map(TARGET).astype(int)


def split():
    x,y = load()
    return train_test_split(x,y,test_size=.2,stratify=y,random_state=42)


def engineer(x):
    z = x.copy()
    scores = x[RATING].replace(0,np.nan)
    for name,cols in dict(service=RATING,comfort=RATING[6:8]+['leg_room_service','cleanliness'],
                          digital=[RATING[i] for i in [0,2,5]],staff=[RATING[i] for i in [8,10,11,12]]).items():
        z[name] = scores[cols].mean(axis=1)
    z['low'] = scores.le(2).sum(axis=1)
    z['excellent'] = scores.eq(5).sum(axis=1)
    z['spread'] = scores.std(axis=1)
    z['peak'] = x[[DEP,ARR]].max(axis=1)
    z['recovery'] = x[DEP]-x[ARR]
    z['severe'] = z.peak.ge(60).astype(int)
    for c in [DEP,ARR]:
        z['log_'+c] = np.log1p(x[c])
    return z


# Chaque interaction et les questions du formulaire dont elle provient.
INTERACTIONS = dict(profil=['type_of_travel','customer_type','class'],
                    wifi_embarquement=['inflight_wifi_service','online_boarding'],
                    wifi_motif=['inflight_wifi_service','type_of_travel'],
                    minimum_numerique=['inflight_wifi_service','online_boarding'],
                    retard_ajoute=[DEP,ARR])


def interactions(x):
    """Ajoute cinq interactions calculées ligne par ligne, donc sans fuite entre plis."""
    z = x.copy()
    wifi,bord = x['inflight_wifi_service'],x['online_boarding']
    personnel = x['type_of_travel'].eq('Personal Travel').astype(int)
    z['profil'] = 6*personnel+3*x['customer_type'].eq('disloyal Customer').astype(int)+x['class'].map({'Business':0,'Eco':1,'Eco Plus':2}).astype(float)
    z['wifi_embarquement'] = 6*wifi+bord
    z['wifi_motif'] = wifi+6*personnel
    z['minimum_numerique'] = np.minimum(wifi,bord)
    z['retard_ajoute'] = x[ARR]-x[DEP]
    return z


def pipeline(model,extra=False,scale=False):
    numeric = make_pipeline(SimpleImputer(strategy='median'),StandardScaler() if scale else 'passthrough')
    category = make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False))
    prep = ColumnTransformer([('category',category,CAT)],remainder=numeric,verbose_feature_names_out=False)
    ajout = extra if callable(extra) else engineer if extra else None
    return make_pipeline(FunctionTransformer(ajout),prep,model)


def save(name,frame):
    frame.to_csv(R/(name+'.csv'),index=False)
    frame.to_json(R/(name+'.json'),orient='records',indent=2)


def table(name):
    return pd.read_csv(R/(name+'.csv'))

