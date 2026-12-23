import time, joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,classification_report
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
from .traductions import *

CV = StratifiedKFold(3,shuffle=True,random_state=42)
SCORING = ['accuracy','precision_macro','recall_macro','f1_macro','roc_auc']


def metrics(y,p):
    a = p>=.5
    return dict(accuracy=accuracy_score(y,a),precision=precision_score(y,a,zero_division=0),
                recall=recall_score(y,a),macro=f1_score(y,a,average='macro'),
                weighted=f1_score(y,a,average='weighted'),auc=roc_auc_score(y,p))


def train(full=False):
    x,v,y,w = split()
    save('split',pd.DataFrame({'row':[*x.index,*v.index],'part':['fit']*len(x)+['validation']*len(v)}))
    candidates = dict(dummy=DummyClassifier(strategy='most_frequent'),
        logistic_regression=LogisticRegression(max_iter=500,random_state=42),
        decision_tree=DecisionTreeClassifier(max_depth=14,random_state=42),
        random_forest=RandomForestClassifier(n_estimators=60,n_jobs=3,random_state=42),
        xgboost=XGBClassifier(n_estimators=100,n_jobs=3,random_state=42,tree_method='hist'),
        lightgbm=LGBMClassifier(n_jobs=3,random_state=42,verbosity=-1))
    rows,params,probs = [],{},dict(truth=w.to_numpy())
    def compare(name,pipe):
        print(fr(name),flush=True)
        start = time.perf_counter()
        pipe.fit(x,y)
        duration = time.perf_counter()-start
        t = pipe.predict_proba(x)[:,1]
        start = time.perf_counter()
        p = probs[name] = pipe.predict_proba(v)[:,1]
        elapsed = time.perf_counter()-start
        scores = metrics(w,p)
        acc = accuracy_score(y,t>=.5)
        row = dict(model=name,train=acc,**scores,gap=acc-scores['accuracy'],fit_s=duration,infer_s=elapsed)
        result = cross_validate(pipe,x,y,cv=CV,scoring=SCORING,error_score='raise')
        for key in SCORING:
            values = result['test_'+key]
            row[key+'_mean'],row[key+'_sd'] = values.mean(),values.std()
        row['rank_score'] = (row['macro']+row['f1_macro_mean'])/2
        rows.append(row)
        joblib.dump(pipe,M/(name+'.joblib'))
        save('comparison',pd.DataFrame(rows))
        print(row['rank_score'],flush=True)
    for name,model in candidates.items():
        compare(name,pipeline(model,scale=name=='logistic_regression'))
    top = sorted(rows,key=lambda r:-r['rank_score'])[:2]
    spaces = dict(random_forest=dict(n_estimators=[70,110],min_samples_leaf=[1,2],max_depth=[16,None]),
                  decision_tree=dict(max_depth=[10,15,20],min_samples_leaf=[2,6,10]),
                  logistic_regression=dict(C=np.logspace(-3,2,12)))
    for row in top:
        name = row['model']
        base = joblib.load(M/(name+'.joblib'))
        grid = spaces.get(name,dict(n_estimators=[120,180,250],learning_rate=[.07,.13,.2],
            max_depth=[5,7,9],colsample_bytree=[.8,1.],reg_lambda=[1.,3.]))
        if name=='lightgbm':
            grid['num_leaves'] = [31,63,95]
        prefix = base.steps[-1][0]+'__'
        search = RandomizedSearchCV(base,{prefix+k:list(a) for k,a in grid.items()},
            n_iter=8 if full else 2,random_state=42,cv=CV,scoring='f1_macro',refit=False,error_score='raise')
        search.fit(x,y)
        params[name] = search.best_params_
        compare(name+'_tuned',base.set_params(**search.best_params_))
    (M/'search.json').write_text(json.dumps(params,default=float))
    best = max(rows,key=lambda r:r['rank_score'])['model']
    pipe = joblib.load(M/(best+'.joblib'))
    pipe.steps[0][1].func = engineer
    compare(best+'_extra',pipe)
    save('validation',pd.DataFrame(probs))
    winner = max(rows,key=lambda r:r['rank_score'])['model']
    (M/'selection.json').write_text(json.dumps(dict(model=winner,mode='full' if full else 'fast')))
    print('Sélection',fr(winner),flush=True)

