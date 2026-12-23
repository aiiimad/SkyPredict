from datetime import datetime
from importlib.metadata import version
from .train import *


def finish():
    meta = json.loads((M/'selection.json').read_text())
    x,y = load()
    pipe = joblib.load(M/(meta['model']+'.joblib')).fit(x,y)
    joblib.dump(pipe,M/'best_model.joblib')
    check = joblib.load(M/'best_model.joblib')
    np.testing.assert_array_equal(pipe.predict_proba(x.head()),check.predict_proba(x.head()))
    test,truth = load('test')
    p = pipe.predict_proba(test)[:,1]
    pred = (p>=.5).astype(int)
    scores = metrics(truth,p)
    save('test',pd.DataFrame([scores]))
    save('errors',test.assign(truth=truth,probability=p,prediction=pred))
    save('classification',pd.DataFrame(classification_report(truth,pred,output_dict=True)).T.rename_axis('label').reset_index())
    meta.update(version='1.0',date=datetime.now().isoformat(),source=SOURCE,training=len(x),
                fit=len(x)-len(table('validation')),validation=len(table('validation')),testing=len(test),features=COLS,
                types=x.dtypes.astype(str).to_dict(),categories={c:sorted(x[c].unique()) for c in CAT},
                minimum=x[RATING].min().to_dict(),target=TARGET,threshold=.5,metrics=scores,
                parameters=pipe[-1].get_params(),libraries={k:version(k) for k in
                ['numpy','pandas','scikit-learn','joblib','lightgbm','xgboost']})
    (M/'model_metadata.json').write_text(json.dumps(meta,indent=2,default=str).replace('NaN','null'))
    print({fr(k):v for k,v in scores.items()},flush=True)
    from .plots import generate
    generate()

