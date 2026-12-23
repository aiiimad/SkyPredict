from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve,f1_score
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from .eda import *
from .predict import *


def bilan():
    d = table('comparison').set_index('model')
    v,t = table('validation'),table('errors')
    best = metadata()['model']
    for key,cols,title in [('scores',['precision','recall','macro'],'Validation'),('accuracy',['accuracy'],'Exactitude en validation'),
            ('gap',['train','accuracy'],'Entraînement et validation'),('time',['fit_s'],'Durée du dernier ajustement (s)'),
            ('cv',['f1_macro_mean'],'F1 macro sur trois plis ± écart-type')]:
        afficher(d[cols]).plot.barh(figsize=(10,5),title=title,xerr=d.f1_macro_sd.values if key=='cv' else None)
        chart(key,'evaluation')
    for key,data in [('roc',v),('pr',v),('test_roc',t[['truth','probability']].rename(columns={'probability':best}))]:
        plt.figure(figsize=(9,6))
        for name in data.columns[1:]:
            if key=='pr':
                b,a,_ = precision_recall_curve(data.truth,data[name])
                plt.xlabel('Rappel')
                plt.ylabel('Précision')
            else:
                a,b,_ = roc_curve(data.truth,data[name])
                plt.xlabel('Taux de faux positifs')
                plt.ylabel('Taux de vrais positifs')
            plt.plot(a,b,label=fr(name))
        plt.legend(fontsize=8)
        plt.title('Test final · ROC' if key=='test_roc' else 'Validation · '+key.upper())
        chart(key,'evaluation')
    for key,data,norm in [('matrices',v,None),('proportions',v,'true'),('test',t[['truth','probability']].rename(columns={'probability':best}),None)]:
        n = 3 if key!='test' else 1
        fig,axes = plt.subplots(n,n,figsize=(5*n,4*n),squeeze=False)
        for ax,name in zip(axes.flat,data.columns[1:]):
            sns.heatmap(confusion_matrix(data.truth,data[name]>=.5,normalize=norm),annot=True,fmt='.2%' if norm else 'd',cmap='Blues',ax=ax,cbar=False)
            ax.set(title=fr(name),xlabel='Classe prédite',ylabel='Classe réelle')
        chart(key,'evaluation')
    obs,prob = calibration_curve(v.truth,v[best],n_bins=10)
    plt.plot(prob,obs,'o-')
    plt.plot([0,1],[0,1],'--')
    plt.xlabel('Probabilité estimée')
    plt.ylabel('Fréquence observée')
    plt.title('Étalonnage en validation')
    chart('calibration','evaluation')
    rows = []
    for c in ['gender','age','class','customer_type']:
        for k,a in t.groupby(groups(t)[c],observed=True):
            rows.append(dict(feature=fr(c),group=str(fr(k)),count=len(a),accuracy=(a.truth==a.prediction).mean(),
                             FP=((a.truth==0)&(a.prediction==1)).sum(),FN=((a.truth==1)&(a.prediction==0)).sum()))
    save('groupes',pd.DataFrame(rows))
    x,z,y,w = split()
    pipe = joblib.load(M/(best+'.joblib'))
    curve = []
    for n in [3000,15000,40000,len(x)]:
        m = clone(pipe).fit(x.iloc[:n],y.iloc[:n]) if n<len(x) else pipe
        curve.append([n,f1_score(y.iloc[:n],m.predict(x.iloc[:n]),average='macro'),f1_score(w,m.predict(z),average='macro')])
    a = pd.DataFrame(curve,columns=['Observations','Entraînement','Validation'])
    save('apprentissage',a)
    a.plot(x='Observations',marker='o',title="Courbe d’apprentissage · F1 macro")
    chart('apprentissage','evaluation')
    imp = permutation_importance(pipe,z.iloc[:3000],w.iloc[:3000],scoring='f1_macro',n_repeats=3,random_state=42)
    bar(pd.Series(imp.importances_mean,index=COLS),'permutation','Baisse du F1 macro en validation')


def bar(s,key,title):
    s = s.sort_values(ascending=False).rename(index=fr)
    save(key,s.rename('importance').rename_axis('feature').reset_index())
    s.head(15).iloc[::-1].plot.barh(figsize=(11,6),title=title)
    chart(key,'explainability')


def expliquer():
    pipe = model()
    x,y = load()
    z = x.sample(500,random_state=42)
    sh,b,a = contributions(pipe,z)
    p = pipe.predict_proba(z)[:,1]
    np.testing.assert_allclose(1/(1+np.exp(-b-sh.sum(axis=1))),p,atol=1e-5)
    bar(pd.Series(pipe[-1].feature_importances_,index=sh.columns),'native','Importance interne du modèle')
    bar(sh.abs().mean(),'shap','Contribution absolue moyenne · log-rapport des chances')
    order = sh.abs().mean().nlargest(15).index[::-1]
    plt.figure(figsize=(12,7))
    rng = np.random.default_rng(42)
    for i,c in enumerate(order):
        plt.scatter(sh[c],i+rng.normal(0,.12,len(z)),c=a[:,sh.columns.get_loc(c)],cmap='coolwarm',s=6,alpha=.6)
    plt.yticks(range(15),list(map(fr,order)))
    plt.xlabel('Contribution TreeSHAP · bleu = valeur faible, rouge = élevée')
    chart('nuage','explainability')
    for k in [0,1]:
        i = np.flatnonzero((p>=.5)==k)[0]
        s = sh.iloc[i]
        h = s.loc[s.abs().nlargest(9).index].rename(index=fr)
        h['Autres variables'] = s.sum()-h.sum()
        plt.figure(figsize=(11,6))
        plt.barh(h.index,h,left=b[i]+h.cumsum()-h,color=np.where(h>0,'#10989a','#ed8334'))
        plt.axvline(b[i],ls='--')
        plt.title(CLASSES[k]+' · P(satisfaction) = '+pct(p[i]))
        plt.xlabel('Log-rapport des chances · pointillé = référence')
        chart('cascade'+str(k),'explainability')
    notes = x[RATING].mean(axis=1)
    masks = [(x['class']=='Business')&(notes>=4.7),(x['class']=='Eco')&(notes<2),x[ARR]>=300,
             (x.customer_type=='Loyal Customer')&(notes.between(2.8,3.2))]
    examples = pd.concat([x[m].head(1) for m in masks]+[z.iloc[[np.argmin(abs(p-.5))]]])
    assert len(examples)==5
    save('exemples',predict(examples,pipe))
    mod = examples.tail(1).copy()
    mod.loc[:,RATING] = 5
    save('simulation',predict(mod,pipe))


def generate():
    eda()
    bilan()
    expliquer()

