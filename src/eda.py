import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency,mannwhitneyu
from .traductions import *

sns.set_theme(style='whitegrid',palette=['#124478','#10aac1','#ec9240','#8358b1','#289864','#da5160','#535e79','#941355','#946642'])


def chart(name,folder='eda'):
    plt.tight_layout()
    plt.savefig(F/folder/(name+'.png'),dpi=190,bbox_inches='tight')
    plt.close()


def groups(x):
    return x.assign(age=pd.cut(x.age,[0,18,30,45,60,120]),
        flight_distance=pd.cut(x.flight_distance,[0,500,1500,3000,np.inf]),
        **{c:pd.cut(x[c],[-1,0,15,59,119,np.inf]) for c in [DEP,ARR]})


def eda():
    x,y = load()
    g = groups(x).replace(VALEURS)
    x[CAT] = g[CAT]
    afficher(x).isna().sum().plot.bar(figsize=(10,4),title='Valeurs manquantes par variable')
    chart('missing')
    y.value_counts().rename(index={0:'Neutre ou insatisfait',1:'Satisfait'}).plot.bar(rot=0,title='Répartition de la satisfaction',color=['#124478','#10aac1'])
    plt.xlabel('Satisfaction du passager')
    plt.ylabel('Effectif')
    chart('target')
    for kind in ['counts','rates']:
        for j,cols in enumerate([CAT+NUM,RATING[:7],RATING[7:]]):
            fig,axes = plt.subplots(4,2,figsize=(13,15))
            for c,ax in zip(cols,axes.flat):
                if kind=='rates':
                    pd.crosstab(g[c],y,normalize='index').mul(100).plot.bar(stacked=True,ax=ax,rot=20,legend=False)
                    ax.set_ylabel('Satisfaits en turquoise (%)')
                elif c in NUM:
                    sns.histplot(x[c],bins=50,kde=c in NUM[:2],ax=ax)
                else:
                    x[c].value_counts().sort_index().plot.bar(ax=ax,rot=10)
                    ax.set_xlabel(c)
                ax.set_xlabel(fr(c),fontsize=10)
                if kind=='counts': ax.set_ylabel('Effectif')
                ax.tick_params(labelsize=8)
            if len(cols)<8:
                axes.flat[-1].remove()
            chart(kind+str(j))
    fig,axes = plt.subplots(4,1,figsize=(11,8))
    for ax,c in zip(axes,NUM):
        sns.boxplot(x=x[c],ax=ax)
        ax.set_xlabel(fr(c))
    chart('tails')
    for name,d in [('linear',x[NUM].assign(target=y).corr()),('ordinal',x[RATING].assign(target=y).corr(method='spearman')),
                   ('purpose',pd.crosstab(g['class'],g.type_of_travel,values=y,aggfunc='mean')),
                   ('ages',pd.crosstab(g.age,g['class'],values=y,aggfunc='mean')),
                   ('loyalty',pd.crosstab(g.customer_type,engineer(x).service.round(),values=y,aggfunc='mean'))]:
        plt.figure(figsize=(14,11) if name=='ordinal' else (8,4))
        sns.heatmap(afficher(d),cmap='Blues',annot=True,fmt='.2f',vmin=-1 if name in ['ordinal','linear'] else 0,vmax=1)
        plt.title(dict(linear='Variables numériques',ordinal='Services',purpose='Classe et motif',ages='Âge et classe',loyalty='Fidélité et note moyenne')[name]+' | '+('Corrélation' if name in ['linear','ordinal'] else 'Part de passagers satisfaits'))
        chart(name)
    sns.pairplot(afficher(x[NUM]).sample(800,random_state=42),corner=True,plot_kws={'alpha':.25})
    chart('pairs')
    rows = []
    for c in CAT+NUM:
        if c in CAT:
            stat,p,*_ = chi2_contingency(pd.crosstab(x[c],y),correction=False)
            effect = np.sqrt(stat/len(y))
        else:
            a,b = [x.loc[y==i,c].dropna() for i in [1,0]]
            stat,p = mannwhitneyu(a,b)
            effect = 2*stat/(len(a)*len(b))-1
        rows.append(dict(feature=c,statistic=stat,p=p,effect=effect))
    save('association',pd.DataFrame(rows))

